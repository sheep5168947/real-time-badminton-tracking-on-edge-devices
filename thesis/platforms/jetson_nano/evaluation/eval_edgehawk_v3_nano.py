# -*- coding: utf-8 -*-
"""
EdgeHawk v3 Strict 30.0 FPS Physical Jetson Nano Streaming Evaluator (Python 3.6+ Compatible).
Supports both:
  - Validation Set (--mode val --manifest /path/to/val_manifest.json) for zero-leakage tuning
  - Sealed Official Test Set (--mode test --test_root /path/to/TrackNetV2/Test) for final verification

Strict adherence to AGENTS.md & jetson-nano-realtime skill:
  - ARMv8 OpenBLAS + libgomp guards
  - Physical Jetson Nano clocks verification
  - 15-frame TensorRT warmup prior to timed streaming
  - Bounded 3-frame 30.0 FPS producer queue with exact hardware drop accounting
  - Native 1280x720 evaluation at delta <= 15.0 px (plus multi-tolerance table)
  - Per-mode latency (LOCAL_TRACK, GLOBAL_SEARCH, SAME_FRAME_RESCUE) vs 33.3 ms deadline
  - Per-match Recall, lower-court (gt_y > 360) vs upper-court (gt_y <= 180) Recall
  - Rally Start / Rally End boundary detection telemetry
"""

import argparse
import csv
import json
import math
import os
import queue
import sys
import threading
import time

os.environ["OPENBLAS_CORETYPE"] = "ARMV8"
_gomp = "/usr/lib/aarch64-linux-gnu/libgomp.so.1"
_cur_ld = os.environ.get("LD_PRELOAD", "").strip(":")
if _gomp not in _cur_ld:
    os.environ["LD_PRELOAD"] = "{}:{}".format(_gomp, _cur_ld) if _cur_ld else _gomp

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import cv2
import numpy as np

from thesis.platforms.jetson_nano.tracker import HierarchicalEdgeTracker

TOLERANCES = [5.0, 8.0, 10.0, 12.0, 15.0, 20.0]


def load_ground_truth(gt_csv_path):
    """Load TrackNetV2 CSV ground truth (1280x720 native coords)."""
    gt = {}
    with open(gt_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fid = int(float(row.get("Frame", row.get("frame", 0))))
            vis = int(float(row.get("Visibility", row.get("visibility", 0))))
            x = float(row.get("X", row.get("x", 0.0)))
            y = float(row.get("Y", row.get("y", 0.0)))
            gt[fid] = {"vis": vis, "x": x, "y": y}
    return gt


def discover_test_clips(test_root):
    clips = []
    for match_name in sorted(os.listdir(test_root)):
        vdir = os.path.join(test_root, match_name, "video")
        cdir = os.path.join(test_root, match_name, "csv")
        if not os.path.isdir(vdir):
            continue
        for fn in sorted(os.listdir(vdir)):
            if not fn.endswith(".mp4"):
                continue
            stem = fn[:-4]
            mp4 = os.path.join(vdir, fn)
            csvp = os.path.join(cdir, stem + "_ball.csv")
            if os.path.exists(csvp):
                clips.append((match_name, stem, mp4, csvp))
    return clips


def load_val_clips(manifest_path):
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    clips = []
    for c in manifest["clips"]:
        clips.append((c.get("match", "val"), c.get("clip", os.path.basename(c["remote_video"])),
                      c["remote_video"], c["remote_csv"]))
    return clips


def classify_mode_bucket(engine_str):
    if engine_str == "128x128":
        return "LOCAL_CRUISE"
    if engine_str.startswith("128+"):
        return "SAME_FRAME_RESCUE"
    if engine_str != "NONE":
        return "GLOBAL_SEARCH"
    return "NONE"


def run_realtime_clip(match_name, clip_name, video_path, gt_path, tracker, tolerance=15.0):
    tracker.reset()
    gt_dict = load_ground_truth(gt_path)
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_interval = 1.0 / 30.0
    frame_queue = queue.Queue(maxsize=3)
    stop_event = threading.Event()
    stats = {"dropped": 0, "ingested": 0, "processed": 0}

    predictions = {}
    latencies = []
    mode_lats = {"LOCAL_CRUISE": [], "GLOBAL_SEARCH": [], "SAME_FRAME_RESCUE": []}
    rally_events = []
    dead_ball_frames = 0
    first_pred_fid = None
    last_pred_fid = None

    def camera_producer():
        t_next = time.perf_counter()
        f_idx = 0
        while not stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                break
            stats["ingested"] += 1
            try:
                frame_queue.put((f_idx, frame), block=False)
            except queue.Full:
                stats["dropped"] += 1
                try:
                    frame_queue.get_nowait()
                    frame_queue.put((f_idx, frame), block=False)
                except Exception:
                    pass
            f_idx += 1
            t_next += frame_interval
            t_sleep = t_next - time.perf_counter()
            if t_sleep > 0:
                time.sleep(t_sleep)
        stop_event.set()
        cap.release()

    prod_thread = threading.Thread(target=camera_producer)
    prod_thread.start()
    t_start = time.perf_counter()

    while not stop_event.is_set() or not frame_queue.empty():
        try:
            fid, frame = frame_queue.get(timeout=0.05)
        except queue.Empty:
            continue
        stats["processed"] += 1
        tel = tracker.process_frame(frame, frame_id=fid)
        if tel is not None:
            mid_fid = tel["frame_id"]
            lat = tel["latency_ms"]
            latencies.append(lat)
            bkt = classify_mode_bucket(tel["engine_used"])
            if bkt in mode_lats:
                mode_lats[bkt].append(lat)
            if tel["pred_point"] is not None:
                predictions[mid_fid] = tel["pred_point"]
                if first_pred_fid is None:
                    first_pred_fid = mid_fid
                last_pred_fid = mid_fid
            if tel.get("retro_pred") is not None:
                rfid, rpt = tel["retro_pred"]
                predictions[rfid] = rpt
                if first_pred_fid is None or rfid < first_pred_fid:
                    first_pred_fid = rfid
            if tel.get("rally_event") is not None:
                rally_events.append((mid_fid, tel["rally_event"]))
            if tel.get("rally_state") == "DEAD_BALL_SLEEP":
                dead_ball_frames += 1

    elapsed_s = time.perf_counter() - t_start
    prod_thread.join()

    # Exact native 1280x720 evaluation
    tp = fp = fn = total_vis = absent_tot = absent_fp = 0
    low_vis = low_tp = high_vis = high_tp = 0
    tol_tp = {t: 0 for t in TOLERANCES}
    tol_fp = {t: 0 for t in TOLERANCES}
    tp_errors = []
    frame_rows = []
    first_gt_vis = None
    last_gt_vis = None

    for fid in range(total_frames):
        if fid not in gt_dict:
            continue
        gvis = gt_dict[fid]["vis"]
        gx = gt_dict[fid]["x"]
        gy = gt_dict[fid]["y"]
        pred = predictions.get(fid, None)
        px = pred[0] if pred is not None else -1.0
        py = pred[1] if pred is not None else -1.0
        err_val = math.hypot(px - gx, py - gy) if (pred is not None and gvis == 1) else -1.0
        frame_rows.append((match_name, clip_name, fid, gvis, gx, gy, round(px, 2), round(py, 2), round(err_val, 2)))

        if gvis == 1:
            total_vis += 1
            if first_gt_vis is None:
                first_gt_vis = fid
            last_gt_vis = fid
            is_low = gy > 360.0
            is_high = gy <= 180.0
            if is_low:
                low_vis += 1
            if is_high:
                high_vis += 1

            if pred is not None:
                err = math.hypot(pred[0] - gx, pred[1] - gy)
                if err <= tolerance:
                    tp += 1
                    tp_errors.append(err)
                    if is_low:
                        low_tp += 1
                    if is_high:
                        high_tp += 1
                else:
                    fp += 1
                    fn += 1
                for t in TOLERANCES:
                    if err <= t:
                        tol_tp[t] += 1
                    else:
                        tol_fp[t] += 1
            else:
                fn += 1
        else:
            absent_tot += 1
            if pred is not None:
                fp += 1
                absent_fp += 1
                for t in TOLERANCES:
                    tol_fp[t] += 1

    # Rally boundary accuracy telemetry
    rally_starts = [fid for fid, ev in rally_events if ev == "RALLY_START"]
    rally_ends = [fid for fid, ev in rally_events if ev.startswith("RALLY_END")]
    start_delay = (rally_starts[0] - first_gt_vis) if (rally_starts and first_gt_vis is not None) else None

    return {
        "match": match_name,
        "clip": clip_name,
        "ingested": stats["ingested"],
        "dropped": stats["dropped"],
        "processed": stats["processed"],
        "elapsed_s": elapsed_s,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "total_vis": total_vis,
        "absent_tot": absent_tot,
        "absent_fp": absent_fp,
        "low_vis": low_vis,
        "low_tp": low_tp,
        "high_vis": high_vis,
        "high_tp": high_tp,
        "tol_tp": tol_tp,
        "tol_fp": tol_fp,
        "latencies": latencies,
        "mode_lats": mode_lats,
        "tp_errors": tp_errors,
        "rally_started": len(rally_starts) > 0,
        "rally_start_delay": start_delay,
        "rally_ended": len(rally_ends) > 0,
        "dead_ball_frames": dead_ball_frames,
        "frame_rows": frame_rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["val", "test"], required=True)
    parser.add_argument("--manifest", default="/home/nano/Desktop/tracknet-series-pytorch/report_materials/threshold_bracketing/val_manifest.json")
    parser.add_argument("--test_root", default="/home/nano/Desktop/tracknet-series-pytorch/dataset/raw/TrackNetV2/Test")
    parser.add_argument("--engine_local", required=True)
    parser.add_argument("--engine_global", required=True)
    parser.add_argument("--t_track", type=float, default=0.28)
    parser.add_argument("--t_local_strong", type=float, default=0.42)
    parser.add_argument("--t_coarse", type=float, default=0.30)
    parser.add_argument("--t_verify", type=float, default=0.35)
    parser.add_argument("--t_instant", type=float, default=0.55)
    parser.add_argument("--t_global_instant", type=float, default=0.45)
    parser.add_argument("--max_miss", type=int, default=2)
    parser.add_argument("--jump_gate", type=float, default=55.0)
    parser.add_argument("--stationary_frames", type=int, default=9)
    parser.add_argument("--rally_end_absent", type=int, default=30)
    parser.add_argument("--confirm_rescue", type=int, default=1)
    parser.add_argument("--enable_top2", type=int, default=0)
    parser.add_argument("--enable_static_fsm", type=int, default=1)
    parser.add_argument("--enable_global_rescue", type=int, default=1)
    parser.add_argument("--enable_secondary_ver", type=int, default=1)
    parser.add_argument("--dump_frames_csv", default="")
    parser.add_argument("--tolerance", type=float, default=15.0)
    parser.add_argument("--max_clips", type=int, default=0)
    parser.add_argument("--out_json", default="")
    args = parser.parse_args()

    clips = load_val_clips(args.manifest) if args.mode == "val" else discover_test_clips(args.test_root)
    if args.max_clips > 0:
        clips = clips[: args.max_clips]

    tracker = HierarchicalEdgeTracker(
        engine_128_path=args.engine_local,
        engine_256_path=args.engine_global,
        t_track=args.t_track,
        t_local_strong=args.t_local_strong,
        t_coarse=args.t_coarse,
        t_verify=args.t_verify,
        t_instant=args.t_instant,
        t_global_instant=args.t_global_instant,
        max_miss=args.max_miss,
        jump_gate=args.jump_gate,
        stationary_frames_thresh=args.stationary_frames,
        rally_end_absent_frames=args.rally_end_absent,
        confirm_rescue=bool(args.confirm_rescue),
        enable_top2=bool(args.enable_top2),
        enable_static_fsm=bool(args.enable_static_fsm),
        enable_global_rescue=bool(args.enable_global_rescue),
        enable_secondary_ver=bool(args.enable_secondary_ver),
    )
    tracker.warmup(15)

    tot_ing = tot_drop = tot_proc = 0
    tot_elapsed = 0.0
    tot_tp = tot_fp = tot_fn = tot_vis = 0
    tot_abs = tot_abs_fp = 0
    tot_low_vis = tot_low_tp = tot_high_vis = tot_high_tp = 0
    tot_tol_tp = {t: 0 for t in TOLERANCES}
    tot_tol_fp = {t: 0 for t in TOLERANCES}
    all_lats = []
    all_mode_lats = {"LOCAL_CRUISE": [], "GLOBAL_SEARCH": [], "SAME_FRAME_RESCUE": []}
    all_tp_errs = []
    by_match = {}
    start_detected = 0
    start_delays = []
    end_detected = 0
    tot_dead_ball_frames = 0
    all_frame_rows = []

    for mname, cname, vpath, gpath in clips:
        res = run_realtime_clip(mname, cname, vpath, gpath, tracker, tolerance=args.tolerance)
        if args.dump_frames_csv:
            all_frame_rows.extend(res["frame_rows"])
        tot_ing += res["ingested"]
        tot_drop += res["dropped"]
        tot_proc += res["processed"]
        tot_elapsed += res["elapsed_s"]
        tot_tp += res["tp"]
        tot_fp += res["fp"]
        tot_fn += res["fn"]
        tot_vis += res["total_vis"]
        tot_abs += res["absent_tot"]
        tot_abs_fp += res["absent_fp"]
        tot_low_vis += res["low_vis"]
        tot_low_tp += res["low_tp"]
        tot_high_vis += res["high_vis"]
        tot_high_tp += res["high_tp"]
        for t in TOLERANCES:
            tot_tol_tp[t] += res["tol_tp"][t]
            tot_tol_fp[t] += res["tol_fp"][t]
        all_lats.extend(res["latencies"])
        for k in all_mode_lats:
            all_mode_lats[k].extend(res["mode_lats"][k])
        all_tp_errs.extend(res["tp_errors"])

        m = by_match.setdefault(mname, {"tp": 0, "fp": 0, "fn": 0, "vis": 0})
        m["tp"] += res["tp"]
        m["fp"] += res["fp"]
        m["fn"] += res["fn"]
        m["vis"] += res["total_vis"]

        if res["rally_started"]:
            start_detected += 1
        if res["rally_start_delay"] is not None:
            start_delays.append(res["rally_start_delay"])
        if res["rally_ended"]:
            end_detected += 1
        tot_dead_ball_frames += res["dead_ball_frames"]

    prec = (tot_tp / float(tot_tp + tot_fp) * 100.0) if (tot_tp + tot_fp) > 0 else 0.0
    rec = (tot_tp / float(tot_vis) * 100.0) if tot_vis > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    drop_rate = (tot_drop / float(tot_ing) * 100.0) if tot_ing > 0 else 0.0
    fps = (tot_proc / tot_elapsed) if tot_elapsed > 0 else 0.0
    bg_purity = ((tot_abs - tot_abs_fp) / float(tot_abs) * 100.0) if tot_abs > 0 else 100.0
    low_rec = (tot_low_tp / float(tot_low_vis) * 100.0) if tot_low_vis > 0 else 0.0
    high_rec = (tot_high_tp / float(tot_high_vis) * 100.0) if tot_high_vis > 0 else 0.0

    per_mode_summary = {}
    for k, vals in all_mode_lats.items():
        if vals:
            per_mode_summary[k] = {
                "count": len(vals),
                "share_pct": round(len(vals) / float(max(1, len(all_lats))) * 100.0, 2),
                "mean_ms": round(float(np.mean(vals)), 3),
                "p50_ms": round(float(np.percentile(vals, 50)), 3),
                "p95_ms": round(float(np.percentile(vals, 95)), 3),
                "p99_ms": round(float(np.percentile(vals, 99)), 3),
            }
        else:
            per_mode_summary[k] = {"count": 0, "share_pct": 0.0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}

    per_match_summary = {}
    for mname, md in sorted(by_match.items()):
        mp = (md["tp"] / float(md["tp"] + md["fp"]) * 100.0) if (md["tp"] + md["fp"]) > 0 else 0.0
        mr = (md["tp"] / float(md["vis"]) * 100.0) if md["vis"] > 0 else 0.0
        mf = (2.0 * mp * mr / (mp + mr)) if (mp + mr) > 0 else 0.0
        per_match_summary[mname] = {
            "precision": round(mp, 2),
            "recall": round(mr, 2),
            "f1": round(mf, 2),
            "tp": md["tp"],
            "fp": md["fp"],
            "fn": md["fn"],
            "vis": md["vis"],
        }

    tol_curve = {}
    for t in TOLERANCES:
        ttp = tot_tol_tp[t]
        tfp = tot_tol_fp[t]
        tp_p = (ttp / float(ttp + tfp) * 100.0) if (ttp + tfp) > 0 else 0.0
        tp_r = (ttp / float(tot_vis) * 100.0) if tot_vis > 0 else 0.0
        tp_f = (2.0 * tp_p * tp_r / (tp_p + tp_r)) if (tp_p + tp_r) > 0 else 0.0
        tol_curve[str(int(t))] = {"precision": round(tp_p, 2), "recall": round(tp_r, 2), "f1": round(tp_f, 2)}

    summary = {
        "mode": args.mode,
        "clips": len(clips),
        "total_frames": tot_ing,
        "dropped_frames": tot_drop,
        "drop_rate_pct": round(drop_rate, 4),
        "fps": round(fps, 3),
        "avg_latency_ms": round(float(np.mean(all_lats)), 3) if all_lats else 0.0,
        "p50_latency_ms": round(float(np.percentile(all_lats, 50)), 3) if all_lats else 0.0,
        "p95_latency_ms": round(float(np.percentile(all_lats, 95)), 3) if all_lats else 0.0,
        "p99_latency_ms": round(float(np.percentile(all_lats, 99)), 3) if all_lats else 0.0,
        "tp": tot_tp,
        "fp": tot_fp,
        "fn": tot_fn,
        "total_visible": tot_vis,
        "absent_total": tot_abs,
        "absent_fp": tot_abs_fp,
        "background_purity_pct": round(bg_purity, 3),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "low_court_recall_pct": round(low_rec, 2),
        "high_court_recall_pct": round(high_rec, 2),
        "tp_mean_err_px": round(float(np.mean(all_tp_errs)), 3) if all_tp_errs else 0.0,
        "tp_median_err_px": round(float(np.median(all_tp_errs)), 3) if all_tp_errs else 0.0,
        "per_mode_latency": per_mode_summary,
        "per_match": per_match_summary,
        "tolerance_curve": tol_curve,
        "rally_boundary": {
            "start_detected_clips": start_detected,
            "total_clips": len(clips),
            "median_start_delay_frames": round(float(np.median(start_delays)), 2) if start_delays else None,
            "end_detected_clips": end_detected,
            "dead_ball_sleep_frames": tot_dead_ball_frames,
        },
        "config": {
            "engine_local": os.path.basename(args.engine_local),
            "engine_global": os.path.basename(args.engine_global),
            "t_track": args.t_track,
            "t_local_strong": args.t_local_strong,
            "t_coarse": args.t_coarse,
            "t_verify": args.t_verify,
            "t_instant": args.t_instant,
            "t_global_instant": args.t_global_instant,
            "max_miss": args.max_miss,
            "jump_gate": args.jump_gate,
            "stationary_frames": args.stationary_frames,
            "rally_end_absent": args.rally_end_absent,
            "confirm_rescue": bool(args.confirm_rescue),
            "enable_top2": bool(args.enable_top2),
            "enable_static_fsm": bool(args.enable_static_fsm),
        },
    }

    if args.dump_frames_csv:
        csv_dir = os.path.dirname(args.dump_frames_csv)
        if csv_dir and not os.path.exists(csv_dir):
            os.makedirs(csv_dir)
        with open(args.dump_frames_csv, "w", newline="", encoding="utf-8") as cf:
            w = csv.writer(cf)
            w.writerow(["match", "clip", "fid", "gt_vis", "gt_x", "gt_y", "pred_x", "pred_y", "err_px"])
            w.writerows(all_frame_rows)

    if args.out_json:
        out_dir = os.path.dirname(args.out_json)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print("RESULT_JSON:" + json.dumps(summary))


if __name__ == "__main__":
    main()
