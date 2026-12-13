# -*- coding: utf-8 -*-
"""
Official Test Set (TrackNetV2/Test/match1..3, 29 rallies, 12,658 frames) isolated single-stage
evaluator for v-02.00.01 on physical NVIDIA Jetson Nano under strict 30.0 FPS streaming.

Simultaneously produces verbatim empirical data for:
- Experiment A: 5-Stage Official Test Set Ablation (TP/FP/FN, Precision, Recall, F1, Drops, FPS)
- Experiment B1: Per-Mode Latency Breakdown (P50 / P95 / P99 vs 33.3 ms deadline)
- Experiment B2: Multi-Tolerance Sensitivity Curve (delta in {5, 8, 10, 12, 15, 20} px)
- Experiment B3: Targeted Event-Slice Micro-Ablation (Racket Impact Reversal gt_v_dot < 0 & Absent GT vis == 0)

Zero emojis. Python 3.6+ compatible.
"""

import os
import sys
import json
import time
import math
import csv
import queue
import threading
import argparse
import numpy as np
import cv2

os.environ["OPENBLAS_CORETYPE"] = "ARMV8"
gomp = "/usr/lib/aarch64-linux-gnu/libgomp.so.1"
cur_ld = os.environ.get("LD_PRELOAD", "").strip(":")
if gomp not in cur_ld:
    os.environ["LD_PRELOAD"] = "{}:{}".format(gomp, cur_ld) if cur_ld else gomp

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from thesis.platforms.jetson_nano.evaluation.eval_threshold_point_nano import (
    ConfigurableBracketingTracker, load_ground_truth
)

# Canonical v-02.00.01 progressive ablation definitions (including Stage 1a/1b sub-ablations)
STAGE_CONFIGS = {
    "stage0": {
        "label": "Stage 0: Pure 128x128 Local ROI",
        "enable_global_rescue": False,
        "enable_secondary_ver": True,
        "enable_motion_check": True,
        "vel_comp": 0.0,
        "enable_reversal": False,
        "enable_static_fsm": False,
    },
    "stage1a": {
        "label": "Stage 1a: + 256x144 Global Radar Coarse Only (No Secondary Ver / No Motion Check)",
        "enable_global_rescue": True,
        "enable_secondary_ver": False,
        "enable_motion_check": False,
        "vel_comp": 0.0,
        "enable_reversal": False,
        "enable_static_fsm": False,
    },
    "stage1b": {
        "label": "Stage 1b: + 128x128 Secondary Verification (t_verify=0.375, No Motion Check)",
        "enable_global_rescue": True,
        "enable_secondary_ver": True,
        "enable_motion_check": False,
        "vel_comp": 0.0,
        "enable_reversal": False,
        "enable_static_fsm": False,
    },
    "stage1": {
        "label": "Stage 1c: + 2-Hit Motion Check (Full Global Rescue)",
        "enable_global_rescue": True,
        "enable_secondary_ver": True,
        "enable_motion_check": True,
        "vel_comp": 0.0,
        "enable_reversal": False,
        "enable_static_fsm": False,
    },
    "stage2": {
        "label": "Stage 2: + Velocity Lag Compensation (Unclamped, 0.062)",
        "enable_global_rescue": True,
        "enable_secondary_ver": True,
        "enable_motion_check": True,
        "vel_comp": 0.062,
        "enable_reversal": False,
        "enable_static_fsm": False,
    },
    "stage3": {
        "label": "Stage 3: + Kinematic Reversal Damping (v_dot < 0)",
        "enable_global_rescue": True,
        "enable_secondary_ver": True,
        "enable_motion_check": True,
        "vel_comp": 0.062,
        "enable_reversal": True,
        "enable_static_fsm": False,
    },
    "stage4": {
        "label": "Stage 4: + Static State Machine (9f, No Mask)",
        "enable_global_rescue": True,
        "enable_secondary_ver": True,
        "enable_motion_check": True,
        "vel_comp": 0.062,
        "enable_reversal": True,
        "enable_static_fsm": True,
        "motion_mask_thresh": 0,
    },
    "stage5": {
        "label": "Stage 5: + Spatiotemporal Masking (tau=50, EdgeHawk Final v-02.01.00)",
        "enable_global_rescue": True,
        "enable_secondary_ver": True,
        "enable_motion_check": True,
        "vel_comp": 0.062,
        "enable_reversal": True,
        "enable_static_fsm": True,
        "motion_mask_thresh": 50,
    },
}

TOLERANCES = [5.0, 8.0, 10.0, 12.0, 15.0, 20.0]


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


def compute_gt_reversal_flags(gt_dict, total_frames):
    """
    Identify exact ground-truth racket impact / direction inversion frames (gt_v_dot < -10.0)
    and high-speed frames purely from official GT coordinates (stage-independent ground truth).
    """
    flags = {}
    prev_pt = None
    prev_v = None
    for fid in range(total_frames):
        rec = gt_dict.get(fid)
        if rec is None or rec["vis"] != 1:
            prev_pt = None
            prev_v = None
            flags[fid] = (0.0, 0.0, False)
            continue
        pt = (rec["x"], rec["y"])
        if prev_pt is not None:
            vx = pt[0] - prev_pt[0]
            vy = pt[1] - prev_pt[1]
            speed = math.hypot(vx, vy)
            v_dot = (vx * prev_v[0] + vy * prev_v[1]) if prev_v is not None else 0.0
            is_rev = (prev_v is not None) and (v_dot < -25.0) and (speed >= 8.0)
            flags[fid] = (speed, v_dot, is_rev)
            prev_v = (vx, vy)
        else:
            flags[fid] = (0.0, 0.0, False)
            prev_v = None
        prev_pt = pt
    return flags


def run_clip_detailed(match_name, clip_name, video_path, gt_path, tracker):
    tracker.reset()
    gt_dict = load_ground_truth(gt_path)
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    gt_kin = compute_gt_reversal_flags(gt_dict, total_frames)

    frame_interval = 1.0 / 30.0
    frame_queue = queue.Queue(maxsize=3)
    stop_event = threading.Event()
    stats = {"dropped": 0, "ingested": 0, "processed": 0}
    dropped_fids = set()

    predictions = {}
    meta_by_fid = {}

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
                    old_fid, _ = frame_queue.get_nowait()
                    dropped_fids.add(old_fid)
                    frame_queue.put((f_idx, frame), block=False)
                except Exception:
                    dropped_fids.add(f_idx)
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
            if tel["pred_point"] is not None:
                predictions[mid_fid] = tel["pred_point"]
            if tel.get("retro_pred") is not None:
                rfid, rpt = tel["retro_pred"]
                predictions[rfid] = rpt
            meta_by_fid[mid_fid] = (tel["latency_ms"], tel["engine"], tel["mode"])

    elapsed_s = time.perf_counter() - t_start
    prod_thread.join()

    rows = []
    for fid in range(total_frames):
        if fid not in gt_dict:
            continue
        gvis = gt_dict[fid]["vis"]
        gx = gt_dict[fid]["x"]
        gy = gt_dict[fid]["y"]
        pred = predictions.get(fid, None)
        lat_ms, eng, mode = meta_by_fid.get(fid, (-1.0, "DROPPED_OR_WARMUP", "NONE"))
        gt_spd, gt_vdot, is_rev = gt_kin.get(fid, (0.0, 0.0, False))

        if pred is not None:
            px, py = pred[0], pred[1]
            err = math.hypot(px - gx, py - gy) if gvis == 1 else -1.0
        else:
            px, py, err = -1.0, -1.0, -1.0

        rows.append({
            "match": match_name,
            "clip": clip_name,
            "fid": fid,
            "gt_vis": gvis,
            "gt_x": gx,
            "gt_y": gy,
            "pred_x": round(px, 2),
            "pred_y": round(py, 2),
            "err_px": round(err, 3),
            "dropped": 1 if fid in dropped_fids else 0,
            "latency_ms": round(lat_ms, 3),
            "engine": eng,
            "mode": mode,
            "gt_speed_720": round(gt_spd, 2),
            "gt_vdot_720": round(gt_vdot, 2),
            "is_gt_reversal": 1 if is_rev else 0,
        })

    return {
        "ingested": stats["ingested"],
        "dropped": stats["dropped"],
        "processed": stats["processed"],
        "elapsed_s": elapsed_s,
        "rows": rows,
    }


def eval_at_tolerance(rows, tol):
    tp = fp = fn = total_vis = 0
    for r in rows:
        has_pred = (r["pred_x"] >= 0.0)
        if r["gt_vis"] == 1:
            total_vis += 1
            if has_pred:
                if r["err_px"] <= tol:
                    tp += 1
                else:
                    fp += 1
            else:
                fn += 1
        else:
            if has_pred:
                fp += 1
    prec = (tp / float(tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    rec = (tp / float(total_vis) * 100.0) if total_vis > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tol_px": tol,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "total_visible": total_vis,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Official Test Set isolated stage evaluator (v-02.00.01)")
    parser.add_argument("--stage", required=True, choices=list(STAGE_CONFIGS.keys()))
    parser.add_argument("--test_root", default="/home/nano/Desktop/tracknet-series-pytorch/dataset/raw/TrackNetV2/Test")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_clips", type=int, default=0, help="0 = all 29 test clips; >0 for dry-run")
    parser.add_argument("--engine_128", default="/home/nano/Desktop/tracknet-series-pytorch/weights/miniroi_128x128_augmented.engine")
    parser.add_argument("--engine_256", default="/home/nano/Desktop/tracknet-series-pytorch/weights/miniroi_256x144_augmented.engine")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = STAGE_CONFIGS[args.stage]
    clips = discover_test_clips(args.test_root)
    if args.max_clips > 0:
        clips = clips[: args.max_clips]

    tracker = ConfigurableBracketingTracker(
        engine_128_path=args.engine_128,
        engine_256_path=args.engine_256,
        t_track=0.20,
        t_coarse=0.02,
        pmr_thresh=3.2,
        pmr_floor=0.01,
        t_verify=0.375,
        smash_speed_thresh=60.0,
        vel_comp=cfg["vel_comp"],
        stationary_frames_thresh=9,
        enable_global_rescue=cfg["enable_global_rescue"],
        enable_secondary_ver=cfg["enable_secondary_ver"],
        enable_motion_check=cfg["enable_motion_check"],
        enable_pmr_fallback=False,
        enable_smash_expansion=False,
        enable_reversal_damping=cfg["enable_reversal"],
        enable_static_fsm=cfg["enable_static_fsm"],
        motion_mask_thresh=cfg.get("motion_mask_thresh", 0),
    )
    tracker.warmup(15)

    all_rows = []
    tot_ing = tot_drop = tot_proc = 0
    tot_elapsed = 0.0

    for match_name, clip_name, mp4, csvp in clips:
        res = run_clip_detailed(match_name, clip_name, mp4, csvp, tracker)
        tot_ing += res["ingested"]
        tot_drop += res["dropped"]
        tot_proc += res["processed"]
        tot_elapsed += res["elapsed_s"]
        all_rows.extend(res["rows"])

    # Save verbatim per-frame CSV
    frames_csv = os.path.join(args.out_dir, "{}_frames.csv".format(args.stage))
    fieldnames = [
        "match", "clip", "fid", "gt_vis", "gt_x", "gt_y", "pred_x", "pred_y",
        "err_px", "dropped", "latency_ms", "engine", "mode",
        "gt_speed_720", "gt_vdot_720", "is_gt_reversal"
    ]
    with open(frames_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    # Experiment A: Primary metrics at delta <= 15.0 px
    m15 = eval_at_tolerance(all_rows, 15.0)
    valid_lats = [r["latency_ms"] for r in all_rows if r["latency_ms"] >= 0.0]
    vis_errs = [r["err_px"] for r in all_rows if r["gt_vis"] == 1 and r["err_px"] >= 0.0]
    tp_errs = [e for e in vis_errs if e <= 15.0]

    # Experiment B1: Per-Mode / Per-Engine Latency Breakdown
    by_engine = {}
    for r in all_rows:
        if r["latency_ms"] < 0.0:
            continue
        by_engine.setdefault(r["engine"], []).append(r["latency_ms"])
    n_lat = max(1, len(valid_lats))
    engine_breakdown = {}
    for eng, arr in sorted(by_engine.items()):
        a = np.array(arr, dtype=float)
        engine_breakdown[eng] = {
            "count": int(len(a)),
            "share_pct": round(len(a) / float(n_lat) * 100.0, 2),
            "mean_ms": round(float(np.mean(a)), 3),
            "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3),
            "max_ms": round(float(np.max(a)), 3),
        }

    # Experiment B2: Multi-Tolerance Curve
    tol_curve = [eval_at_tolerance(all_rows, t) for t in TOLERANCES]

    # Experiment B3: Targeted Event Slices
    rev_rows = [r for r in all_rows if r["is_gt_reversal"] == 1]
    rev_m15 = eval_at_tolerance(rev_rows, 15.0)
    rev_m10 = eval_at_tolerance(rev_rows, 10.0)
    rev_errs = [r["err_px"] for r in rev_rows if r["err_px"] >= 0.0]

    absent_rows = [r for r in all_rows if r["gt_vis"] == 0]
    absent_fp = sum(1 for r in absent_rows if r["pred_x"] >= 0.0)
    absent_purity = ((len(absent_rows) - absent_fp) / float(len(absent_rows)) * 100.0) if absent_rows else 100.0

    summary = {
        "stage": args.stage,
        "label": cfg["label"],
        "version": "v-02.01.00" if args.stage == "stage5" else "v-02.00.01",
        "num_clips": len(clips),
        "total_frames_ingested": tot_ing,
        "dropped_frames": tot_drop,
        "drop_rate_pct": round((tot_drop / float(tot_ing) * 100.0) if tot_ing > 0 else 0.0, 4),
        "fps": round((tot_proc / tot_elapsed) if tot_elapsed > 0 else 0.0, 3),
        "avg_latency_ms": round(float(np.mean(valid_lats)), 3) if valid_lats else 0.0,
        "p50_latency_ms": round(float(np.percentile(valid_lats, 50)), 3) if valid_lats else 0.0,
        "p95_latency_ms": round(float(np.percentile(valid_lats, 95)), 3) if valid_lats else 0.0,
        "p99_latency_ms": round(float(np.percentile(valid_lats, 99)), 3) if valid_lats else 0.0,
        "primary_15px": m15,
        "mean_err_px": round(float(np.mean(vis_errs)), 3) if vis_errs else 0.0,
        "median_err_px": round(float(np.median(vis_errs)), 3) if vis_errs else 0.0,
        "tp_mean_err_px": round(float(np.mean(tp_errs)), 3) if tp_errs else 0.0,
        "engine_latency_breakdown": engine_breakdown,
        "tolerance_curve": tol_curve,
        "event_slices": {
            "racket_reversal": {
                "count": len(rev_rows),
                "at_15px": rev_m15,
                "at_10px": rev_m10,
                "mean_err_px": round(float(np.mean(rev_errs)), 3) if rev_errs else 0.0,
                "median_err_px": round(float(np.median(rev_errs)), 3) if rev_errs else 0.0,
            },
            "absent_background": {
                "total_absent_frames": len(absent_rows),
                "false_alarms_fp": absent_fp,
                "background_purity_pct": round(absent_purity, 4),
            },
        },
    }

    sum_json = os.path.join(args.out_dir, "{}_summary.json".format(args.stage))
    with open(sum_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("STAGE_DONE:" + json.dumps({
        "stage": args.stage,
        "P": m15["precision"],
        "R": m15["recall"],
        "F1": m15["f1"],
        "drop": summary["drop_rate_pct"],
        "fps": summary["fps"],
        "avg_ms": summary["avg_latency_ms"],
        "p95_ms": summary["p95_latency_ms"],
        "med_err": summary["median_err_px"],
    }))


if __name__ == "__main__":
    main()
