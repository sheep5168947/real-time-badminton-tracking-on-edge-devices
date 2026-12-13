# -*- coding: utf-8 -*-
"""
Single-point isolated subprocess evaluator for Threshold Bracketing Protocol on physical Jetson Nano.
Executes strict 30.0 FPS real-time streaming over the locked Validation Manifest (val_manifest.json)
using dual fixed TensorRT FP16 engines (128x128 + 256x144).

Strict adherence to:
- jetson-nano-realtime skill (15-frame TRT warmup, 30 FPS queue drop accounting, ARMv8/libgomp guards)
- threshold-bracketing-protocol skill (exact Slide-31 TP/FP/FN contract at native 1280x720, delta <= 15.0 px)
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

# Mandatory Jetson Nano runtime guards
os.environ["OPENBLAS_CORETYPE"] = "ARMV8"
if "/usr/lib/aarch64-linux-gnu/libgomp.so.1" not in os.environ.get("LD_PRELOAD", ""):
    os.environ["LD_PRELOAD"] = "/usr/lib/aarch64-linux-gnu/libgomp.so.1:" + os.environ.get("LD_PRELOAD", "")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from thesis.platforms.jetson_nano.tracker import (
    HierarchicalEdgeTracker, fast_argmax, subpixel_centroid, robust_crop
)


class ConfigurableBracketingTracker(HierarchicalEdgeTracker):
    """
    Production-identical subclass of HierarchicalEdgeTracker exposing all 7 module thresholds
    and stage switches cleanly without modifying locked tracker.py.
    """

    def __init__(
        self,
        engine_128_path,
        engine_256_path,
        t_track=0.20,
        t_coarse=0.14,
        pmr_thresh=3.2,
        pmr_floor=0.08,
        t_verify=0.35,
        smash_speed_thresh=20.0,
        vel_comp=0.28,
        stationary_frames_thresh=4,
        enable_global_rescue=True,
        enable_secondary_ver=True,
        enable_motion_check=True,
        enable_pmr_fallback=True,
        enable_smash_expansion=False,
        enable_reversal_damping=False,
        enable_static_fsm=False,
        motion_mask_thresh=0,
        max_miss=2,
        jump_gate=50.0,
    ):
        super().__init__(
            engine_128_path=engine_128_path,
            engine_256_path=engine_256_path,
            t_track=t_track,
            t_coarse=t_coarse,
            t_verify=t_verify,
            max_miss=max_miss,
            jump_gate=jump_gate,
            vel_comp=vel_comp,
            stationary_frames_thresh=stationary_frames_thresh,
            motion_mask_thresh=motion_mask_thresh,
            confirm_rescue=enable_motion_check,
        )
        self.pmr_thresh = float(pmr_thresh)
        self.pmr_floor = float(pmr_floor)
        self.smash_speed_thresh = float(smash_speed_thresh)
        self.adaptive_rescue = bool(enable_pmr_fallback)
        self.enable_global_rescue = bool(enable_global_rescue)
        self.enable_secondary_ver = bool(enable_secondary_ver)
        self.enable_smash_expansion = bool(enable_smash_expansion)
        self.enable_reversal_damping = bool(enable_reversal_damping)
        self.enable_static_fsm = bool(enable_static_fsm)

    def warmup(self, n_iters=15):
        dummy_128 = np.zeros((1, 9, 128, 128), dtype=np.float32)
        dummy_256 = np.zeros((1, 9, 144, 256), dtype=np.float32)
        for _ in range(n_iters):
            self.trt_128.infer(dummy_128)
            self.trt_256.infer(dummy_256)

    def process_frame(self, frame_orig, frame_id=None):
        if frame_id is None:
            frame_id = self.processed_frames

        h_f, w_f = frame_orig.shape[:2]
        scale_w = float(w_f) / 512.0
        scale_h = float(h_f) / 288.0

        self.frame_buffer.append(frame_orig)
        self.fid_buffer.append(frame_id)

        r_new = cv2.resize(frame_orig, (256, 144), interpolation=cv2.INTER_LINEAR)
        cur_slot = self.resized_slots[self.slot_idx % 3]
        cur_slot[:] = np.transpose(r_new, (2, 0, 1)) * self.norm_scale
        if self.motion_mask_thresh > 0:
            self.gray_slots[self.slot_idx % 3][:] = cv2.cvtColor(r_new, cv2.COLOR_BGR2GRAY)
        self.slot_idx += 1
        self.num_cached += 1

        if self.num_cached < 3:
            return None

        target_mid_fid = self.fid_buffer[1]
        t0 = time.perf_counter()

        pred_pt_orig = None
        retro_pred = None
        conf_out = 0.0
        mode_str = "SEARCH_LOST"
        engine_str = "NONE"
        local_success = False
        used_rescue = False

        # Stage 1: Local ROI Tracking Mode
        if not self.is_lost:
            speed = math.hypot(self.vx, self.vy)
            if speed <= 20.0 and self.miss_count == 0:
                crop_cx = self.last_x + self.vx
                crop_cy = self.last_y + self.vy
            else:
                crop_cx = self.last_x
                crop_cy = self.last_y

            # Module 5: Dynamic Smash Expansion (128x128 -> 160x160 -> bilinear resize 128x128)
            if self.enable_smash_expansion and speed > self.smash_speed_thresh:
                crop_r = 80
                gate = max(self.jump_gate * 1.5, speed * 1.6)
            else:
                crop_r = 64
                gate = self.jump_gate

            scale_factor = (crop_r * 2.0) / 128.0

            c0, _ = robust_crop(self.frame_buffer[0], crop_cx, crop_cy, crop_r, 128)
            c1, _ = robust_crop(self.frame_buffer[1], crop_cx, crop_cy, crop_r, 128)
            c2, _ = robust_crop(self.frame_buffer[2], crop_cx, crop_cy, crop_r, 128)

            self.buf_128[0, 0:3] = np.transpose(c0, (2, 0, 1)) * self.norm_scale
            self.buf_128[0, 3:6] = np.transpose(c1, (2, 0, 1)) * self.norm_scale
            self.buf_128[0, 6:9] = np.transpose(c2, (2, 0, 1)) * self.norm_scale

            out_128 = self.trt_128.infer(self.buf_128).squeeze()
            lx, ly, conf = fast_argmax(out_128)
            slx, sly = subpixel_centroid(out_128, lx, ly, win=2)
            engine_str = "128x128"

            dx = crop_cx - float(crop_r) + float(slx) * scale_factor
            dy = crop_cy - float(crop_r) + float(sly) * scale_factor
            jump = math.hypot(dx - self.last_x, dy - self.last_y)
            pass_gate = (jump <= gate)

            if conf >= self.t_track and pass_gate:
                self.miss_count = 0
                new_vx = dx - self.last_x
                new_vy = dy - self.last_y

                # Module 7: Static State Machine (Pre-Serve Hold & Dead-Ball Sleep)
                if self.enable_static_fsm:
                    disp = math.hypot(new_vx, new_vy)
                    if disp < 1.5:
                        self.stationary_frames += 1
                        self.is_stationary = True
                    else:
                        self.stationary_frames = 0
                        self.is_stationary = False

                    if self.stationary_frames >= self.stationary_frames_thresh:
                        self.is_lost = True
                        self.is_stationary = True
                        self.tentative = None
                        self.vx, self.vy = 0.0, 0.0
                        local_success = False
                    else:
                        # Module 6: Kinematic Reversal Damping & Stationary Hold freeze
                        v_dot = (new_vx * self.vx + new_vy * self.vy)
                        eff_comp = 0.0 if (self.is_stationary or (self.enable_reversal_damping and v_dot < 0)) else self.vel_comp
                        self.vx = 0.0 if self.is_stationary else new_vx
                        self.vy = 0.0 if self.is_stationary else new_vy
                        self.last_x = dx
                        self.last_y = dy
                        self.tentative = None
                        pred_x_512 = dx + eff_comp * new_vx
                        pred_y_512 = dy + eff_comp * new_vy
                        pred_pt_orig = (pred_x_512 * scale_w, pred_y_512 * scale_h)
                        conf_out = conf
                        mode_str = "STATIONARY_HOLD" if self.is_stationary else "LOCAL_TRACK"
                        local_success = True
                else:
                    self.stationary_frames = 0
                    self.is_stationary = False
                    v_dot = (new_vx * self.vx + new_vy * self.vy)
                    eff_comp = 0.0 if (self.enable_reversal_damping and v_dot < 0) else self.vel_comp
                    self.vx = new_vx
                    self.vy = new_vy
                    self.last_x = dx
                    self.last_y = dy
                    self.tentative = None
                    pred_x_512 = dx + eff_comp * new_vx
                    pred_y_512 = dy + eff_comp * new_vy
                    pred_pt_orig = (pred_x_512 * scale_w, pred_y_512 * scale_h)
                    conf_out = conf
                    mode_str = "LOCAL_TRACK"
                    local_success = True
            else:
                local_success = False
        else:
            local_success = False

        # Stage 2: Instant Coarse-to-Fine Global Recovery Mode
        if not local_success:
            can_rescue = self.enable_global_rescue or (target_mid_fid <= 20)
            if can_rescue:
                used_rescue = True
                self.buf_256[0, 0:3] = self.resized_slots[(self.slot_idx - 3) % 3]
                self.buf_256[0, 3:6] = self.resized_slots[(self.slot_idx - 2) % 3]
                self.buf_256[0, 6:9] = self.resized_slots[(self.slot_idx - 1) % 3]

                out_256 = self.trt_256.infer(self.buf_256).squeeze()
                if self.motion_mask_thresh > 0:
                    g_prev = self.gray_slots[(self.slot_idx - 3) % 3]
                    g_mid = self.gray_slots[(self.slot_idx - 2) % 3]
                    diff_256 = cv2.absdiff(g_mid, g_prev)
                    out_256 = out_256 * (diff_256 > self.motion_mask_thresh)
                gx, gy, conf_coarse = fast_argmax(out_256)
                sgx, sgy = subpixel_centroid(out_256, gx, gy, win=2)
                engine_str = "128+256" if not self.is_lost else "256x144"

                pass_coarse = False
                if conf_coarse >= self.t_coarse:
                    pass_coarse = True
                elif self.adaptive_rescue and conf_coarse >= self.pmr_floor:
                    mean_bg = float(np.mean(out_256)) + 1e-6
                    pmr = conf_coarse / mean_bg
                    if pmr >= self.pmr_thresh:
                        pass_coarse = True

                if pass_coarse:
                    cand_x = float(sgx) * 2.0
                    cand_y = float(sgy) * 2.0

                    accepted = False
                    if self.enable_secondary_ver:
                        v0, _ = robust_crop(self.frame_buffer[0], cand_x, cand_y, 64, 128)
                        v1, _ = robust_crop(self.frame_buffer[1], cand_x, cand_y, 64, 128)
                        v2, _ = robust_crop(self.frame_buffer[2], cand_x, cand_y, 64, 128)

                        self.buf_128[0, 0:3] = np.transpose(v0, (2, 0, 1)) * self.norm_scale
                        self.buf_128[0, 3:6] = np.transpose(v1, (2, 0, 1)) * self.norm_scale
                        self.buf_128[0, 6:9] = np.transpose(v2, (2, 0, 1)) * self.norm_scale

                        out_ver = self.trt_128.infer(self.buf_128).squeeze()
                        vx_loc, vy_loc, conf_ver = fast_argmax(out_ver)
                        svx, svy = subpixel_centroid(out_ver, vx_loc, vy_loc, win=2)
                        engine_str += "+128_ver"

                        if conf_ver >= self.t_verify:
                            fine_x = cand_x - 64.0 + float(svx)
                            fine_y = cand_y - 64.0 + float(svy)
                            conf_out = conf_ver
                            mode_str = "INSTANT_RESCUE"
                            accepted = True
                    else:
                        fine_x = cand_x
                        fine_y = cand_y
                        conf_out = conf_coarse
                        mode_str = "COARSE_RESCUE_ONLY"
                        accepted = True

                    if accepted:
                        # Secondary Verification Motion Check (2-hit displacement confirmation, tracker.py L440)
                        if self.confirm_rescue:
                            if self.tentative is not None:
                                tx, ty, tfid = self.tentative
                                jump = math.hypot(fine_x - tx, fine_y - ty)
                                if 2.0 <= jump <= self.jump_gate * 1.5:
                                    self.last_x, self.last_y = fine_x, fine_y
                                    self.vx = fine_x - tx
                                    self.vy = fine_y - ty
                                    self.is_lost = False
                                    self.miss_count = 0
                                    self.stationary_frames = 0
                                    pred_pt_orig = (fine_x * scale_w, fine_y * scale_h)
                                    retro_pred = (tfid, (tx * scale_w, ty * scale_h))
                                    self.tentative = None
                                else:
                                    self.tentative = (fine_x, fine_y, target_mid_fid)
                            else:
                                self.tentative = (fine_x, fine_y, target_mid_fid)
                                self.last_x, self.last_y = fine_x, fine_y
                        else:
                            self.last_x, self.last_y = fine_x, fine_y
                            self.vx = 0.0
                            self.vy = 0.0
                            self.is_lost = False
                            self.miss_count = 0
                            self.stationary_frames = 0
                            pred_pt_orig = (fine_x * scale_w, fine_y * scale_h)
                    else:
                        self.miss_count += 1
                        if self.miss_count >= self.max_miss:
                            self.is_lost = True
                            self.tentative = None
                            self.vx, self.vy = 0.0, 0.0
                else:
                    self.miss_count += 1
                    if self.miss_count >= self.max_miss:
                        self.is_lost = True
                        self.tentative = None
                        self.vx, self.vy = 0.0, 0.0
            else:
                self.miss_count += 1
                if self.miss_count >= self.max_miss:
                    self.is_lost = True
                    self.tentative = None
                    self.vx, self.vy = 0.0, 0.0

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.processed_frames += 1
        self.total_latency_ms += latency_ms

        return {
            "frame_id": target_mid_fid,
            "pred_point": pred_pt_orig,
            "retro_pred": retro_pred,
            "confidence": float(conf_out),
            "mode": mode_str,
            "engine": engine_str,
            "latency_ms": float(latency_ms),
            "local_only": bool(local_success),
            "used_rescue": bool(used_rescue),
        }


def load_ground_truth(csv_path):
    gt = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fid = int(float(row["Frame"]))
            vis = int(float(row["Visibility"]))
            x = float(row["X"]) if row["X"] != "" else 0.0
            y = float(row["Y"]) if row["Y"] != "" else 0.0
            gt[fid] = {"vis": vis, "x": x, "y": y}
    return gt


def run_realtime_clip(video_path, gt_path, tracker, tolerance=15.0):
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
    local_only_cnt = 0
    rescue_cnt = 0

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
    t_start_proc = time.perf_counter()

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
            latencies.append(tel["latency_ms"])
            if tel["local_only"]:
                local_only_cnt += 1
            if tel["used_rescue"]:
                rescue_cnt += 1

    total_time = time.perf_counter() - t_start_proc
    prod_thread.join()

    tp = fp = fn = total_visible = 0
    absent_total = absent_fp = 0
    tp_errors = []
    all_vis_errors = []

    for fid in range(total_frames):
        if fid not in gt_dict:
            continue
        gvis = gt_dict[fid]["vis"]
        gx = gt_dict[fid]["x"]
        gy = gt_dict[fid]["y"]
        pred = predictions.get(fid, None)

        if gvis == 1:
            total_visible += 1
            if pred is not None:
                dist = math.hypot(pred[0] - gx, pred[1] - gy)
                all_vis_errors.append(dist)
                if dist <= tolerance:
                    tp += 1
                    tp_errors.append(dist)
                else:
                    fp += 1
            else:
                fn += 1
        else:
            absent_total += 1
            if pred is not None:
                fp += 1
                absent_fp += 1

    return {
        "ingested": stats["ingested"],
        "dropped": stats["dropped"],
        "processed": stats["processed"],
        "elapsed_s": total_time,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "total_visible": total_visible,
        "absent_total": absent_total,
        "absent_fp": absent_fp,
        "latencies": latencies,
        "tp_errors": tp_errors,
        "all_vis_errors": all_vis_errors,
        "local_only_cnt": local_only_cnt,
        "rescue_cnt": rescue_cnt,
    }


def main():
    parser = argparse.ArgumentParser(description="Single-point real-time Jetson Nano threshold evaluator")
    parser.add_argument("--manifest", required=True, help="Path to immutable val_manifest.json")
    parser.add_argument("--max_clips", type=int, default=0, help="Limit clips for dry-run (0 = all)")
    parser.add_argument("--engine_128", default="/home/nano/Desktop/tracknet-series-pytorch/weights/miniroi_128x128_augmented.engine")
    parser.add_argument("--engine_256", default="/home/nano/Desktop/tracknet-series-pytorch/weights/miniroi_256x144_augmented.engine")
    parser.add_argument("--t_track", type=float, default=0.20)
    parser.add_argument("--t_coarse", type=float, default=0.14)
    parser.add_argument("--pmr_thresh", type=float, default=3.2)
    parser.add_argument("--pmr_floor", type=float, default=0.08)
    parser.add_argument("--t_verify", type=float, default=0.35)
    parser.add_argument("--smash_speed_thresh", type=float, default=20.0)
    parser.add_argument("--vel_comp", type=float, default=0.28)
    parser.add_argument("--stationary_frames", type=int, default=4)
    parser.add_argument("--enable_pmr", type=int, default=1)
    parser.add_argument("--enable_smash", type=int, default=0)
    parser.add_argument("--enable_reversal", type=int, default=0)
    parser.add_argument("--enable_static_fsm", type=int, default=0)
    parser.add_argument("--motion_mask_thresh", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=15.0)
    parser.add_argument("--out_json", default="", help="Optional path to save JSON result")
    args = parser.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    clips = manifest["clips"]
    if args.max_clips > 0:
        clips = clips[: args.max_clips]

    tracker = ConfigurableBracketingTracker(
        engine_128_path=args.engine_128,
        engine_256_path=args.engine_256,
        t_track=args.t_track,
        t_coarse=args.t_coarse,
        pmr_thresh=args.pmr_thresh,
        pmr_floor=args.pmr_floor,
        t_verify=args.t_verify,
        smash_speed_thresh=args.smash_speed_thresh,
        vel_comp=args.vel_comp,
        stationary_frames_thresh=args.stationary_frames,
        enable_global_rescue=True,
        enable_pmr_fallback=bool(args.enable_pmr),
        enable_smash_expansion=bool(args.enable_smash),
        enable_reversal_damping=bool(args.enable_reversal),
        enable_static_fsm=bool(args.enable_static_fsm),
        motion_mask_thresh=args.motion_mask_thresh,
    )
    tracker.warmup(15)

    tot_ingested = tot_dropped = tot_processed = 0
    tot_elapsed = 0.0
    tot_tp = tot_fp = tot_fn = tot_vis = 0
    tot_abs = tot_abs_fp = 0
    all_lats = []
    all_tp_errs = []
    all_vis_errs = []
    tot_local = tot_rescue = 0

    for c in clips:
        res = run_realtime_clip(c["remote_video"], c["remote_csv"], tracker, tolerance=args.tolerance)
        tot_ingested += res["ingested"]
        tot_dropped += res["dropped"]
        tot_processed += res["processed"]
        tot_elapsed += res["elapsed_s"]
        tot_tp += res["tp"]
        tot_fp += res["fp"]
        tot_fn += res["fn"]
        tot_vis += res["total_visible"]
        tot_abs += res["absent_total"]
        tot_abs_fp += res["absent_fp"]
        all_lats.extend(res["latencies"])
        all_tp_errs.extend(res["tp_errors"])
        all_vis_errs.extend(res["all_vis_errors"])
        tot_local += res["local_only_cnt"]
        tot_rescue += res["rescue_cnt"]

    precision = (tot_tp / (tot_tp + tot_fp) * 100.0) if (tot_tp + tot_fp) > 0 else 0.0
    recall = (tot_tp / tot_vis * 100.0) if tot_vis > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    drop_rate = (tot_dropped / tot_ingested * 100.0) if tot_ingested > 0 else 0.0
    fps = (tot_processed / tot_elapsed) if tot_elapsed > 0 else 0.0
    avg_lat = float(np.mean(all_lats)) if all_lats else 0.0
    p95_lat = float(np.percentile(all_lats, 95)) if all_lats else 0.0
    mean_err = float(np.mean(all_vis_errs)) if all_vis_errs else 0.0
    median_err = float(np.median(all_vis_errs)) if all_vis_errs else 0.0
    tp_mean_err = float(np.mean(all_tp_errs)) if all_tp_errs else 0.0
    bg_purity = ((tot_abs - tot_abs_fp) / tot_abs * 100.0) if tot_abs > 0 else 100.0
    tot_eval_steps = max(1, tot_local + tot_rescue)
    local_ratio = (tot_local / tot_eval_steps) * 100.0

    summary = {
        "val_clips": len(clips),
        "total_frames": tot_ingested,
        "dropped_frames": tot_dropped,
        "drop_rate_pct": round(drop_rate, 4),
        "fps": round(fps, 3),
        "avg_latency_ms": round(avg_lat, 3),
        "p95_latency_ms": round(p95_lat, 3),
        "tp": tot_tp,
        "fp": tot_fp,
        "fn": tot_fn,
        "total_visible": tot_vis,
        "absent_total": tot_abs,
        "absent_fp": tot_abs_fp,
        "background_purity_pct": round(bg_purity, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_err_px": round(mean_err, 3),
        "median_err_px": round(median_err, 3),
        "tp_mean_err_px": round(tp_mean_err, 3),
        "local_ratio_pct": round(local_ratio, 3),
        "rescue_calls": tot_rescue,
    }

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print("RESULT_JSON:" + json.dumps(summary))


if __name__ == "__main__":
    main()
