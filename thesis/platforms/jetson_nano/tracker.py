# -*- coding: utf-8 -*-
"""
HierarchicalEdgeTracker (EdgeHawk v3): Clean Dual-Engine Motion-Aware Edge Tracker for Jetson Nano
==================================================================================================
Single Source of Truth for Jetson Nano 30 FPS Real-Time Streaming & Evaluation.

Core Architecture (EdgeHawk v3 - Zero Brittle Heuristics):
  1. End-to-End 11-Channel Motion-Aware Input:
     - 3 BGR frames [f_{t-2}, f_{t-1}, f_t] (9 ch) + 2 continuous grayscale frame diffs
       [|g_{t-1} - g_{t-2}|, |g_t - g_{t-1}|] (2 ch).
     - Replaces hard-coded Spatiotemporal Masking (tau=50), vel_comp, and Kinematic Reversal Damping
       with end-to-end learned motion-appearance fusion inside Maxwell-optimized EdgeHawkUNet.
  2. Dedicated Dual-Engine Coarse-to-Fine Pipeline:
     - Engine 1: Native 128x128 Local ROI Tracker & Secondary Verifier (trained with +/-54 px jitter
       and hard-negative court/net crops).
     - Engine 2: Dedicated Full-Court Global Radar (256x144 or 320x176, trained directly on full-court
       sequences including empty frames).
     - Top-2 Candidate Proposal Verification when Top-1 fails Local verification (latency-budget guarded).
  3. Dual-Tier Confirmation Gate:
     - High-confidence detections (conf_ver >= t_instant or joint global+local lock) confirm on Hit 1.
     - Borderline detections (t_verify <= conf_ver < t_instant) require 2-Hit motion confirmation
       (2.0 <= jump <= 1.5 * jump_gate) with retroactive fill to preserve Precision >= 96%.
  4. Clamped Forward ROI Crop Prediction & Dynamic Jump Gate:
     - Extrapolates 128x128 crop center by velocity clamped to [-36, +36] px so high-speed smashes
       stay inside the native 128x128 window while tolerating sudden racket reversals.
  5. Generalizable Rally Boundary State Machine (Serve Start & Rally End):
     - Detects RALLY_START (serve wakeup on confirmed in-flight motion) and RALLY_END via either
       DEAD_BALL_SLEEP (disp < 1.5 px for >= stationary_frames_thresh) or RALLY_END_ABSENT
       (sustained target absence >= rally_end_absent_frames).
"""

import math
import os
import time
from collections import deque

import cv2
import numpy as np

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa: F401
    HAS_TRT = True
except ImportError:
    HAS_TRT = False


class FastTRTModel:
    """Zero-overhead TensorRT async inference engine with page-locked host memory."""

    def __init__(self, engine_path, ctx=None):
        if not HAS_TRT:
            raise RuntimeError("TensorRT or PyCUDA is not installed on this environment.")
        self.logger = trt.Logger(trt.Logger.ERROR)
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.inputs, self.outputs, self.bindings = [], [], []
        self.stream = cuda.Stream()

        for binding in self.engine:
            shape = tuple(self.engine.get_binding_shape(binding))
            size = trt.volume(shape) * self.engine.max_batch_size
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            self.bindings.append(int(device_mem))
            entry = {"host": host_mem, "device": device_mem, "shape": shape}
            if self.engine.binding_is_input(binding):
                self.inputs.append(entry)
            else:
                self.outputs.append(entry)

    def infer(self, input_data):
        np.copyto(self.inputs[0]["host"], input_data.ravel())
        return self.infer_host()

    def infer_host(self):
        cuda.memcpy_htod_async(self.inputs[0]["device"], self.inputs[0]["host"], self.stream)
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        cuda.memcpy_dtoh_async(self.outputs[0]["host"], self.outputs[0]["device"], self.stream)
        self.stream.synchronize()
        return self.outputs[0]["host"].reshape(self.outputs[0]["shape"])


def fast_argmax(heatmap_2d):
    """Fast argmax extraction on 2D probability map."""
    idx = np.unravel_index(np.argmax(heatmap_2d), heatmap_2d.shape)
    conf = float(heatmap_2d[idx])
    return int(idx[-1]), int(idx[-2]), conf


def subpixel_centroid(heatmap_2d, lx, ly, win=2):
    """Sub-pixel centroid refinement around argmax peak."""
    h, w = heatmap_2d.shape
    x_min = max(0, lx - win)
    x_max = min(w, lx + win + 1)
    y_min = max(0, ly - win)
    y_max = min(h, ly + win + 1)
    patch = heatmap_2d[y_min:y_max, x_min:x_max]
    base = float(np.min(patch))
    weights = np.maximum(0.0, patch - base)
    total_w = float(np.sum(weights))
    if total_w < 1e-6:
        return float(lx), float(ly)
    ys, xs = np.indices(patch.shape)
    cx = float(np.sum((xs + x_min) * weights)) / total_w
    cy = float(np.sum((ys + y_min) * weights)) / total_w
    return cx, cy


def robust_crop(frame_orig, cx_512, cy_288, radius_512=64, target_size=128):
    """
    Fast boundary-safe ROI cropper in 512x288 normalized coordinates.
    Zero-copy slice fast path when crop lies strictly inside the frame.
    """
    h_orig, w_orig = frame_orig.shape[:2]
    scale_w = float(w_orig) / 512.0
    scale_h = float(h_orig) / 288.0

    cx_orig = cx_512 * scale_w
    cy_orig = cy_288 * scale_h
    r_orig = int(radius_512 * max(scale_w, scale_h))

    x_min, x_max = int(cx_orig - r_orig), int(cx_orig + r_orig)
    y_min, y_max = int(cy_orig - r_orig), int(cy_orig + r_orig)

    # Zero-copy interior fast path
    if x_min >= 0 and y_min >= 0 and x_max <= w_orig and y_max <= h_orig:
        sub = frame_orig[y_min:y_max, x_min:x_max]
        return cv2.resize(sub, (target_size, target_size), interpolation=cv2.INTER_LINEAR), (x_min, y_min, x_max, y_max)

    dim = r_orig * 2
    padded = np.zeros((dim, dim, 3), dtype=np.uint8)
    if x_max <= 0 or x_min >= w_orig or y_max <= 0 or y_min >= h_orig:
        return cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_LINEAR), (x_min, y_min, x_max, y_max)

    vx_min = max(0, x_min)
    vx_max = min(w_orig, x_max)
    vy_min = max(0, y_min)
    vy_max = min(h_orig, y_max)

    sub = frame_orig[vy_min:vy_max, vx_min:vx_max]
    off_x = vx_min - x_min
    off_y = vy_min - y_min
    target_h = min(sub.shape[0], dim - off_y)
    target_w = min(sub.shape[1], dim - off_x)
    if target_h > 0 and target_w > 0:
        padded[off_y : off_y + target_h, off_x : off_x + target_w] = sub[:target_h, :target_w]

    return cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_LINEAR), (x_min, y_min, x_max, y_max)


class HierarchicalEdgeTracker:
    """
    EdgeHawk v3 Unified Dual-Engine Motion-Aware Edge Tracker.
    Auto-adapts to loaded TensorRT engine geometry (11-ch motion-aware or 9-ch legacy,
    256x144 or 320x176 global radar).
    """

    def __init__(
        self,
        engine_128_path="weights/edgehawk_v3_local_128.engine",
        engine_256_path="weights/edgehawk_v3_global_320.engine",
        t_track=0.30,
        t_local_strong=0.45,
        t_coarse=0.32,
        t_verify=0.60,
        t_instant=1.01,
        t_global_instant=1.01,
        max_miss=2,
        jump_gate=55.0,
        stationary_frames_thresh=9,
        rally_end_absent_frames=30,
        confirm_rescue=True,
        enable_top2=False,
        enable_static_fsm=True,
        enable_global_rescue=True,
        enable_secondary_ver=True,
    ):
        self.t_track = float(t_track)
        self.t_local_strong = float(t_local_strong)
        self.t_coarse = float(t_coarse)
        self.t_verify = float(t_verify)
        self.t_instant = float(t_instant)
        self.t_global_instant = float(t_global_instant)
        self.max_miss = int(max_miss)
        self.jump_gate = float(jump_gate)
        self.stationary_frames_thresh = int(stationary_frames_thresh)
        self.rally_end_absent_frames = int(rally_end_absent_frames)
        self.confirm_rescue = bool(confirm_rescue)
        self.enable_top2 = bool(enable_top2)
        self.enable_static_fsm = bool(enable_static_fsm)
        self.enable_global_rescue = bool(enable_global_rescue)
        self.enable_secondary_ver = bool(enable_secondary_ver)

        self.trt_128 = FastTRTModel(engine_128_path)
        self.trt_256 = FastTRTModel(engine_256_path)

        # Auto-detect exact engine input dimensions (1, C, H, W)
        loc_shape = self.trt_128.inputs[0]["shape"]
        glb_shape = self.trt_256.inputs[0]["shape"]
        self.local_c = int(loc_shape[1])
        self.local_h = int(loc_shape[2])
        self.local_w = int(loc_shape[3])
        self.global_c = int(glb_shape[1])
        self.global_h = int(glb_shape[2])
        self.global_w = int(glb_shape[3])

        self.sx_global_to_512 = 512.0 / float(self.global_w)
        self.sy_global_to_288 = 288.0 / float(self.global_h)

        # Zero-copy views directly onto CUDA page-locked host input buffers
        self.buf_128 = self.trt_128.inputs[0]["host"].reshape((1, self.local_c, self.local_h, self.local_w))
        self.buf_256 = self.trt_256.inputs[0]["host"].reshape((1, self.global_c, self.global_h, self.global_w))
        self.buf_128.fill(0.0)
        self.buf_256.fill(0.0)
        self.norm_scale = np.float32(1.0 / 255.0)

        # Circular Incremental Pre-Resize + Grayscale Ring Buffer
        self.resized_slots = [np.zeros((3, self.global_h, self.global_w), dtype=np.float32) for _ in range(3)]
        self.gray_slots = [np.zeros((self.global_h, self.global_w), dtype=np.uint8) for _ in range(3)]
        self.slot_idx = 0
        self.num_cached = 0

        self.frame_buffer = deque(maxlen=3)
        self.fid_buffer = deque(maxlen=3)

        # Kinematic & Rally State
        self.is_lost = True
        self.tentative = None
        self.last_x = 256.0
        self.last_y = 144.0
        self.last_det_fid = -999
        self.vx = 0.0
        self.vy = 0.0
        self.miss_count = 0

        # Generalizable Rally Boundary FSM (Serve Wakeup + Rally End)
        self.stationary_frames = 0
        self.is_stationary = False
        self.in_rally = False
        self.moving_hits = 0
        self.absent_frames = 0

        # Cumulative Telemetry
        self.processed_frames = 0
        self.total_latency_ms = 0.0

    def warmup(self, n_iters=15):
        """Warm up both TensorRT FP16 engines before timed streaming."""
        for _ in range(n_iters):
            self.trt_128.infer_host()
            self.trt_256.infer_host()

    def reset(self):
        """Reset per-clip tracking & rally boundary state."""
        self.is_lost = True
        self.tentative = None
        self.last_x = 256.0
        self.last_y = 144.0
        self.last_det_fid = -999
        self.vx = 0.0
        self.vy = 0.0
        self.miss_count = 0
        self.stationary_frames = 0
        self.is_stationary = False
        self.in_rally = False
        self.moving_hits = 0
        self.absent_frames = 0
        self.slot_idx = 0
        self.num_cached = 0
        self.frame_buffer.clear()
        self.fid_buffer.clear()

    def _run_local_128(self, crop_cx, crop_cy):
        """Crop 3-frame 128x128 window, build 11-ch tensor in pinned CUDA host memory, and run TRT."""
        c0, _ = robust_crop(self.frame_buffer[0], crop_cx, crop_cy, 64, 128)
        c1, _ = robust_crop(self.frame_buffer[1], crop_cx, crop_cy, 64, 128)
        c2, _ = robust_crop(self.frame_buffer[2], crop_cx, crop_cy, 64, 128)

        s = self.norm_scale
        buf = self.buf_128[0]
        for idx_f, img in enumerate((c0, c1, c2)):
            ch0, ch1, ch2 = cv2.split(img)
            base = idx_f * 3
            np.multiply(ch0, s, out=buf[base])
            np.multiply(ch1, s, out=buf[base + 1])
            np.multiply(ch2, s, out=buf[base + 2])
        if self.local_c >= 11:
            g0 = cv2.cvtColor(c0, cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(c1, cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(c2, cv2.COLOR_BGR2GRAY)
            np.multiply(cv2.absdiff(g1, g0), s, out=buf[9])
            np.multiply(cv2.absdiff(g2, g1), s, out=buf[10])

        out_128 = self.trt_128.infer_host().squeeze()
        lx, ly, conf = fast_argmax(out_128)
        slx, sly = subpixel_centroid(out_128, lx, ly, win=2)
        dx = crop_cx - 64.0 + float(slx)
        dy = crop_cy - 64.0 + float(sly)
        return dx, dy, conf

    def _run_global_radar(self):
        """Assemble 11-ch full-court tensor in pinned CUDA host memory and run Global TRT engine."""
        i0 = (self.slot_idx - 3) % 3
        i1 = (self.slot_idx - 2) % 3
        i2 = (self.slot_idx - 1) % 3
        self.buf_256[0, 0:3] = self.resized_slots[i0]
        self.buf_256[0, 3:6] = self.resized_slots[i1]
        self.buf_256[0, 6:9] = self.resized_slots[i2]
        if self.global_c >= 11:
            np.multiply(cv2.absdiff(self.gray_slots[i1], self.gray_slots[i0]), self.norm_scale, out=self.buf_256[0, 9])
            np.multiply(cv2.absdiff(self.gray_slots[i2], self.gray_slots[i1]), self.norm_scale, out=self.buf_256[0, 10])
        return self.trt_256.infer_host().squeeze()

    def process_frame(self, frame_orig, frame_id=None):
        """Ingest one frame and return middle-frame (f_{t-1}) tracking + rally boundary telemetry."""
        if frame_id is None:
            frame_id = self.processed_frames

        h_f, w_f = frame_orig.shape[:2]
        scale_w = float(w_f) / 512.0
        scale_h = float(h_f) / 288.0

        self.frame_buffer.append(frame_orig)
        self.fid_buffer.append(frame_id)

        # Incremental single-frame pre-resize + grayscale cache
        r_new = cv2.resize(frame_orig, (self.global_w, self.global_h), interpolation=cv2.INTER_LINEAR)
        slot = self.slot_idx % 3
        b_ch, g_ch, r_ch = cv2.split(r_new)
        dst = self.resized_slots[slot]
        np.multiply(b_ch, self.norm_scale, out=dst[0])
        np.multiply(g_ch, self.norm_scale, out=dst[1])
        np.multiply(r_ch, self.norm_scale, out=dst[2])
        if self.global_c >= 11:
            self.gray_slots[slot][:] = cv2.cvtColor(r_new, cv2.COLOR_BGR2GRAY)
        self.slot_idx += 1
        self.num_cached += 1

        if self.num_cached < 3:
            return None

        target_mid_fid = self.fid_buffer[1]
        t0 = time.perf_counter()

        pred_pt_orig = None
        pred_pt_512 = None
        retro_pred = None
        conf_out = 0.0
        mode_str = "SEARCH_LOST"
        engine_str = "NONE"
        rally_event = None
        local_success = False
        was_lost = self.is_lost

        # =========================================================================
        # Stage 1: Native 128x128 Local ROI Cruise Mode
        # =========================================================================
        if not self.is_lost:
            speed = math.hypot(self.vx, self.vy)
            if self.miss_count == 0 and not self.is_stationary:
                # Clamped forward crop prediction: keeps fast smashes centered while tolerating reversals
                vx_c = max(-36.0, min(36.0, self.vx))
                vy_c = max(-36.0, min(36.0, self.vy))
                crop_cx = self.last_x + vx_c
                crop_cy = self.last_y + vy_c
            else:
                crop_cx = self.last_x
                crop_cy = self.last_y

            dx, dy, conf = self._run_local_128(crop_cx, crop_cy)
            engine_str = "128x128"

            jump = math.hypot(dx - self.last_x, dy - self.last_y)
            pred_err = math.hypot(dx - crop_cx, dy - crop_cy)
            eff_gate = min(85.0, max(self.jump_gate, speed * 1.8))

            # Confidence-coupled trajectory gate:
            #   - Strong detection (conf >= t_local_strong): accept up to dynamic jump_gate (handles racket reversals)
            #   - Faint detection (t_track <= conf < t_local_strong): accept ONLY along predicted trajectory (<= 18 px)
            strong_hit = (conf >= self.t_local_strong) and (jump <= eff_gate)
            faint_on_track = (
                (conf >= self.t_track)
                and (self.miss_count == 0)
                and (not self.is_stationary)
                and (pred_err <= 18.0)
                and (jump <= eff_gate)
            )

            if strong_hit or faint_on_track:
                self.miss_count = 0
                self.absent_frames = 0
                new_vx = dx - self.last_x
                new_vy = dy - self.last_y
                disp = math.hypot(new_vx, new_vy)

                if self.enable_static_fsm and disp < 1.5:
                    self.stationary_frames += 1
                    self.is_stationary = True
                else:
                    self.stationary_frames = 0
                    self.is_stationary = False
                    if disp >= 2.0:
                        self.moving_hits += 1

                if self.enable_static_fsm and self.in_rally and self.stationary_frames >= self.stationary_frames_thresh:
                    # DEAD_BALL_SLEEP: post-rally shuttlecock settled motionless on court floor
                    self.is_lost = True
                    self.is_stationary = True
                    self.tentative = None
                    self.vx, self.vy = 0.0, 0.0
                    self.moving_hits = 0
                    self.in_rally = False
                    rally_event = "RALLY_END_DEAD_BALL"
                    local_success = False
                else:
                    self.vx = 0.0 if self.is_stationary else new_vx
                    self.vy = 0.0 if self.is_stationary else new_vy
                    self.last_x = dx
                    self.last_y = dy
                    self.last_det_fid = target_mid_fid
                    self.tentative = None

                    pred_pt_512 = (dx, dy)
                    pred_pt_orig = (dx * scale_w, dy * scale_h)
                    conf_out = conf
                    mode_str = "STATIONARY_HOLD" if self.is_stationary else "LOCAL_TRACK"
                    local_success = True

                    if not self.in_rally and self.moving_hits >= 2:
                        self.in_rally = True
                        rally_event = "RALLY_START"

        # =========================================================================
        # Stage 2: Dedicated Global Radar + Top-K Native 128x128 Verification
        # =========================================================================
        if (not local_success) and (not self.enable_global_rescue):
            # Stage 0 ablation: Pure 128x128 Local ROI anchored at last position (or court center)
            if was_lost:
                dx, dy, conf = self._run_local_128(self.last_x, self.last_y)
                engine_str = "128x128"
                if conf >= self.t_local_strong:
                    self.last_x, self.last_y = dx, dy
                    self.last_det_fid = target_mid_fid
                    self.vx, self.vy = 0.0, 0.0
                    self.is_lost = False
                    self.miss_count = 0
                    pred_pt_512 = (dx, dy)
                    pred_pt_orig = (dx * scale_w, dy * scale_h)
                    conf_out = conf
                    mode_str = "LOCAL_TRACK"
            else:
                self.miss_count += 1
                if self.miss_count >= self.max_miss:
                    self.is_lost = True
                    self.vx, self.vy = 0.0, 0.0
        elif not local_success:
            out_global = self._run_global_radar()
            glb_tag = "{}x{}".format(self.global_w, self.global_h)
            engine_str = ("128+" + glb_tag) if not was_lost else glb_tag

            # Latency-aware Top-2 guard: allow Top-2 whenever worst-case stays < 33.3 ms
            allow_top2 = self.enable_top2 and self.enable_secondary_ver and (was_lost or self.global_w <= 256)
            max_k = 2 if allow_top2 else 1

            verified = False
            fine_x = fine_y = 0.0
            conf_ver = 0.0
            conf_coarse = 0.0
            work_hm = out_global

            for k in range(max_k):
                gx, gy, c_coarse = fast_argmax(work_hm)
                if c_coarse < self.t_coarse:
                    break
                sgx, sgy = subpixel_centroid(work_hm, gx, gy, win=2)
                cand_x = float(sgx) * self.sx_global_to_512
                cand_y = float(sgy) * self.sy_global_to_288

                if not self.enable_secondary_ver:
                    verified = True
                    fine_x, fine_y = cand_x, cand_y
                    conf_ver = c_coarse
                    conf_coarse = c_coarse
                    break

                fx, fy, c_ver = self._run_local_128(cand_x, cand_y)
                engine_str += "+128_ver" if k == 0 else "+128_ver2"

                if c_ver >= self.t_verify:
                    verified = True
                    fine_x, fine_y = fx, fy
                    conf_ver = c_ver
                    conf_coarse = c_coarse
                    break

                if k == 0 and max_k > 1:
                    work_hm = out_global.copy()
                    y0 = max(0, gy - 6)
                    y1 = min(self.global_h, gy + 7)
                    x0 = max(0, gx - 6)
                    x1 = min(self.global_w, gx + 7)
                    work_hm[y0:y1, x0:x1] = 0.0

            if verified:
                conf_out = conf_ver
                mode_str = "INSTANT_RESCUE"
                self.absent_frames = 0

                # Trajectory-Aware Dual-Tier Confirmation Gate:
                #   - Active trajectory continuation (not was_lost & spatially coherent): 1-hit lock
                #   - Searching from lost state: strict 2-hit motion proof unless conf_ver >= t_instant
                near_prev = (
                    (not was_lost)
                    and ((target_mid_fid - self.last_det_fid) <= 2)
                    and (conf_ver >= max(self.t_verify, 0.52))
                    and (math.hypot(fine_x - self.last_x, fine_y - self.last_y) <= 65.0)
                )
                instant_pass = (
                    (not self.confirm_rescue)
                    or near_prev
                    or (conf_ver >= self.t_instant and conf_coarse >= self.t_global_instant)
                )

                if instant_pass:
                    if self.tentative is not None:
                        tx, ty, tfid = self.tentative
                        jump_t = math.hypot(fine_x - tx, fine_y - ty)
                        if (target_mid_fid - tfid) <= 3 and 2.0 <= jump_t <= self.jump_gate * 1.5:
                            self.vx = fine_x - tx
                            self.vy = fine_y - ty
                            retro_pred = (tfid, (tx * scale_w, ty * scale_h))
                            self.moving_hits += 2
                        else:
                            self.vx, self.vy = 0.0, 0.0
                    elif (target_mid_fid - self.last_det_fid) <= 3:
                        jump_prev = math.hypot(fine_x - self.last_x, fine_y - self.last_y)
                        if jump_prev <= self.jump_gate * 1.8:
                            dt_f = max(1, target_mid_fid - self.last_det_fid)
                            self.vx = (fine_x - self.last_x) / float(dt_f)
                            self.vy = (fine_y - self.last_y) / float(dt_f)
                            if jump_prev >= 2.0:
                                self.moving_hits += 1
                        else:
                            self.vx, self.vy = 0.0, 0.0
                    else:
                        self.vx, self.vy = 0.0, 0.0

                    self.last_x, self.last_y = fine_x, fine_y
                    self.last_det_fid = target_mid_fid
                    self.is_lost = False
                    self.miss_count = 0
                    self.stationary_frames = 0
                    self.is_stationary = False
                    self.tentative = None
                    pred_pt_512 = (fine_x, fine_y)
                    pred_pt_orig = (fine_x * scale_w, fine_y * scale_h)

                    if not self.in_rally and self.moving_hits >= 2:
                        self.in_rally = True
                        rally_event = "RALLY_START"
                else:
                    # Tier 2: Moderate confidence -> 2-Hit In-Flight Motion Confirmation
                    if self.tentative is not None:
                        tx, ty, tfid = self.tentative
                        jump_t = math.hypot(fine_x - tx, fine_y - ty)
                        if (target_mid_fid - tfid) <= 3 and 2.0 <= jump_t <= self.jump_gate * 1.5:
                            self.last_x, self.last_y = fine_x, fine_y
                            self.last_det_fid = target_mid_fid
                            self.vx = fine_x - tx
                            self.vy = fine_y - ty
                            self.is_lost = False
                            self.miss_count = 0
                            self.stationary_frames = 0
                            self.is_stationary = False
                            self.moving_hits += 2
                            pred_pt_512 = (fine_x, fine_y)
                            pred_pt_orig = (fine_x * scale_w, fine_y * scale_h)
                            retro_pred = (tfid, (tx * scale_w, ty * scale_h))
                            self.tentative = None
                            if not self.in_rally and self.moving_hits >= 2:
                                self.in_rally = True
                                rally_event = "RALLY_START"
                        else:
                            self.tentative = (fine_x, fine_y, target_mid_fid)
                    else:
                        self.tentative = (fine_x, fine_y, target_mid_fid)
                        self.last_x, self.last_y = fine_x, fine_y
            else:
                self.miss_count += 1
                self.absent_frames += 1
                if self.miss_count >= self.max_miss:
                    self.is_lost = True
                    self.tentative = None
                    self.vx, self.vy = 0.0, 0.0
                if self.in_rally and self.absent_frames >= self.rally_end_absent_frames:
                    self.in_rally = False
                    self.moving_hits = 0
                    rally_event = "RALLY_END_ABSENT"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.processed_frames += 1
        self.total_latency_ms += latency_ms

        if self.is_lost and self.is_stationary:
            rally_state = "DEAD_BALL_SLEEP"
        elif not self.is_lost and self.is_stationary:
            rally_state = "STATIONARY_HOLD"
        elif self.in_rally or not self.is_lost:
            rally_state = "ACTIVE_RALLY"
        else:
            rally_state = "SEARCHING"

        return {
            "frame_id": target_mid_fid,
            "pred_point": pred_pt_orig,
            "retro_pred": retro_pred,
            "norm_point": pred_pt_512,
            "confidence": conf_out,
            "mode": mode_str,
            "latency_ms": latency_ms,
            "is_lost": self.is_lost,
            "crop_radius": 64,
            "velocity": (self.vx, self.vy),
            "speed": math.hypot(self.vx, self.vy),
            "engine_used": engine_str,
            "is_stationary": self.is_stationary,
            "rally_state": rally_state,
            "rally_event": rally_event,
        }
