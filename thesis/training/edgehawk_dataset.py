# -*- coding: utf-8 -*-
"""
Zero-Leakage High-Throughput Dataset & Loss Utilities for EdgeHawk v3 Training.

Strict Data Hygiene:
  - Reads ONLY splits/train.txt (113 clips, 54,769 frames) for training
  - Reads ONLY splits/val.txt   (33 clips, 14,627 frames) for validation
  - NEVER accesses TrackNetV2/Test (sealed for physical Jetson Nano final evaluation)

11-Channel Input Contract (bit-exact with Jetson Nano BGR OpenCV runtime):
  - Channels 0..2: BGR frame f_{t-1} / 255.0
  - Channels 3..5: BGR frame f_t     / 255.0
  - Channels 6..8: BGR frame f_{t+1} / 255.0
  - Channel  9:    |gray(f_t)   - gray(f_{t-1})| / 255.0
  - Channel  10:   |gray(f_{t+1}) - gray(f_t)|   / 255.0
"""

import csv
import math
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

DEFAULT_PROCESSED_ROOT = r"e:\Thesis\tracknet-series-pytorch\dataset\processed\tracknet_dataset_512x288"
DEFAULT_CACHE_DIR = r"e:\Thesis\scratch\edgehawk_cache"


def load_split_records(processed_root, split_name):
    """Load ordered clip frame records strictly from splits/{split_name}.txt."""
    split_file = os.path.join(processed_root, "splits", f"{split_name}.txt")
    with open(split_file, "r", encoding="utf-8") as f:
        clips = [ln.strip() for ln in f if ln.strip()]

    records = []
    clip_ranges = []
    for clip_id, clip_name in enumerate(clips):
        seq_dir = os.path.join(processed_root, "sequences", clip_name)
        ann_path = os.path.join(seq_dir, "annotations.csv")
        start_idx = len(records)
        with open(ann_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append({
                    "clip_id": clip_id,
                    "clip_name": clip_name,
                    "frame_idx": int(row["frame"]),
                    "vis": int(row["visibility"]),
                    "x": float(row["x_model"]),
                    "y": float(row["y_model"]),
                    "img_path": os.path.join(seq_dir, row["frame_file"]),
                })
        clip_ranges.append((start_idx, len(records)))

    # Compute ground-truth frame-to-frame speed (512x288 coords) for hard-example weighting
    for start_idx, end_idx in clip_ranges:
        for i in range(start_idx, end_idx):
            spd = 0.0
            if records[i]["vis"] == 1:
                if i > start_idx and records[i - 1]["vis"] == 1:
                    spd = max(spd, math.hypot(records[i]["x"] - records[i - 1]["x"],
                                              records[i]["y"] - records[i - 1]["y"]))
                if i + 1 < end_idx and records[i + 1]["vis"] == 1:
                    spd = max(spd, math.hypot(records[i + 1]["x"] - records[i]["x"],
                                              records[i + 1]["y"] - records[i]["y"]))
            records[i]["speed"] = spd

    # Valid center indices (i-1, i, i+1 all inside same clip)
    valid_indices = []
    for start_idx, end_idx in clip_ranges:
        for i in range(start_idx + 1, end_idx - 1):
            valid_indices.append(i)

    return records, np.asarray(valid_indices, dtype=np.int32)


def _read_and_resize(args):
    idx, path, target_w, target_h = args
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return idx, np.zeros((target_h, target_w, 3), dtype=np.uint8)
    if img.shape[1] != target_w or img.shape[0] != target_h:
        img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return idx, img


def ensure_frame_cache(processed_root, split_name, target_w, target_h, cache_dir=DEFAULT_CACHE_DIR, workers=12):
    """
    Build or reuse a contiguous uint8 .npy array of shape (N, target_h, target_w, 3) in BGR order.
    Eliminates PNG decode overhead during training.
    """
    os.makedirs(cache_dir, exist_ok=True)
    npy_path = os.path.join(cache_dir, f"{split_name}_{target_w}x{target_h}.npy")
    meta_path = os.path.join(cache_dir, f"{split_name}_meta.npz")

    records, valid_indices = load_split_records(processed_root, split_name)
    n_frames = len(records)

    if not os.path.exists(meta_path):
        vis = np.asarray([r["vis"] for r in records], dtype=np.uint8)
        xs = np.asarray([r["x"] for r in records], dtype=np.float32)
        ys = np.asarray([r["y"] for r in records], dtype=np.float32)
        spds = np.asarray([r["speed"] for r in records], dtype=np.float32)
        np.savez(meta_path, vis=vis, x=xs, y=ys, speed=spds, valid_indices=valid_indices)

    if os.path.exists(npy_path):
        arr = np.load(npy_path, mmap_mode="r")
        if arr.shape == (n_frames, target_h, target_w, 3):
            return npy_path, meta_path

    # Fast path: downsample from existing 512x288 memmap instead of re-decoding PNGs
    src_512 = os.path.join(cache_dir, f"{split_name}_512x288.npy")
    if (target_w != 512 or target_h != 288) and os.path.exists(src_512):
        src_arr = np.load(src_512, mmap_mode="r")
        if src_arr.shape == (n_frames, 288, 512, 3):
            print(f"[CACHE] Fast-resizing {split_name} ({n_frames} frames) 512x288 -> {target_w}x{target_h}", flush=True)
            mm = np.lib.format.open_memmap(
                npy_path, mode="w+", dtype=np.uint8, shape=(n_frames, target_h, target_w, 3)
            )
            for i in range(n_frames):
                mm[i] = cv2.resize(src_arr[i], (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            mm.flush()
            del mm
            print(f"[CACHE] Done: {npy_path}", flush=True)
            return npy_path, meta_path

    print(f"[CACHE] Building {split_name} cache ({n_frames} frames @ {target_w}x{target_h}) -> {npy_path}", flush=True)
    mm = np.lib.format.open_memmap(
        npy_path, mode="w+", dtype=np.uint8, shape=(n_frames, target_h, target_w, 3)
    )
    tasks = [(i, records[i]["img_path"], target_w, target_h) for i in range(n_frames)]
    chunk = 2000
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for start in range(0, n_frames, chunk):
            for idx, img in ex.map(_read_and_resize, tasks[start : start + chunk]):
                mm[idx] = img
            mm.flush()
    del mm
    print(f"[CACHE] Done: {npy_path}", flush=True)
    return npy_path, meta_path


def make_gaussian_heatmap(h, w, cx, cy, sigma=2.0):
    """Generate smooth sub-pixel 2D Gaussian heatmap in [0, 1] with peak 1.0."""
    hm = np.zeros((h, w), dtype=np.float32)
    if cx < 0.0 or cx >= float(w) or cy < 0.0 or cy >= float(h):
        return hm
    rad = int(math.ceil(sigma * 3.5))
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1 = max(0, ix - rad), min(w, ix + rad + 1)
    y0, y1 = max(0, iy - rad), min(h, iy + rad + 1)
    if x1 <= x0 or y1 <= y0:
        return hm
    xs = np.arange(x0, x1, dtype=np.float32) - np.float32(cx)
    ys = np.arange(y0, y1, dtype=np.float32) - np.float32(cy)
    dist2 = ys[:, None] ** 2 + xs[None, :] ** 2
    hm[y0:y1, x0:x1] = np.exp(-dist2 / (2.0 * sigma * sigma))
    # Guarantee peak pixel hits 1.0 for sharp focal positive anchor
    px = min(max(ix, 0), w - 1)
    py = min(max(iy, 0), h - 1)
    hm[py, px] = 1.0
    return hm


def photometric_augment_triplet(f0, f1, f2, rng):
    """Apply consistent brightness/contrast/color-temperature jitter across all 3 BGR frames."""
    alpha = rng.uniform(0.75, 1.25)
    beta = rng.uniform(-18.0, 18.0)
    gains = rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
    scale = (alpha * gains).astype(np.float32)
    out = []
    for f in (f0, f1, f2):
        aug = f.astype(np.float32) * scale + beta
        out.append(np.clip(aug, 0.0, 255.0).astype(np.uint8))
    return out[0], out[1], out[2]


def build_11ch_input(f0, f1, f2):
    """
    Build exact 11-channel float32 tensor (11, H, W) matching Jetson Nano runtime:
      0..8: BGR triplets / 255.0
      9:    |gray(f1) - gray(f0)| / 255.0
      10:   |gray(f2) - gray(f1)| / 255.0
    """
    g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
    d0 = cv2.absdiff(g1, g0)
    d1 = cv2.absdiff(g2, g1)

    h, w = f0.shape[:2]
    inp = np.empty((11, h, w), dtype=np.float32)
    inv = np.float32(1.0 / 255.0)
    inp[0:3] = np.transpose(f0, (2, 0, 1)) * inv
    inp[3:6] = np.transpose(f1, (2, 0, 1)) * inv
    inp[6:9] = np.transpose(f2, (2, 0, 1)) * inv
    inp[9] = d0 * inv
    inp[10] = d1 * inv
    return inp


def crop_patch_512(frame_512, cx, cy, radius=64, target_size=128):
    """Exact mirror of tracker.robust_crop operating on 512x288 uint8 frames."""
    h_orig, w_orig = frame_512.shape[:2]
    r = int(round(radius))
    x_min = int(round(cx)) - r
    y_min = int(round(cy)) - r
    dim = r * 2
    x_max = x_min + dim
    y_max = y_min + dim

    padded = np.zeros((dim, dim, 3), dtype=np.uint8)
    if x_max > 0 and x_min < w_orig and y_max > 0 and y_min < h_orig:
        vx0 = max(0, x_min)
        vx1 = min(w_orig, x_max)
        vy0 = max(0, y_min)
        vy1 = min(h_orig, y_max)
        sub = frame_512[vy0:vy1, vx0:vx1]
        ox = vx0 - x_min
        oy = vy0 - y_min
        th = min(sub.shape[0], dim - oy)
        tw = min(sub.shape[1], dim - ox)
        if th > 0 and tw > 0:
            padded[oy : oy + th, ox : ox + tw] = sub[:th, :tw]

    if dim != target_size:
        patch = cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    else:
        patch = padded
    return patch, float(x_min), float(y_min), float(dim)


class EdgeHawkGlobalDataset(Dataset):
    """Full-court Global Radar dataset backed by OS-cached memmap (Windows-spawn safe, zero RAM duplication)."""

    def __init__(self, npy_path, meta_path, target_w, target_h, is_train=True, sigma=1.8, load_ram=False):
        self.target_w = int(target_w)
        self.target_h = int(target_h)
        self.is_train = bool(is_train)
        self.sigma = float(sigma)
        self.npy_path = npy_path
        self.frames = None

        meta = np.load(meta_path)
        self.vis = meta["vis"]
        self.xs = meta["x"]
        self.ys = meta["y"]
        self.speeds = meta["speed"]
        self.valid_indices = meta["valid_indices"]

        self.sx = float(self.target_w) / 512.0
        self.sy = float(self.target_h) / 288.0

    def _get_frames(self):
        if self.frames is None:
            self.frames = np.load(self.npy_path, mmap_mode="r")
        return self.frames

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        frames = self._get_frames()
        i = int(self.valid_indices[idx])
        f0 = frames[i - 1]
        f1 = frames[i]
        f2 = frames[i + 1]
        vis = int(self.vis[i])
        gx = float(self.xs[i]) * self.sx
        gy = float(self.ys[i]) * self.sy
        spd = float(self.speeds[i])
        y512 = float(self.ys[i])

        if self.is_train:
            rng = np.random
            if rng.rand() < 0.5:
                f0, f2 = f2, f0
            if rng.rand() < 0.5:
                f0 = f0[:, ::-1, :].copy()
                f1 = f1[:, ::-1, :].copy()
                f2 = f2[:, ::-1, :].copy()
                if vis == 1:
                    gx = (self.target_w - 1.0) - gx
            if rng.rand() < 0.75:
                f0, f1, f2 = photometric_augment_triplet(f0, f1, f2, rng)
            if rng.rand() < 0.50:
                sc = rng.uniform(0.92, 1.08)
                tx = rng.uniform(-0.06 * self.target_w, 0.06 * self.target_w)
                ty = rng.uniform(-0.06 * self.target_h, 0.06 * self.target_h)
                cx_img = self.target_w * 0.5
                cy_img = self.target_h * 0.5
                M = np.array([
                    [sc, 0.0, (1.0 - sc) * cx_img + tx],
                    [0.0, sc, (1.0 - sc) * cy_img + ty],
                ], dtype=np.float32)
                f0 = cv2.warpAffine(f0, M, (self.target_w, self.target_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
                f1 = cv2.warpAffine(f1, M, (self.target_w, self.target_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
                f2 = cv2.warpAffine(f2, M, (self.target_w, self.target_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
                if vis == 1:
                    gx = sc * gx + M[0, 2]
                    gy = sc * gy + M[1, 2]
                    if gx < 0.0 or gx >= self.target_w or gy < 0.0 or gy >= self.target_h:
                        vis = 0

        inp = build_11ch_input(f0, f1, f2)
        if vis == 1:
            hm = make_gaussian_heatmap(self.target_h, self.target_w, gx, gy, sigma=self.sigma)
        else:
            hm = np.zeros((self.target_h, self.target_w), dtype=np.float32)

        weight = 1.0
        if self.is_train and vis == 1 and (y512 > 144.0 or spd > 12.0):
            weight = 1.5

        return (
            torch.from_numpy(inp),
            torch.from_numpy(hm[None, :, :]),
            torch.tensor(weight, dtype=torch.float32),
            torch.tensor(vis, dtype=torch.int64),
            torch.tensor([gx, gy], dtype=torch.float32),
        )


class EdgeHawkLocalDataset(Dataset):
    """
    Native 128x128 Local ROI dataset backed by 512x288 memmap.
    Includes full-range spatial jitter (+/-54 px), mild scale jitter, and hard-negative crops.
    """

    def __init__(self, npy_path, meta_path, is_train=True, sigma=2.2, hard_neg_prob=0.15):
        self.is_train = bool(is_train)
        self.sigma = float(sigma)
        self.hard_neg_prob = float(hard_neg_prob)
        self.npy_path = npy_path
        self.frames = None  # Lazily opened per DataLoader worker

        meta = np.load(meta_path)
        self.vis = meta["vis"]
        self.xs = meta["x"]
        self.ys = meta["y"]
        self.speeds = meta["speed"]
        self.valid_indices = meta["valid_indices"]

    def _get_frames(self):
        if self.frames is None:
            self.frames = np.load(self.npy_path, mmap_mode="r")
        return self.frames

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        frames = self._get_frames()
        i = int(self.valid_indices[idx])
        f0 = frames[i - 1]
        f1 = frames[i]
        f2 = frames[i + 1]
        vis = int(self.vis[i])
        bx = float(self.xs[i])
        by = float(self.ys[i])
        spd = float(self.speeds[i])

        if self.is_train:
            rng = np.random
            radius = rng.uniform(56.0, 72.0) if rng.rand() < 0.5 else 64.0
            make_hard_neg = (vis == 0) or (rng.rand() < self.hard_neg_prob)
            if make_hard_neg:
                # Sample hard negative crop far from shuttlecock (focused on active court/net/players)
                cx = rng.uniform(64.0, 448.0)
                cy = rng.uniform(60.0, 260.0)
                if vis == 1:
                    for _ in range(8):
                        if math.hypot(cx - bx, cy - by) >= 92.0:
                            break
                        cx = rng.uniform(64.0, 448.0)
                        cy = rng.uniform(60.0, 260.0)
                crop_vis = 0
            else:
                # Mix moderate cruise jitter (+/-28) and wide smash/rescue jitter (+/-54)
                max_j = 28.0 if rng.rand() < 0.45 else 54.0
                jx = rng.uniform(-max_j, max_j)
                jy = rng.uniform(-max_j, max_j)
                cx = bx + jx
                cy = by + jy
                crop_vis = 1

            c0, x0, y0, dim = crop_patch_512(f0, cx, cy, radius=radius, target_size=128)
            c1, _, _, _ = crop_patch_512(f1, cx, cy, radius=radius, target_size=128)
            c2, _, _, _ = crop_patch_512(f2, cx, cy, radius=radius, target_size=128)

            lx = (bx - x0) * (128.0 / dim)
            ly = (by - y0) * (128.0 / dim)
            if crop_vis == 1 and (lx < 1.0 or lx >= 127.0 or ly < 1.0 or ly >= 127.0):
                crop_vis = 0

            if rng.rand() < 0.5:
                c0, c2 = c2, c0
            if rng.rand() < 0.5:
                c0 = c0[:, ::-1, :].copy()
                c1 = c1[:, ::-1, :].copy()
                c2 = c2[:, ::-1, :].copy()
                if crop_vis == 1:
                    lx = 127.0 - lx
            if rng.rand() < 0.75:
                c0, c1, c2 = photometric_augment_triplet(c0, c1, c2, rng)
        else:
            # Deterministic validation crops: realistic off-center jitter (+ deterministic hard neg for vis==0)
            val_rng = np.random.RandomState(i * 131 + 7)
            radius = 64.0
            if vis == 1:
                cx = bx + val_rng.uniform(-32.0, 32.0)
                cy = by + val_rng.uniform(-32.0, 32.0)
                crop_vis = 1
            else:
                cx = val_rng.uniform(80.0, 432.0)
                cy = val_rng.uniform(60.0, 240.0)
                crop_vis = 0
            c0, x0, y0, dim = crop_patch_512(f0, cx, cy, radius=radius, target_size=128)
            c1, _, _, _ = crop_patch_512(f1, cx, cy, radius=radius, target_size=128)
            c2, _, _, _ = crop_patch_512(f2, cx, cy, radius=radius, target_size=128)
            lx = (bx - x0) * (128.0 / dim)
            ly = (by - y0) * (128.0 / dim)

        inp = build_11ch_input(c0, c1, c2)
        if crop_vis == 1:
            hm = make_gaussian_heatmap(128, 128, lx, ly, sigma=self.sigma)
        else:
            hm = np.zeros((128, 128), dtype=np.float32)

        weight = 1.0
        if self.is_train and crop_vis == 1 and (by > 144.0 or spd > 12.0):
            weight = 1.5

        return (
            torch.from_numpy(inp),
            torch.from_numpy(hm[None, :, :]),
            torch.tensor(weight, dtype=torch.float32),
            torch.tensor(crop_vis, dtype=torch.int64),
            torch.tensor([lx, ly], dtype=torch.float32),
        )


class TrackNetFocalWBCELoss(nn.Module):
    """
    Numerically stable Focal Weighted Binary Cross-Entropy on raw logits with
    CenterNet/TrackNet Gaussian soft-negative attenuation (1 - Y)^4.
    """

    def __init__(self, gamma=2.0, fp_weight=1.0):
        super().__init__()
        self.gamma = float(gamma)
        self.fp_weight = float(fp_weight)

    def forward(self, logits, targets, sample_weights=None):
        p = torch.sigmoid(logits)
        bce_pos = F.softplus(-logits)
        bce_neg = F.softplus(logits)

        pos_loss = ((1.0 - p) ** self.gamma) * targets * bce_pos
        neg_loss = self.fp_weight * (p ** self.gamma) * ((1.0 - targets) ** 4) * bce_neg
        per_sample = (pos_loss + neg_loss).mean(dim=(1, 2, 3))
        if sample_weights is not None:
            per_sample = per_sample * sample_weights
        return per_sample.mean()
