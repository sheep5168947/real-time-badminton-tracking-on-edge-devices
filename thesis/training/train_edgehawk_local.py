# -*- coding: utf-8 -*-
"""
Train Dedicated Native 128x128 Local ROI Tracker & Verifier (EdgeHawkUNet, 11-ch Motion-Aware)
strictly on train.txt. Validates strictly on val.txt (zero test-set leakage).
"""

import argparse
import copy
import math
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader

from thesis.models.edgehawk_net import EdgeHawkUNet, count_params, export_edgehawk_onnx
from thesis.training.edgehawk_dataset import (
    DEFAULT_CACHE_DIR,
    DEFAULT_PROCESSED_ROOT,
    EdgeHawkLocalDataset,
    TrackNetFocalWBCELoss,
    ensure_frame_cache,
)


class ModelEMA:
    def __init__(self, model, decay=0.998):
        self.ema = copy.deepcopy(model).eval()
        self.decay = float(decay)
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def evaluate_local(model, loader, device, tol_1280=15.0):
    """Evaluate 128x128 Local ROI P/R/F1 on val.txt at native 1280x720 delta <= 15 px (scale 2.5x)."""
    model.eval()
    sx = 1280.0 / 512.0  # 2.5
    sy = 720.0 / 288.0   # 2.5

    thresholds = [0.20, 0.30, 0.40, 0.50, 0.60]
    tp = {t: 0 for t in thresholds}
    fp = {t: 0 for t in thresholds}
    fn = {t: 0 for t in thresholds}
    tot_vis = 0
    neg_tot = 0
    neg_fp_04 = 0

    for inp, _, _, vis, gt_xy in loader:
        inp = inp.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            logits = model(inp)
            probs = torch.sigmoid(logits).squeeze(1)

        B, H, W = probs.shape
        flat = probs.view(B, -1)
        max_vals, max_idx = flat.max(dim=1)
        py = (max_idx // W).float().cpu().numpy()
        px = (max_idx % W).float().cpu().numpy()
        confs = max_vals.float().cpu().numpy()
        vis_np = vis.numpy()
        gt_np = gt_xy.numpy()

        for b in range(B):
            v = int(vis_np[b])
            if v == 1:
                tot_vis += 1
                dist_1280 = math.hypot((px[b] - gt_np[b, 0]) * sx, (py[b] - gt_np[b, 1]) * sy)
                for t in thresholds:
                    if confs[b] >= t:
                        if dist_1280 <= tol_1280:
                            tp[t] += 1
                        else:
                            fp[t] += 1
                            fn[t] += 1
                    else:
                        fn[t] += 1
            else:
                neg_tot += 1
                if confs[b] >= 0.40:
                    neg_fp_04 += 1
                for t in thresholds:
                    if confs[b] >= t:
                        fp[t] += 1

    results = {}
    for t in thresholds:
        p = (tp[t] / (tp[t] + fp[t]) * 100.0) if (tp[t] + fp[t]) > 0 else 0.0
        r = (tp[t] / tot_vis * 100.0) if tot_vis > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        results[t] = (p, r, f1, tp[t], fp[t], fn[t])
    neg_purity = ((neg_tot - neg_fp_04) / neg_tot * 100.0) if neg_tot > 0 else 100.0
    return results, neg_purity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", type=str, default="24,48,96,128")
    parser.add_argument("--double_deep", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--sigma", type=float, default=2.2)
    parser.add_argument("--fp_weight", type=float, default=1.2)
    parser.add_argument("--hard_neg_prob", type=float, default=0.15)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--onnx_out", type=str, default="")
    args = parser.parse_args()

    chs = tuple(int(x) for x in args.channels.split(","))
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    train_npy, train_meta = ensure_frame_cache(
        DEFAULT_PROCESSED_ROOT, "train", 512, 288, DEFAULT_CACHE_DIR
    )
    val_npy, val_meta = ensure_frame_cache(
        DEFAULT_PROCESSED_ROOT, "val", 512, 288, DEFAULT_CACHE_DIR
    )

    train_ds = EdgeHawkLocalDataset(
        train_npy, train_meta, is_train=True, sigma=args.sigma, hard_neg_prob=args.hard_neg_prob
    )
    val_ds = EdgeHawkLocalDataset(
        val_npy, val_meta, is_train=False, sigma=args.sigma, hard_neg_prob=0.0
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=6, pin_memory=True,
        persistent_workers=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=4, pin_memory=True,
        persistent_workers=True,
    )

    model = EdgeHawkUNet(
        in_channels=11, channels=chs, double_deep=bool(args.double_deep), return_logits=True
    ).to(device)
    ema = ModelEMA(model, decay=0.998)
    print(
        f"[LOCAL] EdgeHawkUNet ch={chs} double_deep={bool(args.double_deep)} "
        f"res=128x128 params={count_params(model)/1e3:.1f}K | "
        f"train={len(train_ds)} val={len(val_ds)}",
        flush=True,
    )

    criterion = TrackNetFocalWBCELoss(gamma=2.0, fp_weight=args.fp_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    best_f1 = -1.0
    best_ckpt_path = os.path.join(args.save_dir, "best_local.pth")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum = 0.0
        n_batches = 0

        for inp, hm, w, _, _ in train_loader:
            inp = inp.to(device, non_blocking=True)
            hm = hm.to(device, non_blocking=True)
            w = w.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(inp)
                loss = criterion(logits, hm, sample_weights=w)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            loss_sum += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = loss_sum / max(1, n_batches)

        eval_model = ema.ema if epoch >= 4 else model
        res, neg_pur = evaluate_local(eval_model, val_loader, device)
        best_t = max(res.keys(), key=lambda t: res[t][2])
        p_b, r_b, f1_b, _, _, _ = res[best_t]
        p_03, r_03, f1_03, _, _, _ = res[0.30]
        p_05, r_05, f1_05, _, _, _ = res[0.50]

        dt = time.time() - t0
        print(
            f"Ep {epoch:02d}/{args.epochs} ({dt:4.1f}s) | loss={train_loss:.5f} | "
            f"@0.30 P={p_03:5.2f} R={r_03:5.2f} F1={f1_03:5.2f} | "
            f"@0.50 P={p_05:5.2f} R={r_05:5.2f} F1={f1_05:5.2f} | "
            f"best@{best_t:.2f} F1={f1_b:5.2f} | neg_pur={neg_pur:5.2f}",
            flush=True,
        )

        if f1_b > best_f1:
            best_f1 = f1_b
            torch.save({
                "model_state_dict": eval_model.state_dict(),
                "channels": chs,
                "double_deep": bool(args.double_deep),
                "width": 128,
                "height": 128,
                "epoch": epoch,
                "val_f1": f1_b,
                "val_p": p_b,
                "val_r": r_b,
                "best_thresh": best_t,
            }, best_ckpt_path)

    print(f"[DONE] Best Local Val F1 = {best_f1:.2f}% -> {best_ckpt_path}", flush=True)
    if args.onnx_out:
        ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        exp_model = EdgeHawkUNet(
            in_channels=11, channels=chs, double_deep=bool(args.double_deep), return_logits=False
        )
        exp_model.load_state_dict(ckpt["model_state_dict"])
        os.makedirs(os.path.dirname(args.onnx_out), exist_ok=True)
        export_edgehawk_onnx(exp_model, args.onnx_out, height=128, width=128, in_channels=11)
        print(f"[EXPORT] Saved TRT-ready ONNX -> {args.onnx_out}", flush=True)


if __name__ == "__main__":
    main()
