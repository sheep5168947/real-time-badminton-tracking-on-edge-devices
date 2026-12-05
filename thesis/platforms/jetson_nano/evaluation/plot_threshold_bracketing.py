# -*- coding: utf-8 -*-
"""
Generate publication-grade 300 DPI Coarse-to-Fine Bracketing convergence line charts
from verbatim physical Jetson Nano ledger.jsonl.

Strict compliance with:
- threshold-bracketing-protocol/SKILL.md Section 5 (plot every single evaluated point honestly)
- academic-slide-discipline/SKILL.md (white/black/gray + Crimson #C53030 accent, 100% English, zero emojis)
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PARAM_META = {
    "t_track": ("Local Tracking Confidence Threshold", "t_track", ""),
    "t_coarse": ("Global Radar Coarse Confidence Threshold", "t_coarse", ""),
    "pmr_thresh": ("Global Radar PMR Fallback Threshold", "pmr_thresh", ""),
    "t_verify": ("Secondary Verification Fine Confidence Threshold", "t_verify", ""),
    "smash_speed_thresh": ("Dynamic Smash Expansion Speed Threshold", "smash_speed_thresh (px/frame @ 512p)", " px/f"),
    "vel_comp": ("Velocity Lag Compensation Coefficient", "vel_comp", ""),
    "stationary_frames": ("Static State Machine Sleep Patience", "stationary_frames (frames)", " f"),
}

BLACK = "#111111"
CHARCOAL = "#2D3748"
DARK_GRAY = "#4A5568"
MED_GRAY = "#718096"
GRID_GRAY = "#CBD5E0"
CRIMSON = "#C53030"
CRIMSON_TINT = "#FED7D7"


def plot_single_param(param, recs, opt_val, out_path):
    title_str, xlabel, unit = PARAM_META.get(param, (param, param, ""))
    # Deduplicate by value (keeping latest record for exact value), sort ascending
    by_val = {}
    for r in recs:
        by_val[r["value"]] = r
    vals = sorted(by_val.keys())
    rows = [by_val[v] for v in vals]

    xs = np.array(vals, dtype=float)
    f1s = np.array([r["f1"] for r in rows], dtype=float)
    precs = np.array([r["precision"] for r in rows], dtype=float)
    recs_arr = np.array([r["recall"] for r in rows], dtype=float)
    rounds = np.array([int(r.get("round", 1)) for r in rows], dtype=int)

    fig, ax = plt.subplots(figsize=(6.6, 4.35), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # Shade final pinched bracket around opt_val
    if opt_val in by_val and len(vals) >= 3:
        oi = vals.index(opt_val)
        xl = vals[oi - 1] if oi > 0 else vals[oi]
        xr = vals[oi + 1] if oi < len(vals) - 1 else vals[oi]
        ax.axvspan(xl, xr, color=CRIMSON_TINT, alpha=0.35, zorder=0, label="Pinched Bracket")

    # Main lines
    ax.plot(xs, precs, linestyle="--", linewidth=1.8, color=DARK_GRAY, label="Precision (%)", zorder=2)
    ax.plot(xs, recs_arr, linestyle=":", linewidth=2.0, color=MED_GRAY, label="Recall (%)", zorder=2)
    ax.plot(xs, f1s, linestyle="-", linewidth=2.6, color=BLACK, label="F1-Score (%)", zorder=3)

    # Round 1 coarse probes (open white markers) vs Round 2/3 pinched probes (solid dark markers)
    r1_mask = (rounds == 1)
    r2_mask = (rounds > 1)
    if np.any(r1_mask):
        ax.scatter(xs[r1_mask], f1s[r1_mask], s=58, facecolors="#FFFFFF", edgecolors=BLACK, linewidths=1.8, zorder=4, label="R1 Coarse")
    if np.any(r2_mask):
        ax.scatter(xs[r2_mask], f1s[r2_mask], s=62, facecolors=BLACK, edgecolors=BLACK, linewidths=1.2, zorder=5, label="R2-R3 Pinched")

    # Smart y-limits first so annotation placement uses exact final axis bounds
    all_y = np.concatenate([f1s, precs, recs_arr])
    ymin_data = max(0.0, float(np.min(all_y)) - 6.0)
    ymax_data = min(104.0, float(np.max(all_y)) + 8.0)
    ax.set_ylim(ymin_data, ymax_data)

    # Highlight locked empirical optimum with Crimson vertical dashed line + star
    if opt_val in by_val:
        opt_r = by_val[opt_val]
        ax.axvline(opt_val, color=CRIMSON, linestyle="--", linewidth=1.8, zorder=4)
        ax.scatter([opt_val], [opt_r["f1"]], marker="*", s=220, color=CRIMSON, edgecolors="#FFFFFF", linewidths=0.8, zorder=6, label=f"Optimal ({opt_val}{unit})")

        y_span = max(5.0, ymax_data - ymin_data)
        # Place callout cleanly between F1 and Precision (or slightly below F1 if Precision is very close)
        prec_at_opt = opt_r["precision"]
        if (prec_at_opt - opt_r["f1"]) >= 0.22 * y_span:
            y_text = opt_r["f1"] + 0.50 * (prec_at_opt - opt_r["f1"])
        else:
            y_text = max(ymin_data + 0.14 * y_span, opt_r["f1"] - 0.18 * y_span)
        x_mid = 0.5 * (xs.min() + xs.max())
        x_offset = -0.06 * (xs.max() - xs.min()) if opt_val > x_mid else 0.06 * (xs.max() - xs.min())
        ha = "right" if opt_val > x_mid else "left"
        ax.annotate(
            f"Optimal = {opt_val}{unit}\nF1 = {opt_r['f1']:.2f}% (Drop {opt_r['drop_rate_pct']:.2f}%)",
            xy=(opt_val, opt_r["f1"]),
            xytext=(opt_val + x_offset, y_text),
            ha=ha,
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color=CRIMSON,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor=CRIMSON, linewidth=1.2, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.3),
            zorder=7,
        )

    ax.set_title(title_str, fontsize=12.5, fontweight="bold", color=BLACK, pad=10)
    ax.set_xlabel(xlabel, fontsize=10.5, fontweight="bold", color=CHARCOAL)
    ax.set_ylabel("Validation Metric (%)", fontsize=10.5, fontweight="bold", color=CHARCOAL)
    ax.grid(axis="y", linestyle="-", linewidth=0.7, color=GRID_GRAY, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(CHARCOAL)
    ax.spines["bottom"].set_color(CHARCOAL)
    ax.tick_params(colors=CHARCOAL, labelsize=9.5)

    # Clean horizontal legend outside below x-axis so it NEVER overlaps any curve!
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        fontsize=8.2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=GRID_GRAY,
        ncol=3,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, facecolor="#FFFFFF", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot all 7 threshold bracketing convergence charts")
    parser.add_argument("--ledger", required=True, help="Path to ledger.jsonl")
    parser.add_argument("--optimal", required=True, help="Path to optimal_thresholds.json")
    parser.add_argument("--out_dir", required=True, help="Directory for output 300 DPI PNG charts")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    by_param = {}
    with open(args.ledger, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            by_param.setdefault(r["param"], []).append(r)

    opt_data = {}
    if os.path.exists(args.optimal):
        with open(args.optimal, "r", encoding="utf-8") as f:
            opt_data = json.load(f).get("locked_thresholds", {})

    for param, recs in by_param.items():
        opt_val = opt_data.get(param)
        if opt_val is None:
            best_r = max(recs, key=lambda x: x["f1"])
            opt_val = best_r["value"]
        out_png = os.path.join(args.out_dir, f"bracket_{param}.png")
        plot_single_param(param, recs, opt_val, out_png)
        print("Saved chart:", out_png)


if __name__ == "__main__":
    main()
