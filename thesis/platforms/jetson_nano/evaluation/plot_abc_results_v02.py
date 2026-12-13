# -*- coding: utf-8 -*-
"""
Generate 300 DPI publication-grade UpPipe-style figures for Experiments A + B + C (v-02.00.01)
from verbatim physical Jetson Nano telemetry JSON/logs.

Strict compliance with academic-slide-discipline/SKILL.md:
- Pure white background, trinary black/gray + Crimson (#C53030) accent, 100% English, zero emojis.
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLACK = "#111111"
CHARCOAL = "#2D3748"
DARK_GRAY = "#4A5568"
MED_GRAY = "#718096"
LIGHT_GRAY = "#E2E8F0"
GRID_GRAY = "#CBD5E0"
CRIMSON = "#C53030"


def style_axes(ax):
    ax.set_facecolor("#FFFFFF")
    ax.grid(axis="y", linestyle="-", linewidth=0.7, color=GRID_GRAY, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(CHARCOAL)
    ax.spines["bottom"].set_color(CHARCOAL)
    ax.tick_params(colors=CHARCOAL, labelsize=9.5)


def plot_b1_latency(master, out_path):
    s4 = master["experiments_ab"]["stage4"]
    brk = s4["engine_latency_breakdown"]
    order = [
        ("128x128", "Local Cruise\n(128x128)"),
        ("256x144", "Global Standby\n(256x144)"),
        ("256x144+128_ver", "Re-Acquisition\n(256+128 ver)"),
        ("128+256+128_ver", "Same-Frame Rescue\n(128+256+128)"),
    ]
    labels, means, p95s, p99s, shares = [], [], [], [], []
    for k, lbl in order:
        if k in brk and brk[k]["count"] > 0:
            labels.append("{}\n({:.1f}%)".format(lbl, brk[k]["share_pct"]))
            means.append(brk[k]["mean_ms"])
            p95s.append(brk[k]["p95_ms"])
            p99s.append(brk[k]["p99_ms"])
            shares.append(brk[k]["share_pct"])

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    style_axes(ax)

    b1 = ax.bar(x - w, means, w, color=BLACK, label="Mean Latency (ms)", zorder=3)
    b2 = ax.bar(x, p95s, w, color=DARK_GRAY, label="P95 Latency (ms)", zorder=3)
    b3 = ax.bar(x + w, p99s, w, color=MED_GRAY, label="P99 Latency (ms)", zorder=3)

    ax.axhline(33.33, color=CRIMSON, linestyle="--", linewidth=2.0, zorder=4, label="30 FPS Deadline (33.3 ms)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.6, "{:.1f}".format(h),
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=CHARCOAL)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Per-Frame Processing Latency (ms)", fontsize=10.5, fontweight="bold", color=CHARCOAL)
    ax.set_title("Per-Mode Latency Breakdown on Physical Jetson Nano (v-02.00.01)", fontsize=12.0, fontweight="bold", color=BLACK, pad=10)
    ymax = max(40.0, max(p99s) + 6.0) if p99s else 40.0
    ax.set_ylim(0, ymax)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="#FFFFFF", edgecolor=GRID_GRAY)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, facecolor="#FFFFFF", bbox_inches="tight")
    plt.close(fig)


def plot_b2_tolerance(master, out_path):
    curve = master["experiments_ab"]["stage4"]["tolerance_curve"]
    xs = [c["tol_px"] for c in curve]
    precs = [c["precision"] for c in curve]
    recs = [c["recall"] for c in curve]
    f1s = [c["f1"] for c in curve]

    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    style_axes(ax)

    ax.plot(xs, precs, linestyle="--", marker="s", markersize=6, linewidth=2.0, color=DARK_GRAY, label="Precision (%)")
    ax.plot(xs, recs, linestyle=":", marker="^", markersize=6, linewidth=2.0, color=MED_GRAY, label="Recall (%)")
    ax.plot(xs, f1s, linestyle="-", marker="o", markersize=7, linewidth=2.6, color=BLACK, label="F1-Score (%)")

    # Mark strict 10 px (TrackNet 4px @512p) and standard 15 px
    ax.axvline(10.0, color=MED_GRAY, linestyle="-.", linewidth=1.4, label="Strict 10 px (4 px @ 512p)")
    ax.axvline(15.0, color=CRIMSON, linestyle="--", linewidth=1.8, label="Protocol 15 px Threshold")

    for x_v, f1_v in zip(xs, f1s):
        ax.text(x_v, f1_v + 1.4, "{:.1f}%".format(f1_v), ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color=CRIMSON if x_v == 15.0 else BLACK)

    ax.set_xticks(xs)
    ax.set_xlabel("Hit Distance Tolerance Threshold delta (px @ 1280x720)", fontsize=10.5, fontweight="bold", color=CHARCOAL)
    ax.set_ylabel("Official Test Set Metric (%)", fontsize=10.5, fontweight="bold", color=CHARCOAL)
    ax.set_title("Localization Tolerance Sensitivity (12,658 Official Test Frames)", fontsize=12.0, fontweight="bold", color=BLACK, pad=10)
    ymin = max(0.0, min(recs) - 8.0)
    ax.set_ylim(ymin, 104.0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8.2, frameon=True, facecolor="#FFFFFF", edgecolor=GRID_GRAY)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, facecolor="#FFFFFF", bbox_inches="tight")
    plt.close(fig)


def plot_c_power(master, out_path):
    p_v4 = master["experiment_c_power"]["tracknet_v4"]
    p_v2 = master["experiment_c_power"]["proposed_v02"]

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    models = ["TrackNetV4\n(Native TRT)", "Proposed\n(v-02.00.01)"]
    colors = [MED_GRAY, CRIMSON]

    # Panel 1: Effective FPS
    ax = axes[0]
    style_axes(ax)
    vals = [p_v4["effective_fps"], p_v2["effective_fps"]]
    bars = ax.bar(models, vals, width=0.52, color=colors, zorder=3)
    ax.axhline(30.0, color=BLACK, linestyle="--", linewidth=1.4, label="30 FPS Target")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.8, "{:.1f} FPS".format(v), ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=BLACK)
    ax.set_ylim(0, 36.0)
    ax.set_title("Real-Time Throughput", fontsize=11.0, fontweight="bold", color=BLACK)
    ax.set_ylabel("Effective FPS", fontsize=9.5, fontweight="bold", color=CHARCOAL)

    # Panel 2: Board Power (W) & Peak GPU Temp
    ax = axes[1]
    style_axes(ax)
    vals = [p_v4["avg_total_power_w"], p_v2["avg_total_power_w"]]
    temps = [p_v4["peak_gpu_temp_c"], p_v2["peak_gpu_temp_c"]]
    bars = ax.bar(models, vals, width=0.52, color=colors, zorder=3)
    ax.axhline(10.0, color=BLACK, linestyle="--", linewidth=1.4, label="10W MAXN Budget")
    for b, v, t in zip(bars, vals, temps):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.25, "{:.2f} W\n({:.1f} C)".format(v, t), ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=BLACK)
    ax.set_ylim(0, max(11.5, max(vals) + 2.2))
    ax.set_title("Total Board Power & Peak Temp", fontsize=11.0, fontweight="bold", color=BLACK)
    ax.set_ylabel("Avg Power POM_5V_IN (W)", fontsize=9.5, fontweight="bold", color=CHARCOAL)

    # Panel 3: Energy Efficiency (FPS / Watt)
    ax = axes[2]
    style_axes(ax)
    vals = [p_v4["fps_per_watt"], p_v2["fps_per_watt"]]
    bars = ax.bar(models, vals, width=0.52, color=colors, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.18, "{:.2f}".format(v), ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=BLACK)
    ax.set_ylim(0, max(vals) * 1.25 + 0.5)
    ax.set_title("Energy Efficiency (FPS / W)", fontsize=11.0, fontweight="bold", color=BLACK)
    ax.set_ylabel("Frames per Second per Watt", fontsize=9.5, fontweight="bold", color=CHARCOAL)

    fig.suptitle("Physical Jetson Nano 10W Power & Efficiency Profiling (tegrastats)", fontsize=12.5, fontweight="bold", color=BLACK, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, facecolor="#FFFFFF", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--master_json", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.master_json, "r", encoding="utf-8") as f:
        master = json.load(f)

    p1 = os.path.join(args.out_dir, "exp_b1_latency_breakdown.png")
    p2 = os.path.join(args.out_dir, "exp_b2_tolerance_curve.png")
    p3 = os.path.join(args.out_dir, "exp_c_power_efficiency.png")

    plot_b1_latency(master, p1)
    plot_b2_tolerance(master, p2)
    plot_c_power(master, p3)
    print("Generated charts:", p1, p2, p3)


if __name__ == "__main__":
    main()
