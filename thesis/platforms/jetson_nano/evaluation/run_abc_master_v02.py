# -*- coding: utf-8 -*-
"""
Master Resumable Orchestrator for Experiments A + B + C on Physical NVIDIA Jetson Nano (v-02.00.01):
- Experiment A + B: 5 isolated subprocesses over Official Test Set (29 rallies, 12,658 frames)
- Experiment C: 2 isolated subprocesses for tegrastats 10W power/thermal profiling (TrackNetV4 vs Proposed v-02.00.01)

Zero emojis. Python 3.6+ compatible.
"""

import os
import sys
import json
import time
import argparse
import subprocess
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STAGE_WORKER = os.path.join(SCRIPT_DIR, "eval_testset_stage_v02.py")
POWER_WORKER = os.path.join(SCRIPT_DIR, "eval_power_tegrastats_v02.py")


def build_env():
    env = os.environ.copy()
    env["OPENBLAS_CORETYPE"] = "ARMV8"
    gomp = "/usr/lib/aarch64-linux-gnu/libgomp.so.1"
    cur = env.get("LD_PRELOAD", "").strip(":")
    if gomp not in cur:
        env["LD_PRELOAD"] = "{}:{}".format(gomp, cur) if cur else gomp
    return env


def run_cmd(cmd, env):
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            "Subprocess failed (rc={}):\nCMD: {}\nSTDOUT:\n{}\nSTDERR:\n{}".format(
                proc.returncode, " ".join(cmd), proc.stdout[-1000:], proc.stderr[-1000:]
            )
        )
    return proc.stdout, dt


def main():
    parser = argparse.ArgumentParser(description="Master A+B+C Official Test Set & Power Benchmark (v-02.00.01)")
    parser.add_argument("--test_root", default="/home/nano/Desktop/tracknet-series-pytorch/dataset/raw/TrackNetV2/Test")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_clips", type=int, default=0, help="0 = full 29 official test clips")
    parser.add_argument("--power_duration_s", type=float, default=120.0)
    parser.add_argument("--cooldown_s", type=float, default=25.0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    env = build_env()
    stages = ["stage0", "stage1", "stage2", "stage3", "stage4"]

    print("[{}] Starting v-02.00.01 Official Test Set A+B+C Suite -> {}".format(
        datetime.now().isoformat(timespec="seconds"), args.out_dir
    ), flush=True)

    stage_summaries = {}
    for idx, st in enumerate(stages, start=1):
        sum_path = os.path.join(args.out_dir, "{}_summary.json".format(st))
        if os.path.exists(sum_path):
            with open(sum_path, "r", encoding="utf-8") as f:
                stage_summaries[st] = json.load(f)
            m = stage_summaries[st]["primary_15px"]
            print("[{}/5 CACHED] {} -> P={:.2f}% R={:.2f}% F1={:.2f}% Drop={:.2f}%".format(
                idx, st, m["precision"], m["recall"], m["f1"], stage_summaries[st]["drop_rate_pct"]
            ), flush=True)
            continue

        print("[{}/5 RUN]    {} (isolated subprocess starting...)".format(idx, st), flush=True)
        cmd = [
            sys.executable, STAGE_WORKER,
            "--stage", st,
            "--test_root", args.test_root,
            "--out_dir", args.out_dir,
            "--max_clips", str(args.max_clips),
        ]
        out, dt = run_cmd(cmd, env)
        with open(sum_path, "r", encoding="utf-8") as f:
            stage_summaries[st] = json.load(f)
        m = stage_summaries[st]["primary_15px"]
        print("[{}/5 DONE]   {} -> P={:.2f}% R={:.2f}% F1={:.2f}% Drop={:.2f}% Avg={:.2f}ms P95={:.2f}ms ({:.1f}s)".format(
            idx, st, m["precision"], m["recall"], m["f1"],
            stage_summaries[st]["drop_rate_pct"], stage_summaries[st]["avg_latency_ms"],
            stage_summaries[st]["p95_latency_ms"], dt
        ), flush=True)

    # Experiment C: Physical Jetson Nano 10W Power & Thermal Profiling
    print("\n" + "=" * 72, flush=True)
    print("[EXP C] Physical Jetson Nano tegrastats 10W Power & Thermal Profiling", flush=True)
    print("=" * 72, flush=True)
    power_summaries = {}
    for m_idx, model_name in enumerate(["tracknet_v4", "proposed_v02"], start=1):
        p_path = os.path.join(args.out_dir, "power_{}_summary.json".format(model_name))
        if os.path.exists(p_path):
            with open(p_path, "r", encoding="utf-8") as f:
                power_summaries[model_name] = json.load(f)
            p = power_summaries[model_name]
            print("[C {}/2 CACHED] {} -> FPS={:.2f} Drop={:.2f}% Power={:.2f}W GPU={:.1f}% Temp={:.1f}C FPS/W={:.2f}".format(
                m_idx, model_name, p["effective_fps"], p["drop_rate_pct"],
                p["avg_total_power_w"], p["avg_gpu_util_pct"], p["peak_gpu_temp_c"], p["fps_per_watt"]
            ), flush=True)
            continue

        if m_idx == 2 and args.cooldown_s > 0:
            print("[EXP C] Thermal cooldown {:.0f}s before profiling {}...".format(args.cooldown_s, model_name), flush=True)
            time.sleep(args.cooldown_s)

        print("[C {}/2 RUN]    {} ({:.0f}s continuous 30 FPS streaming + tegrastats)...".format(
            m_idx, model_name, args.power_duration_s
        ), flush=True)
        cmd = [
            sys.executable, POWER_WORKER,
            "--model", model_name,
            "--test_root", args.test_root,
            "--duration_s", str(args.power_duration_s),
            "--out_dir", args.out_dir,
        ]
        out, dt = run_cmd(cmd, env)
        with open(p_path, "r", encoding="utf-8") as f:
            power_summaries[model_name] = json.load(f)
        p = power_summaries[model_name]
        print("[C {}/2 DONE]   {} -> FPS={:.2f} Drop={:.2f}% Power={:.2f}W (GPU={:.2f}W) Util={:.1f}% PeakTemp={:.1f}C FPS/W={:.2f} ({:.1f}s)".format(
            m_idx, model_name, p["effective_fps"], p["drop_rate_pct"],
            p["avg_total_power_w"], p["avg_gpu_power_w"], p["avg_gpu_util_pct"],
            p["peak_gpu_temp_c"], p["fps_per_watt"], dt
        ), flush=True)

    master = {
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "version": "v-02.00.01",
        "experiments_ab": stage_summaries,
        "experiment_c_power": power_summaries,
    }
    master_path = os.path.join(args.out_dir, "abc_master_summary.json")
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    print("\nALL EXPERIMENTS A + B + C COMPLETE! Saved: {}".format(master_path), flush=True)


if __name__ == "__main__":
    main()
