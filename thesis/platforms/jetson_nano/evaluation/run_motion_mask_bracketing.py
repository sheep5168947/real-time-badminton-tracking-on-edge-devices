# -*- coding: utf-8 -*-
"""
3-Round Coarse-to-Fine Bracketing for Spatiotemporal Masking Threshold (motion_mask_thresh tau)
on Physical NVIDIA Jetson Nano under strict 30.0 FPS streaming (Validation Set val_manifest.json).

Each candidate tau executes in an isolated OS subprocess to prevent PyCUDA fragmentation.
Append-only resumable ledger: motion_mask_ledger.jsonl.
Zero emojis. Python 3.6+ compatible.
"""

import os
import sys
import json
import time
import subprocess
import argparse
from datetime import datetime

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
EVAL_SCRIPT = os.path.join(os.path.dirname(__file__), "eval_threshold_point_nano.py")

# Locked optimal 5-parameter vector from completed Validation Set bracketing (v-02.00.01)
LOCKED_CFG = {
    "t_track": 0.20,
    "t_coarse": 0.02,
    "t_verify": 0.375,
    "vel_comp": 0.062,
    "stationary_frames": 9,
    "enable_pmr": 0,
    "enable_smash": 0,
    "enable_reversal": 1,
    "enable_static_fsm": 1,
}


def load_ledger(ledger_path):
    records = {}
    if not os.path.exists(ledger_path):
        return records
    with open(ledger_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records[int(rec["value"])] = rec
    return records


def run_single_tau(tau, rnd, manifest_path, ledger_path, max_clips=0):
    cmd = [
        sys.executable,
        EVAL_SCRIPT,
        "--manifest", manifest_path,
        "--t_track", str(LOCKED_CFG["t_track"]),
        "--t_coarse", str(LOCKED_CFG["t_coarse"]),
        "--t_verify", str(LOCKED_CFG["t_verify"]),
        "--vel_comp", str(LOCKED_CFG["vel_comp"]),
        "--stationary_frames", str(LOCKED_CFG["stationary_frames"]),
        "--enable_pmr", str(LOCKED_CFG["enable_pmr"]),
        "--enable_smash", str(LOCKED_CFG["enable_smash"]),
        "--enable_reversal", str(LOCKED_CFG["enable_reversal"]),
        "--enable_static_fsm", str(LOCKED_CFG["enable_static_fsm"]),
        "--motion_mask_thresh", str(int(tau)),
    ]
    if max_clips > 0:
        cmd.extend(["--max_clips", str(max_clips)])

    env = os.environ.copy()
    env["OPENBLAS_CORETYPE"] = "ARMV8"
    gomp = "/usr/lib/aarch64-linux-gnu/libgomp.so.1"
    cur_ld = env.get("LD_PRELOAD", "").strip(":")
    if gomp not in cur_ld:
        env["LD_PRELOAD"] = "{}:{}".format(gomp, cur_ld) if cur_ld else gomp

    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    wall_s = round(time.time() - t0, 1)
    if proc.returncode != 0:
        print("[ERROR] tau={} failed (rc={})".format(tau, proc.returncode), flush=True)
        print(proc.stderr[-1000:], flush=True)
        raise RuntimeError("Subprocess failed for tau={}".format(tau))

    summary = None
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            summary = json.loads(line[len("RESULT_JSON:"):])
            break
    if summary is None:
        raise RuntimeError("No RESULT_JSON found for tau={}".format(tau))

    rec = {
        "timestamp": datetime.now().isoformat(),
        "param": "motion_mask_thresh",
        "value": int(tau),
        "round": int(rnd),
        "wall_s": wall_s,
        "config_snapshot": LOCKED_CFG,
    }
    rec.update(summary)

    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")

    print(
        "[R{}] tau={:2d} | F1={:.2f}% P={:.2f}% R={:.2f}% | BgPurity={:.2f}% (absFP={}) | Lat={:.2f}ms Drops={:.2f}% | {:.1f}s".format(
            rnd,
            tau,
            rec["f1"],
            rec["precision"],
            rec["recall"],
            rec["background_purity_pct"],
            rec["absent_fp"],
            rec["avg_latency_ms"],
            rec["drop_rate_pct"],
            wall_s,
        ),
        flush=True,
    )
    return rec


def select_best(records):
    feasible = [
        r for r in records.values()
        if r["drop_rate_pct"] <= 0.5 and r["avg_latency_ms"] < 33.3
    ]
    pool = feasible if feasible else list(records.values())
    # Primary: max F1; tie-breaker: higher precision, lower drop rate
    pool.sort(key=lambda r: (round(r["f1"], 4), round(r["precision"], 4), -r["drop_rate_pct"]), reverse=True)
    return pool[0]


def next_pinch_candidates(records, d_min=0, d_max=35):
    best = select_best(records)
    bx = int(best["value"])
    xs = sorted(records.keys())
    idx = xs.index(bx)
    cands = []
    if idx > 0:
        xl = xs[idx - 1]
        if bx - xl > 1:
            ml = int(round((xl + bx) / 2.0))
            if ml not in records and d_min <= ml <= d_max:
                cands.append(ml)
    if idx < len(xs) - 1:
        xr = xs[idx + 1]
        if xr - bx > 1:
            mr = int(round((bx + xr) / 2.0))
            if mr not in records and d_min <= mr <= d_max:
                cands.append(mr)
    return sorted(set(cands))


def main():
    parser = argparse.ArgumentParser(description="3-Round Bracketing for Spatiotemporal Masking tau")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_clips", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ledger_path = os.path.join(args.out_dir, "motion_mask_ledger.jsonl")
    records = load_ledger(ledger_path)

    print("=== Round 1: Full-Domain Coarse Probe tau in {0, 5, 10, 20, 35, 50, 75, 110, 160} ===", flush=True)
    for tau in [0, 5, 10, 20, 35, 50, 75, 110, 160]:
        if tau in records:
            r = records[tau]
            print("[SKIP-CACHED] tau={:3d} F1={:.2f}% P={:.2f}% R={:.2f}% BgPurity={:.2f}%".format(
                tau, r["f1"], r["precision"], r["recall"], r["background_purity_pct"]), flush=True)
            continue
        records[tau] = run_single_tau(tau, 1, args.manifest, ledger_path, max_clips=args.max_clips)

    for rnd in (2, 3):
        cands = next_pinch_candidates(records, 0, 160)
        if not cands:
            print("=== Round {}: Bracket converged ===".format(rnd), flush=True)
            break
        print("=== Round {}: Pinching around best tau={} -> probes {} ===".format(
            rnd, select_best(records)["value"], cands), flush=True)
        for tau in cands:
            records[tau] = run_single_tau(tau, rnd, args.manifest, ledger_path, max_clips=args.max_clips)

    best = select_best(records)
    summary_path = os.path.join(args.out_dir, "motion_mask_optimal.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best": best,
                "baseline_tau0": records.get(0),
                "all_points": [records[k] for k in sorted(records.keys())],
            },
            f,
            indent=2,
        )
    print("=== COMPLETE ===", flush=True)
    print("Best tau={} | F1={:.2f}% P={:.2f}% R={:.2f}% BgPurity={:.2f}% | vs tau=0 F1={:.2f}%".format(
        best["value"], best["f1"], best["precision"], best["recall"], best["background_purity_pct"],
        records[0]["f1"]), flush=True)


if __name__ == "__main__":
    main()
