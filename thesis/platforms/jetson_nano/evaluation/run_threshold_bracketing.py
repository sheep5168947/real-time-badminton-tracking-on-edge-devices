# -*- coding: utf-8 -*-
"""
Master 7-Module Coarse-to-Fine Bracketing (Pinching) Orchestrator on Physical Jetson Nano.
Strictly implements threshold-bracketing-protocol/SKILL.md:
- Isolated OS subprocess per evaluated candidate value (zero PyCUDA fragmentation)
- Strict 30.0 FPS real-time streaming on locked Validation Manifest (val_manifest.json)
- Append-only resumable ledger.jsonl + auto-exported ledger.csv
- Sequential coordinate-wise locking across all 7 tracker modules
- Zero emojis, verbatim empirical hardware metrics
"""

import os
import sys
import json
import csv
import time
import argparse
import subprocess
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKER_SCRIPT = os.path.join(SCRIPT_DIR, "eval_threshold_point_nano.py")

CSV_COLUMNS = [
    "timestamp", "param", "value", "round", "val_clips", "total_frames",
    "dropped_frames", "drop_rate_pct", "fps", "avg_latency_ms", "p95_latency_ms",
    "tp", "fp", "fn", "total_visible", "precision", "recall", "f1",
    "mean_err_px", "median_err_px", "tp_mean_err_px", "local_ratio_pct", "rescue_calls",
    "config_snapshot"
]

PARAM_SPECS = [
    {
        "param": "t_track",
        "module": "Local Tracking",
        "domain": (0.05, 0.95),
        "coarse": [0.05, 0.25, 0.50, 0.75, 0.95],
        "stop_tol": 0.03,
        "decimals": 3,
        "is_int": False,
        "flags": {"enable_pmr": 1, "enable_smash": 0, "enable_reversal": 0, "enable_static_fsm": 0},
        "tie_break": "rescue_calls",
    },
    {
        "param": "t_coarse",
        "module": "Global Radar (Coarse Gate)",
        "domain": (0.02, 0.90),
        "coarse": [0.02, 0.20, 0.45, 0.70, 0.90],
        "stop_tol": 0.02,
        "decimals": 3,
        "is_int": False,
        "flags": {"enable_pmr": 0, "enable_smash": 0, "enable_reversal": 0, "enable_static_fsm": 0},
        "tie_break": "avg_latency_ms",
    },
    {
        "param": "pmr_thresh",
        "module": "Global Radar (PMR Fallback)",
        "domain": (1.0, 10.0),
        "coarse": [1.0, 3.0, 5.0, 7.5, 10.0],
        "stop_tol": 0.25,
        "decimals": 2,
        "is_int": False,
        "flags": {"enable_pmr": 1, "enable_smash": 0, "enable_reversal": 0, "enable_static_fsm": 0},
        "tie_break": "precision",
    },
    {
        "param": "t_verify",
        "module": "Secondary Verification",
        "domain": (0.05, 0.95),
        "coarse": [0.05, 0.25, 0.50, 0.75, 0.95],
        "stop_tol": 0.03,
        "decimals": 3,
        "is_int": False,
        "flags": {"enable_pmr": 1, "enable_smash": 0, "enable_reversal": 0, "enable_static_fsm": 0},
        "tie_break": "precision",
    },
    {
        "param": "smash_speed_thresh",
        "module": "Dynamic Smash Expansion",
        "domain": (5.0, 60.0),
        "coarse": [5.0, 15.0, 25.0, 40.0, 60.0],
        "stop_tol": 2.5,
        "decimals": 1,
        "is_int": False,
        "flags": {"enable_pmr": 1, "enable_smash": 1, "enable_reversal": 0, "enable_static_fsm": 0},
        "tie_break": "rescue_calls",
    },
    {
        "param": "vel_comp",
        "module": "Kinematic Reversal Damping",
        "domain": (0.00, 1.00),
        "coarse": [0.00, 0.25, 0.50, 0.75, 1.00],
        "stop_tol": 0.03,
        "decimals": 3,
        "is_int": False,
        "flags": {"enable_pmr": 1, "enable_smash": 1, "enable_reversal": 1, "enable_static_fsm": 0},
        "tie_break": "mean_err_px",
    },
    {
        "param": "stationary_frames",
        "module": "Static State Machine",
        "domain": (1, 12),
        "coarse": [1, 3, 6, 9, 12],
        "stop_tol": 1,
        "decimals": 0,
        "is_int": True,
        "flags": {"enable_pmr": 1, "enable_smash": 1, "enable_reversal": 1, "enable_static_fsm": 1},
        "tie_break": "precision",
    },
]


def fmt_val(val, spec):
    if spec["is_int"]:
        return int(round(val))
    return round(float(val), spec["decimals"])


def make_cache_key(param, val, cfg):
    snap = {k: cfg[k] for k in sorted(cfg.keys())}
    return f"{param}|{val}|{json.dumps(snap, sort_keys=True)}"


def load_ledger(jsonl_path):
    records = []
    cache = {}
    if not os.path.exists(jsonl_path):
        return records, cache
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records.append(rec)
            key = make_cache_key(rec["param"], rec["value"], rec["config_snapshot"])
            cache[key] = rec
    return records, cache


def export_csv(records, csv_path):
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in records:
            row = {c: r.get(c, "") for c in CSV_COLUMNS}
            row["config_snapshot"] = json.dumps(r.get("config_snapshot", {}), sort_keys=True)
            writer.writerow(row)


def select_best(evals_by_val, tie_break):
    """
    Choose optimal evaluated threshold value:
    1. Prefer real-time feasible candidates (drop_rate_pct <= 0.5 and avg_latency_ms < 33.3).
    2. Maximize F1-Score; if within 0.05% F1 of peak, apply module-specific tie-breaker.
    """
    items = list(evals_by_val.items())
    feasible = [it for it in items if it[1]["drop_rate_pct"] <= 0.5 and it[1]["avg_latency_ms"] < 33.3]
    pool = feasible if feasible else items

    max_f1 = max(r["f1"] for _, r in pool)
    near_peak = [it for it in pool if (max_f1 - it[1]["f1"]) <= 0.05]

    def sort_key(it):
        _, r = it
        drop_pen = r["drop_rate_pct"]
        if tie_break == "rescue_calls":
            sec = r["rescue_calls"]
        elif tie_break == "avg_latency_ms":
            sec = r["avg_latency_ms"]
        elif tie_break == "mean_err_px":
            sec = r["mean_err_px"]
        elif tie_break == "precision":
            sec = -r["precision"]
        else:
            sec = r["avg_latency_ms"]
        # Prioritize zero drops, then secondary objective, then highest F1
        return (drop_pen > 0.0, drop_pen, sec, -r["f1"])

    best_val, best_rec = min(near_peak, key=sort_key)
    return best_val, best_rec


def propose_pinch_points(evals_by_val, best_val, spec):
    """Propose interior midpoint probes bracketing best_val against its immediate neighbors."""
    vals = sorted(evals_by_val.keys())
    idx = vals.index(best_val)
    x_left = vals[idx - 1] if idx > 0 else best_val
    x_right = vals[idx + 1] if idx < len(vals) - 1 else best_val
    tol = spec["stop_tol"]

    candidates = []
    if spec["is_int"]:
        if (best_val - x_left) > tol:
            mid_l = int(round((x_left + best_val) / 2.0))
            if mid_l not in evals_by_val and mid_l >= spec["domain"][0]:
                candidates.append(mid_l)
        if (x_right - best_val) > tol:
            mid_r = int(round((best_val + x_right) / 2.0))
            if mid_r not in evals_by_val and mid_r <= spec["domain"][1]:
                candidates.append(mid_r)
    else:
        if (best_val - x_left) > tol:
            mid_l = fmt_val((x_left + best_val) / 2.0, spec)
            if mid_l not in evals_by_val and mid_l >= spec["domain"][0]:
                candidates.append(mid_l)
        if (x_right - best_val) > tol:
            mid_r = fmt_val((best_val + x_right) / 2.0, spec)
            if mid_r not in evals_by_val and mid_r <= spec["domain"][1]:
                candidates.append(mid_r)

    return candidates, (x_left, x_right)


def evaluate_point_subprocess(manifest_path, param, val, cfg, max_clips=0, engine_128=None, engine_256=None):
    cmd = [
        sys.executable,
        WORKER_SCRIPT,
        "--manifest", manifest_path,
        "--max_clips", str(max_clips),
        "--t_track", str(cfg["t_track"]),
        "--t_coarse", str(cfg["t_coarse"]),
        "--pmr_thresh", str(cfg["pmr_thresh"]),
        "--pmr_floor", str(cfg["pmr_floor"]),
        "--t_verify", str(cfg["t_verify"]),
        "--smash_speed_thresh", str(cfg["smash_speed_thresh"]),
        "--vel_comp", str(cfg["vel_comp"]),
        "--stationary_frames", str(cfg["stationary_frames"]),
        "--enable_pmr", str(cfg["enable_pmr"]),
        "--enable_smash", str(cfg["enable_smash"]),
        "--enable_reversal", str(cfg["enable_reversal"]),
        "--enable_static_fsm", str(cfg["enable_static_fsm"]),
    ]
    if engine_128:
        cmd.extend(["--engine_128", engine_128])
    if engine_256:
        cmd.extend(["--engine_256", engine_256])

    env = os.environ.copy()
    env["OPENBLAS_CORETYPE"] = "ARMV8"
    gomp = "/usr/lib/aarch64-linux-gnu/libgomp.so.1"
    cur_ld = env.get("LD_PRELOAD", "").strip(":")
    if gomp not in cur_ld:
        env["LD_PRELOAD"] = f"{gomp}:{cur_ld}" if cur_ld else gomp

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker failed for {param}={val} (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-800:]}\nSTDERR:\n{proc.stderr[-800:]}"
        )

    result_json = None
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            result_json = json.loads(line[len("RESULT_JSON:"):])
            break
    if result_json is None:
        raise RuntimeError(f"Missing RESULT_JSON in worker output for {param}={val}:\n{proc.stdout[-800:]}")
    result_json["wall_time_s"] = round(wall_s, 2)
    return result_json


def main():
    parser = argparse.ArgumentParser(description="7-Module Coarse-to-Fine Threshold Bracketing on Physical Jetson Nano")
    parser.add_argument("--manifest", required=True, help="Path to immutable val_manifest.json")
    parser.add_argument("--out_dir", required=True, help="Directory for ledger.jsonl, ledger.csv, optimal_thresholds.json")
    parser.add_argument("--max_clips", type=int, default=0, help="0 = full manifest; >0 for dry-run")
    parser.add_argument("--max_rounds", type=int, default=3, help="Max bracketing rounds per parameter (default 3)")
    parser.add_argument("--engine_128", default="/home/nano/Desktop/tracknet-series-pytorch/weights/miniroi_128x128_augmented.engine")
    parser.add_argument("--engine_256", default="/home/nano/Desktop/tracknet-series-pytorch/weights/miniroi_256x144_augmented.engine")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    jsonl_path = os.path.join(args.out_dir, "ledger.jsonl")
    csv_path = os.path.join(args.out_dir, "ledger.csv")
    opt_path = os.path.join(args.out_dir, "optimal_thresholds.json")

    records, cache = load_ledger(jsonl_path)
    print(f"[{datetime.now().isoformat(timespec='seconds')}] Loaded {len(records)} existing ledger entries from {jsonl_path}", flush=True)

    # Initial baseline state (legacy defaults before sequential locking)
    locked = {
        "t_track": 0.20,
        "t_coarse": 0.14,
        "pmr_thresh": 3.2,
        "pmr_floor": 0.08,
        "t_verify": 0.35,
        "smash_speed_thresh": 20.0,
        "vel_comp": 0.28,
        "stationary_frames": 4,
    }
    optimal_summary = {}

    for p_idx, spec in enumerate(PARAM_SPECS, start=1):
        param = spec["param"]
        print("\n" + "=" * 78, flush=True)
        print(f"[{p_idx}/7] MODULE: {spec['module']} | PARAMETER: {param} | DOMAIN: {spec['domain']}", flush=True)
        print("=" * 78, flush=True)

        evals_by_val = {}

        def run_candidate(val_raw, round_id):
            val = fmt_val(val_raw, spec)
            cfg = dict(locked)
            cfg.update(spec["flags"])
            cfg[param] = val
            # Ensure pmr_floor always lies below locked t_coarse during PMR optimization
            if param == "pmr_thresh" or p_idx >= 3:
                cfg["pmr_floor"] = round(min(0.08, cfg["t_coarse"] * 0.5), 4)

            key = make_cache_key(param, val, cfg)
            if key in cache:
                rec = cache[key]
                print(
                    f"  [R{round_id} CACHED] {param}={val} -> F1={rec['f1']:.2f}% P={rec['precision']:.2f}% "
                    f"R={rec['recall']:.2f}% Drop={rec['drop_rate_pct']:.2f}% Lat={rec['avg_latency_ms']:.2f}ms",
                    flush=True,
                )
                evals_by_val[val] = rec
                return rec

            print(f"  [R{round_id} RUN]    {param}={val} (isolated subprocess starting...)", flush=True)
            res = evaluate_point_subprocess(
                manifest_path=args.manifest,
                param=param,
                val=val,
                cfg=cfg,
                max_clips=args.max_clips,
                engine_128=args.engine_128,
                engine_256=args.engine_256,
            )
            rec = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "param": param,
                "value": val,
                "round": round_id,
                "config_snapshot": cfg,
            }
            rec.update(res)
            with open(jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            records.append(rec)
            cache[key] = rec
            export_csv(records, csv_path)
            evals_by_val[val] = rec
            print(
                f"  [R{round_id} DONE]   {param}={val} -> F1={rec['f1']:.2f}% P={rec['precision']:.2f}% "
                f"R={rec['recall']:.2f}% Drop={rec['drop_rate_pct']:.2f}% Lat={rec['avg_latency_ms']:.2f}ms "
                f"Err={rec['mean_err_px']:.2f}px Rescue={rec['rescue_calls']} ({rec['wall_time_s']}s)",
                flush=True,
            )
            return rec

        # Round 1: Full-domain coarse probes
        for v in spec["coarse"]:
            run_candidate(v, round_id=1)

        # Rounds 2..max_rounds: Iterative pinching inside optimal bracket
        for r_id in range(2, args.max_rounds + 1):
            best_val, best_rec = select_best(evals_by_val, spec["tie_break"])
            next_pts, (xl, xr) = propose_pinch_points(evals_by_val, best_val, spec)
            print(
                f"  --> End of R{r_id - 1}: Best {param}={best_val} (F1={best_rec['f1']:.2f}%), "
                f"Bracket=[{xl}, {xr}], Next pinch points={next_pts}",
                flush=True,
            )
            if not next_pts:
                print(f"  --> Converged within stop_tol={spec['stop_tol']}! Stopping early.", flush=True)
                break
            for v in next_pts:
                run_candidate(v, round_id=r_id)

        final_val, final_rec = select_best(evals_by_val, spec["tie_break"])
        locked[param] = final_val
        if param == "t_coarse":
            locked["pmr_floor"] = round(min(0.08, final_val * 0.5), 4)

        optimal_summary[param] = {
            "module": spec["module"],
            "optimal_value": final_val,
            "f1": final_rec["f1"],
            "precision": final_rec["precision"],
            "recall": final_rec["recall"],
            "drop_rate_pct": final_rec["drop_rate_pct"],
            "avg_latency_ms": final_rec["avg_latency_ms"],
            "mean_err_px": final_rec["mean_err_px"],
            "rescue_calls": final_rec["rescue_calls"],
            "points_evaluated": len(evals_by_val),
        }
        with open(opt_path, "w", encoding="utf-8") as f:
            json.dump({"locked_thresholds": locked, "details": optimal_summary}, f, indent=2)

        print(
            f"  *** LOCKED {param}* = {final_val} (F1={final_rec['f1']:.2f}%, P={final_rec['precision']:.2f}%, "
            f"R={final_rec['recall']:.2f}%, Drop={final_rec['drop_rate_pct']:.2f}%) ***",
            flush=True,
        )

    print("\nALL 7 MODULES BRACKETING COMPLETE!", flush=True)
    print(json.dumps({"locked_thresholds": locked, "details": optimal_summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
