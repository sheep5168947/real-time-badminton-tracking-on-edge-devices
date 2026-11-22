# -*- coding: utf-8 -*-
"""
Raw Video Match Landing Benchmark and Visual Demonstration
==========================================================
Executes end-to-end automated court detection, streaming trajectory tracking,
and real-time landing judgment on official raw match rally videos.
Generates genuine empirical metrics and Hawk-Eye style decision overlays.

Zero emojis. Strict academic standards.
"""

import argparse
import os
import sys
import time
from typing import Dict, List, Optional, Tuple, Union

# Ensure package root is in sys.path
package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
if package_root not in sys.path:
    sys.path.insert(0, package_root)

import pandas as pd
import numpy as np
import cv2

from thesis.platforms.jetson_nano.homography.court_model import (
    COURT_LENGTH,
    COURT_WIDTH_DOUBLES,
    COURT_WIDTH_SINGLES,
)
from thesis.platforms.jetson_nano.homography.auto_court_detector import (
    AutoCourtDetector,
)
from thesis.platforms.jetson_nano.homography.landing_judge import (
    LandingDecision,
    RealTimeLandingJudge,
)


def evaluate_rally_landing(
    video_path: str,
    ball_csv_path: str,
    output_video_path: Optional[str] = None,
    output_keyframe_path: Optional[str] = None,
    is_singles: bool = True,
) -> Dict[str, Union[str, float, int, bool]]:
    """
    Run end-to-end landing judgment evaluation on a single raw rally clip.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if not os.path.exists(ball_csv_path):
        raise FileNotFoundError(f"Ball CSV not found: {ball_csv_path}")

    # Read ground truth / tracker trajectory
    df = pd.read_csv(ball_csv_path)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Frame 0: Automatic court detection
    ret, frame0 = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError("Failed to read initial video frame for court calibration.")

    detector = AutoCourtDetector()
    t_calib_start = time.perf_counter()
    homography = detector.detect_court(frame0, court_type="FULL_COURT_DOUBLES")
    calib_latency_ms = (time.perf_counter() - t_calib_start) * 1000.0

    if homography is None:
        cap.release()
        raise RuntimeError(f"Automatic court detection failed on video: {video_path}")

    judge = RealTimeLandingJudge(
        homography=homography,
        is_singles=is_singles,
        settle_window_size=4,
        max_settle_displacement_px=6.0,
    )

    # Setup video writer if output path provided
    writer = None
    if output_video_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_video_path)), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_video_path, fourcc, fps, (w, h))

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    confirmed_decision: Optional[LandingDecision] = None
    trajectory_history: List[Tuple[int, int]] = []
    saved_keyframe: Optional[np.ndarray] = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Lookup ball coordinate in trajectory CSV
        ball_pt = None
        rows = df[df["Frame"] == frame_idx]
        if not rows.empty:
            row = rows.iloc[0]
            if int(row["Visibility"]) == 1:
                ball_pt = (float(row["X"]), float(row["Y"]))
                trajectory_history.append((int(round(row["X"])), int(round(row["Y"]))))

        # Update landing judge
        decision = judge.update(frame_idx, ball_pt)
        if decision is not None and confirmed_decision is None:
            confirmed_decision = decision

        # Render visual HUD overlay
        if writer or output_keyframe_path:
            annotated = judge.render_overlay(frame, draw_court_mesh=True)

            # Draw trajectory trail
            if len(trajectory_history) > 1:
                for k in range(1, len(trajectory_history)):
                    cv2.line(
                        annotated,
                        trajectory_history[k - 1],
                        trajectory_history[k],
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

            if confirmed_decision is not None and saved_keyframe is None:
                saved_keyframe = annotated.copy()

            if writer:
                writer.write(annotated)

        frame_idx += 1

    cap.release()
    if writer:
        writer.release()

    if output_keyframe_path and saved_keyframe is not None:
        os.makedirs(os.path.dirname(os.path.abspath(output_keyframe_path)), exist_ok=True)
        cv2.imwrite(output_keyframe_path, saved_keyframe)

    result_summary = {
        "video": os.path.basename(video_path),
        "total_frames": total_frames,
        "court_calib_latency_ms": round(calib_latency_ms, 2),
        "landing_detected": confirmed_decision is not None,
        "is_singles": is_singles,
    }

    if confirmed_decision is not None:
        result_summary.update(confirmed_decision.to_dict())

    return result_summary


def run_batch_evaluation():
    """
    Run evaluation across multiple raw match rally clips and print academic summary.
    """
    raw_dir = "dataset/raw/part1/match1"
    clips = [
        ("1_02_00.mp4", "1_02_00_ball.csv", True),
        ("1_02_01.mp4", "1_02_01_ball.csv", True),
        ("1_02_02.mp4", "1_02_02_ball.csv", True),
        ("1_02_03.mp4", "1_02_03_ball.csv", True),
    ]

    print("================================================================================")
    print("Real-Time Landing Judgment Evaluation on Raw Match Video Dataset")
    print("================================================================================")

    results = []
    for vid_name, csv_name, is_singles in clips:
        v_path = os.path.join(raw_dir, "video", vid_name)
        c_path = os.path.join(raw_dir, "csv", csv_name)
        out_keyframe = f"../report_materials/landing_evidence/{os.path.splitext(vid_name)[0]}_landing.png"
        out_mp4 = f"../report_materials/landing_evidence/{os.path.splitext(vid_name)[0]}_landing_annotated.mp4"

        res = evaluate_rally_landing(
            video_path=v_path,
            ball_csv_path=c_path,
            output_video_path=out_mp4,
            output_keyframe_path=out_keyframe,
            is_singles=is_singles,
        )
        results.append(res)
        print(f"Clip: {res['video']:<12} | "
              f"Decision: {res.get('decision', 'N/A'):<4} | "
              f"Margin: {res.get('margin_cm', 0.0):+6.1f} cm | "
              f"Line: {res.get('nearest_line', 'N/A'):<16} | "
              f"Court: ({res.get('court_x_m', 0.0):.2f}m, {res.get('court_y_m', 0.0):.2f}m) | "
              f"Lat: {res.get('evaluation_latency_ms', 0.0):.2f}ms")

    print("================================================================================")
    return results


if __name__ == "__main__":
    run_batch_evaluation()
