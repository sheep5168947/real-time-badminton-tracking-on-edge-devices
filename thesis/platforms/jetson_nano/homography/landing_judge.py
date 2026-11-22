# -*- coding: utf-8 -*-
"""
Real-Time Badminton Landing Judgment Integrator
==============================================
Monitors shuttlecock trajectories from real-time tracking, detects touchdown /
landing events based on kinematic deceleration and spatial settling, and evaluates
instantaneous BWF boundary decisions (IN/OUT) with centimeter-precision margins.

Zero emojis. Strict academic precision.
"""

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple, Union
import numpy as np
import cv2

from thesis.platforms.jetson_nano.homography.court_model import (
    COURT_LENGTH,
    COURT_WIDTH_DOUBLES,
    COURT_WIDTH_SINGLES,
    KEYPOINTS,
    NET_Y,
)
from thesis.platforms.jetson_nano.homography.homography_solver import (
    CourtHomography,
)


@dataclass
class LandingDecision:
    """Represents an evaluated landing event decision."""
    frame_idx: int
    pixel_u: float
    pixel_v: float
    court_x_m: float
    court_y_m: float
    decision: str  # "IN" or "OUT"
    margin_cm: float  # Positive: safety margin inside; Negative: distance outside
    nearest_line: str  # e.g., "LEFT_SIDELINE", "NEAR_BASELINE"
    is_singles: bool
    evaluation_latency_ms: float
    timestamp: float

    def to_dict(self) -> Dict[str, Union[str, float, int, bool]]:
        return {
            "frame_idx": self.frame_idx,
            "pixel_u": round(self.pixel_u, 2),
            "pixel_v": round(self.pixel_v, 2),
            "court_x_m": round(self.court_x_m, 4),
            "court_y_m": round(self.court_y_m, 4),
            "decision": self.decision,
            "margin_cm": round(self.margin_cm, 2),
            "nearest_line": self.nearest_line,
            "is_singles": self.is_singles,
            "evaluation_latency_ms": round(self.evaluation_latency_ms, 3),
            "timestamp": self.timestamp,
        }


class RealTimeLandingJudge:
    """
    Online trajectory monitor and landing decision engine.
    Ingests continuous (x, y) ball tracking outputs and triggers instant
    in/out calls upon floor contact.
    """

    def __init__(
        self,
        homography: CourtHomography,
        is_singles: bool = True,
        settle_window_size: int = 4,
        max_settle_displacement_px: float = 5.5,
        max_mean_displacement_px: float = 3.5,
        min_descent_px: float = 10.0,
        min_descent_frames: int = 4,
        serve_speed_threshold_px: float = 15.0,
    ):
        """
        Args:
            homography: Pre-calibrated 2D court homography model.
            is_singles: True for singles court boundaries, False for doubles.
            settle_window_size: Number of consecutive static frames required to confirm touchdown.
            max_settle_displacement_px: Maximum allowed movement between frames to qualify as settled on floor.
            max_mean_displacement_px: Maximum allowed average movement within the settle window.
            min_descent_px: Minimum vertical downward travel (delta v) in pixels prior to landing.
            min_descent_frames: Number of frames over which prior descent is measured.
            serve_speed_threshold_px: Speed in px/frame required to transition from serve preparation to active rally.
        """
        self.homography = homography
        self.is_singles = is_singles
        self.settle_window_size = settle_window_size
        self.max_settle_displacement_px = max_settle_displacement_px
        self.max_mean_displacement_px = max_mean_displacement_px
        self.min_descent_px = min_descent_px
        self.min_descent_frames = min_descent_frames
        self.serve_speed_threshold_px = serve_speed_threshold_px

        # State tracking (buffer holds up to 25 frames for descent and settle detection)
        self.recent_points: Deque[Tuple[int, float, float]] = deque(maxlen=25)
        self.rally_started: bool = False
        self.landing_decided: bool = False
        self.last_decision: Optional[LandingDecision] = None

    def reset(self) -> None:
        """Reset internal trajectory buffer for a new rally."""
        self.recent_points.clear()
        self.rally_started = False
        self.landing_decided = False
        self.last_decision = None

    def update(
        self,
        frame_idx: int,
        ball_pt: Optional[Tuple[float, float]],
    ) -> Optional[LandingDecision]:
        """
        Ingest a new tracking measurement for the current frame.
        
        Args:
            frame_idx: Sequential frame index.
            ball_pt: (u, v) image coordinates if ball is visible, or None if lost.
            
        Returns:
            LandingDecision if a touchdown event is newly confirmed, else None.
        """
        if self.landing_decided:
            return None

        if ball_pt is not None:
            u, v = ball_pt
            if len(self.recent_points) > 0:
                prev_frame, prev_u, prev_v = self.recent_points[-1]
                # If there was a multi-frame tracking gap, reset buffer continuity
                if frame_idx - prev_frame > 2:
                    self.recent_points.clear()
                else:
                    speed = math.hypot(u - prev_u, v - prev_v)
                    if speed >= self.serve_speed_threshold_px:
                        self.rally_started = True

            self.recent_points.append((frame_idx, float(u), float(v)))

        # Do not trigger landing before the rally has commenced (filters serve preparation stillness)
        if not self.rally_started:
            return None

        return self._check_buffer_settlement(frame_idx)

    def _check_buffer_settlement(
        self,
        current_frame_idx: int,
    ) -> Optional[LandingDecision]:
        """
        Check if the tail of the trajectory buffer meets the criteria for a floor touchdown:
        1. Buffer must contain sufficient continuous frames (settle_window + min_descent_frames).
        2. Preceding points must exhibit downward descent towards court floor (descent_dy >= min_descent_px).
        3. Tail points must exhibit spatial stillness (max_step <= max_settle_displacement_px,
           mean_step <= max_mean_displacement_px).
        """
        required_len = self.settle_window_size + self.min_descent_frames
        if len(self.recent_points) < required_len:
            return None

        pts = list(self.recent_points)
        tail = pts[-self.settle_window_size:]
        prec = pts[-required_len:-self.settle_window_size]

        # 1. Check spatial stillness: consecutive displacements within tail
        steps = []
        for i in range(len(tail) - 1):
            dx = tail[i + 1][1] - tail[i][1]
            dy = tail[i + 1][2] - tail[i][2]
            steps.append(math.hypot(dx, dy))

        max_step = max(steps) if steps else 0.0
        mean_step = (sum(steps) / len(steps)) if steps else 0.0

        is_settled = (max_step <= self.max_settle_displacement_px) and (mean_step <= self.max_mean_displacement_px)
        if not is_settled:
            return None

        # 2. Check preceding descent: prior to tail, ball must have been descending (v increasing)
        descent_dy = tail[0][2] - prec[0][2]
        if descent_dy < self.min_descent_px:
            return None

        touchdown_frame, touch_u, touch_v = tail[0]

        t_start = time.perf_counter()
        judg = self.homography.judge_pixel_landing(touch_u, touch_v, is_singles=self.is_singles)
        latency_ms = (time.perf_counter() - t_start) * 1000.0

        decision = LandingDecision(
            frame_idx=touchdown_frame,
            pixel_u=touch_u,
            pixel_v=touch_v,
            court_x_m=float(judg["court_x"]),
            court_y_m=float(judg["court_y"]),
            decision=str(judg["decision"]),
            margin_cm=float(judg["margin_cm"]),
            nearest_line=str(judg["nearest_line"]),
            is_singles=self.is_singles,
            evaluation_latency_ms=latency_ms,
            timestamp=time.time(),
        )

        self.landing_decided = True
        self.last_decision = decision
        return decision

    def render_overlay(
        self,
        frame: np.ndarray,
        current_decision: Optional[LandingDecision] = None,
        draw_court_mesh: bool = True,
    ) -> np.ndarray:
        """
        Render real-time decision overlay HUD on top of camera frame.
        
        Displays:
            - Landing target reticle with millimeter margin.
            - High-contrast decision banner (IN: Green, OUT: Red).
            - Real-world metric court coordinate readout.
        """
        overlay = frame.copy()
        h, w = frame.shape[:2]

        # Draw projected court boundaries if requested
        if draw_court_mesh:
            self._draw_court_boundaries(overlay)

        dec = current_decision or self.last_decision
        if dec is not None:
            u, v = int(round(dec.pixel_u)), int(round(dec.pixel_v))
            is_in = (dec.decision == "IN")
            color = (0, 200, 0) if is_in else (0, 0, 220)  # Green or Red in BGR

            # Draw landing crosshair and target circles
            cv2.circle(overlay, (u, v), 18, color, 3, cv2.LINE_AA)
            cv2.circle(overlay, (u, v), 6, color, -1, cv2.LINE_AA)
            cv2.line(overlay, (u - 25, v), (u + 25, v), color, 2, cv2.LINE_AA)
            cv2.line(overlay, (u, v - 25), (u, v + 25), color, 2, cv2.LINE_AA)

            # Draw top HUD banner
            banner_h = 75
            banner_w = 440
            banner_x = (w - banner_w) // 2
            banner_y = 20

            # Banner background box with border
            cv2.rectangle(
                overlay,
                (banner_x, banner_y),
                (banner_x + banner_w, banner_y + banner_h),
                (20, 20, 20),
                -1,
            )
            cv2.rectangle(
                overlay,
                (banner_x, banner_y),
                (banner_x + banner_w, banner_y + banner_h),
                color,
                3,
            )

            # Main decision text: "DECISION: IN" or "DECISION: OUT"
            sign_str = "+" if dec.margin_cm >= 0 else ""
            main_text = f"{dec.decision}: {sign_str}{dec.margin_cm:.1f} cm"
            cv2.putText(
                overlay,
                main_text,
                (banner_x + 20, banner_y + 40),
                cv2.FONT_HERSHEY_DUPLEX,
                1.1,
                color,
                2,
                cv2.LINE_AA,
            )

            # Subtitle text: Coordinates and nearest line
            sub_text = (
                f"Line: {dec.nearest_line} | "
                f"Coord: ({dec.court_x_m:.2f}m, {dec.court_y_m:.2f}m) | "
                f"Lat: {dec.evaluation_latency_ms:.2f}ms"
            )
            cv2.putText(
                overlay,
                sub_text,
                (banner_x + 15, banner_y + 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )

        return overlay

    def _draw_court_boundaries(self, img: np.ndarray) -> None:
        """Draw official BWF line overlays reprojected from metric space."""
        # Key lines in metric space (X1, Y1) to (X2, Y2)
        lines_metric = [
            # Doubles outer boundaries
            ((0.0, 0.0), (COURT_WIDTH_DOUBLES, 0.0)),
            ((COURT_WIDTH_DOUBLES, 0.0), (COURT_WIDTH_DOUBLES, COURT_LENGTH)),
            ((COURT_WIDTH_DOUBLES, COURT_LENGTH), (0.0, COURT_LENGTH)),
            ((0.0, COURT_LENGTH), (0.0, 0.0)),
            # Singles sidelines
            ((0.46, 0.0), (0.46, COURT_LENGTH)),
            ((5.64, 0.0), (5.64, COURT_LENGTH)),
            # Net line
            ((0.0, NET_Y), (COURT_WIDTH_DOUBLES, NET_Y)),
        ]

        for pt1_m, pt2_m in lines_metric:
            try:
                u1, v1 = self.homography.court_to_pixel(pt1_m[0], pt1_m[1])
                u2, v2 = self.homography.court_to_pixel(pt2_m[0], pt2_m[1])
                p1 = (int(round(u1)), int(round(v1)))
                p2 = (int(round(u2)), int(round(v2)))
                cv2.line(img, p1, p2, (200, 200, 200), 1, cv2.LINE_AA)
            except Exception:
                continue
