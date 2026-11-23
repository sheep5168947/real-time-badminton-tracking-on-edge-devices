# -*- coding: utf-8 -*-
"""
Badminton Match Event Finite State Machine (MatchEventFSM)
==========================================================
Coordinates real-time game transitions from tracking telemetry, detects instantaneous
smash events, handles floor landing confirmations, and schedules tactical HUD banners.

State Transition Topology:
  [READY / IDLE]
       | (ball motion confirmed)
       v
  [RALLY_ACTIVE] <----------------------+
       | (speed spike > 18 px/frame)    | (recovery / rally continues)
       v                                |
  [SMASH_DETECTED] ---------------------+
       |                                |
       +--------> [BALL_LANDED] <-------+
                        | (touchdown confirmed)
                        v
               [RALLY_CONCLUDED]
                        | (timeout 2.5s)
                        v
                  [READY / IDLE]

Zero emojis. Strict academic standards.
"""

import enum
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from thesis.platforms.jetson_nano.homography.landing_judge import LandingDecision
from thesis.platforms.jetson_nano.trajectory_3d.ballistic_solver_3d import Trajectory3DResult


class MatchEventState(enum.Enum):
    READY = "READY"
    RALLY_ACTIVE = "RALLY_ACTIVE"
    SMASH_DETECTED = "SMASH_DETECTED"
    BALL_LANDED = "BALL_LANDED"
    RALLY_CONCLUDED = "RALLY_CONCLUDED"


@dataclass
class SmashEvent:
    """Represents a detected high-velocity badminton smash or aggressive drive."""
    start_frame: int
    speed_px_frame: float
    estimated_speed_kmh: Optional[float]
    contact_height_m: Optional[float]
    direction_downward: bool
    timestamp: float


class MatchEventFSM:
    """
    Finite State Machine managing badminton match phases and tactical HUD timing.
    """

    def __init__(
        self,
        smash_speed_threshold_px: float = 18.0,
        smash_min_downward_dy: float = 4.0,
        smash_banner_frames: int = 75,       # 2.5 seconds @ 30 FPS
        landing_banner_frames: int = 90,     # 3.0 seconds @ 30 FPS
        post_rally_freeze_frames: int = 45,  # 1.5 seconds post-decision freeze
    ):
        self.smash_speed_threshold_px = float(smash_speed_threshold_px)
        self.smash_min_downward_dy = float(smash_min_downward_dy)
        self.smash_banner_frames = int(smash_banner_frames)
        self.landing_banner_frames = int(landing_banner_frames)
        self.post_rally_freeze_frames = int(post_rally_freeze_frames)

        # State Variables
        self.state: MatchEventState = MatchEventState.READY
        self.last_ball_point: Optional[Tuple[float, float]] = None
        self.last_ball_frame: Optional[int] = None
        self.consecutive_active_frames: int = 0

        # Event Records
        self.active_smash: Optional[SmashEvent] = None
        self.active_landing: Optional[LandingDecision] = None
        self.smash_timer: int = 0
        self.landing_timer: int = 0
        self.concluded_timer: int = 0

        # Rally Flight History
        self.flight_points: List[Tuple[int, float, float]] = []

    def reset(self) -> None:
        """Reset state machine for a new rally."""
        self.state = MatchEventState.READY
        self.last_ball_point = None
        self.last_ball_frame = None
        self.consecutive_active_frames = 0
        self.active_smash = None
        self.active_landing = None
        self.smash_timer = 0
        self.landing_timer = 0
        self.concluded_timer = 0
        self.flight_points.clear()

    def update(
        self,
        frame_idx: int,
        ball_pt: Optional[Tuple[float, float]],
        landing_decision: Optional[LandingDecision] = None,
        trajectory_3d: Optional[Trajectory3DResult] = None,
    ) -> MatchEventState:
        """
        Advance state machine by one streaming frame.

        Args:
            frame_idx: Current frame index.
            ball_pt: 2D image coordinates (u, v) or None if occluded.
            landing_decision: Output from RealTimeLandingJudge if triggered.
            trajectory_3d: Output from BallisticSolver3D if solved.

        Returns:
            Current MatchEventState.
        """
        # Decrement display timers
        if self.smash_timer > 0:
            self.smash_timer -= 1
            if self.smash_timer == 0:
                self.active_smash = None

        if self.landing_timer > 0:
            self.landing_timer -= 1

        # Integrate 3D ballistic result if newly available
        if trajectory_3d is not None and self.active_smash is not None:
            self.active_smash.estimated_speed_kmh = trajectory_3d.initial_velocity_km_h
            self.active_smash.contact_height_m = trajectory_3d.contact_height_m

        # Prioritize Landing Trigger (Hard boundary stop)
        if landing_decision is not None and self.state != MatchEventState.BALL_LANDED:
            self.state = MatchEventState.BALL_LANDED
            self.active_landing = landing_decision
            self.landing_timer = self.landing_banner_frames
            self.concluded_timer = self.post_rally_freeze_frames
            return self.state

        # State 1: BALL_LANDED
        if self.state == MatchEventState.BALL_LANDED:
            if self.concluded_timer > 0:
                self.concluded_timer -= 1
            else:
                self.state = MatchEventState.RALLY_CONCLUDED
            return self.state

        # State 2: RALLY_CONCLUDED
        if self.state == MatchEventState.RALLY_CONCLUDED:
            if self.landing_timer == 0:
                self.reset()
            return self.state

        # State 3: Normal In-Flight Kinematic Tracking (READY / RALLY_ACTIVE / SMASH_DETECTED)
        if ball_pt is not None:
            u, v = ball_pt
            self.flight_points.append((frame_idx, float(u), float(v)))

            if self.last_ball_point is not None and self.last_ball_frame is not None:
                dt_frames = frame_idx - self.last_ball_frame
                if 1 <= dt_frames <= 2:
                    dx = u - self.last_ball_point[0]
                    dy = v - self.last_ball_point[1]
                    speed = math.hypot(dx, dy) / float(dt_frames)

                    self.consecutive_active_frames += 1

                    # Transition from READY to RALLY_ACTIVE
                    if self.state == MatchEventState.READY and self.consecutive_active_frames >= 2:
                        self.state = MatchEventState.RALLY_ACTIVE

                    # Check Smash Trigger Criteria: Sudden high velocity + downward travel
                    if speed >= self.smash_speed_threshold_px and dy >= self.smash_min_downward_dy:
                        self.state = MatchEventState.SMASH_DETECTED
                        self.active_smash = SmashEvent(
                            start_frame=frame_idx,
                            speed_px_frame=speed,
                            estimated_speed_kmh=None,
                            contact_height_m=None,
                            direction_downward=True,
                            timestamp=time.time(),
                        )
                        self.smash_timer = self.smash_banner_frames
                    elif self.state == MatchEventState.SMASH_DETECTED and self.smash_timer < (self.smash_banner_frames - 15):
                        # Revert back to RALLY_ACTIVE after initial smash burst if rally continues
                        self.state = MatchEventState.RALLY_ACTIVE
                else:
                    self.consecutive_active_frames = 0
            else:
                self.consecutive_active_frames = 1

            self.last_ball_point = (u, v)
            self.last_ball_frame = frame_idx
        else:
            # Ball lost or occluded
            self.consecutive_active_frames = 0

        return self.state

    def get_hud_state_label(self) -> Tuple[str, Tuple[int, int, int]]:
        """
        Returns display string and BGR color code for the primary HUD state badge.
        """
        if self.state == MatchEventState.READY:
            return "READY: AWAITING RALLY", (148, 163, 184)          # Slate gray
        elif self.state == MatchEventState.RALLY_ACTIVE:
            return "RALLY ACTIVE: IN FLIGHT", (52, 211, 153)         # Emerald green
        elif self.state == MatchEventState.SMASH_DETECTED:
            return "SMASH DETECTED", (56, 189, 248)                  # Electric cyan
        elif self.state == MatchEventState.BALL_LANDED:
            if self.active_landing and self.active_landing.decision == "IN":
                return "HAWK-EYE: IN", (74, 222, 128)                # Bright green
            else:
                return "HAWK-EYE: OUT", (70, 70, 240)               # Crimson red (BGR)
        elif self.state == MatchEventState.RALLY_CONCLUDED:
            return "RALLY CONCLUDED", (251, 191, 36)                 # Amber gold
        return "IDLE", (148, 163, 184)
