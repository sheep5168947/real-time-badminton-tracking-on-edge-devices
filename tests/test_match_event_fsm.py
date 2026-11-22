# -*- coding: utf-8 -*-
"""
Unit Tests for Badminton Match Event FSM
========================================
Validates state transitions: READY -> RALLY_ACTIVE -> SMASH_DETECTED -> BALL_LANDED -> READY.
Zero emojis. Strict academic test discipline.
"""

import unittest
import numpy as np

from thesis.platforms.jetson_nano.runtime.match_event_fsm import (
    MatchEventFSM,
    MatchEventState,
)
from thesis.platforms.jetson_nano.homography.landing_judge import LandingDecision


class TestMatchEventFSM(unittest.TestCase):
    def setUp(self):
        self.fsm = MatchEventFSM(
            smash_speed_threshold_px=18.0,
            smash_min_downward_dy=4.0,
            smash_banner_frames=30,
            landing_banner_frames=45,
            post_rally_freeze_frames=10,
        )

    def test_initial_state_is_ready(self):
        self.assertEqual(self.fsm.state, MatchEventState.READY)
        label, color = self.fsm.get_hud_state_label()
        self.assertIn("READY", label)

    def test_transition_to_rally_active(self):
        # Frame 0: first detection
        state0 = self.fsm.update(0, (500.0, 300.0))
        self.assertEqual(state0, MatchEventState.READY)

        # Frame 1: second consecutive detection with moderate speed
        state1 = self.fsm.update(1, (505.0, 303.0))
        self.assertEqual(state1, MatchEventState.RALLY_ACTIVE)

    def test_transition_to_smash_detected(self):
        # Establish rally
        self.fsm.update(0, (500.0, 300.0))
        self.fsm.update(1, (505.0, 303.0))

        # Frame 2: sudden jump speed > 18 px with dy >= 4
        # dx = 10, dy = 20 -> speed = sqrt(100 + 400) = 22.36 px/frame
        state2 = self.fsm.update(2, (515.0, 323.0))
        self.assertEqual(state2, MatchEventState.SMASH_DETECTED)
        self.assertIsNotNone(self.fsm.active_smash)
        self.assertGreater(self.fsm.active_smash.speed_px_frame, 18.0)

    def test_transition_to_ball_landed(self):
        # Establish rally
        self.fsm.update(0, (500.0, 300.0))
        self.fsm.update(1, (505.0, 303.0))

        # Create dummy LandingDecision
        decision = LandingDecision(
            frame_idx=10,
            pixel_u=520.0,
            pixel_v=450.0,
            court_x_m=2.5,
            court_y_m=11.2,
            decision="IN",
            margin_cm=18.5,
            nearest_line="NEAR_BASELINE",
            is_singles=True,
            evaluation_latency_ms=0.08,
            timestamp=100.0,
        )

        state = self.fsm.update(10, (520.0, 450.0), landing_decision=decision)
        self.assertEqual(state, MatchEventState.BALL_LANDED)
        label, _ = self.fsm.get_hud_state_label()
        self.assertIn("IN", label)

    def test_full_lifecycle_and_reset(self):
        # 1. Start rally
        self.fsm.update(0, (500.0, 300.0))
        self.fsm.update(1, (505.0, 303.0))
        self.assertEqual(self.fsm.state, MatchEventState.RALLY_ACTIVE)

        # 2. Trigger landing
        decision = LandingDecision(
            frame_idx=5,
            pixel_u=510.0,
            pixel_v=310.0,
            court_x_m=2.5,
            court_y_m=11.2,
            decision="OUT",
            margin_cm=-5.0,
            nearest_line="RIGHT_SIDELINE",
            is_singles=True,
            evaluation_latency_ms=0.08,
            timestamp=100.0,
        )
        self.fsm.update(5, (510.0, 310.0), landing_decision=decision)
        self.assertEqual(self.fsm.state, MatchEventState.BALL_LANDED)

        # 3. Post-rally freeze duration (10 frames)
        for f in range(6, 17):
            self.fsm.update(f, (510.0, 310.0))

        self.assertEqual(self.fsm.state, MatchEventState.RALLY_CONCLUDED)

        # 4. Advance past landing_timer -> should reset to READY
        for f in range(17, 60):
            self.fsm.update(f, None)

        self.assertEqual(self.fsm.state, MatchEventState.READY)


if __name__ == "__main__":
    unittest.main()
