# -*- coding: utf-8 -*-
"""
Unit Tests for Court Homography Solver and BWF Metric Landing Judgment
======================================================================
Tests projective homography calculations, round-trip reprojection consistency,
in/out boundary classification, and calibration persistence.

Strict academic precision. Zero emojis.
"""

import os
import tempfile
import unittest
import numpy as np
import cv2

from thesis.platforms.jetson_nano.homography.court_model import (
    COURT_LENGTH,
    COURT_WIDTH_DOUBLES,
    COURT_WIDTH_SINGLES,
    KEYPOINTS,
    SINGLES_LEFT_X,
    SINGLES_RIGHT_X,
)
from thesis.platforms.jetson_nano.homography.homography_solver import (
    CourtHomography,
)


class TestCourtHomography(unittest.TestCase):
    """Test suite for CourtHomography transformation and boundary judgments."""

    def setUp(self):
        """
        Creates a synthetic camera view of a badminton court.
        Camera positioned 2.0m behind baseline, 2.5m high, looking down the court.
        Image resolution: 1280x720.
        Simulated 4 corner pixel coordinates:
            Near-Left:  (180, 680)  -> (0.0, 0.0)
            Near-Right: (1100, 680) -> (6.10, 0.0)
            Far-Right:  (860, 220)  -> (6.10, 13.40)
            Far-Left:   (420, 220)  -> (0.0, 13.40)
        """
        self.image_corners = [
            (180.0, 680.0),
            (1100.0, 680.0),
            (860.0, 220.0),
            (420.0, 220.0),
        ]
        self.canonical_homography = CourtHomography.from_four_corners(
            self.image_corners, court_type="FULL_COURT_DOUBLES"
        )

    def test_round_trip_reprojection(self):
        """Verify that pixel -> court -> pixel preserves coordinates within 0.01 px."""
        test_pixels = [
            (180.0, 680.0),
            (1100.0, 680.0),
            (860.0, 220.0),
            (420.0, 220.0),
            (640.0, 450.0),
            (500.0, 300.0),
            (750.0, 600.0),
        ]
        for u_orig, v_orig in test_pixels:
            x_m, y_m = self.canonical_homography.pixel_to_court(u_orig, v_orig)
            u_rec, v_rec = self.canonical_homography.court_to_pixel(x_m, y_m)
            self.assertAlmostEqual(u_rec, u_orig, delta=0.01)
            self.assertAlmostEqual(v_rec, v_orig, delta=0.01)

    def test_corner_correspondence_precision(self):
        """Verify that canonical corners map exactly to official BWF corner coordinates."""
        # Near-Left
        x, y = self.canonical_homography.pixel_to_court(180.0, 680.0)
        self.assertAlmostEqual(x, 0.0, delta=0.001)
        self.assertAlmostEqual(y, 0.0, delta=0.001)

        # Near-Right
        x, y = self.canonical_homography.pixel_to_court(1100.0, 680.0)
        self.assertAlmostEqual(x, 6.10, delta=0.001)
        self.assertAlmostEqual(y, 0.0, delta=0.001)

        # Far-Right
        x, y = self.canonical_homography.pixel_to_court(860.0, 220.0)
        self.assertAlmostEqual(x, 6.10, delta=0.001)
        self.assertAlmostEqual(y, 13.40, delta=0.001)

        # Far-Left
        x, y = self.canonical_homography.pixel_to_court(420.0, 220.0)
        self.assertAlmostEqual(x, 0.0, delta=0.001)
        self.assertAlmostEqual(y, 13.40, delta=0.001)

    def test_batch_transformation(self):
        """Verify batch transformations yield identical results to single-point transformations."""
        pts_img = np.array([
            [180.0, 680.0],
            [1100.0, 680.0],
            [640.0, 450.0],
            [860.0, 220.0],
        ])
        court_batch = self.canonical_homography.pixels_to_court_batch(pts_img)
        self.assertEqual(court_batch.shape, (4, 2))

        for i, (u, v) in enumerate(pts_img):
            x_single, y_single = self.canonical_homography.pixel_to_court(u, v)
            self.assertTrue(np.isclose(court_batch[i, 0], x_single, atol=1e-5))
            self.assertTrue(np.isclose(court_batch[i, 1], y_single, atol=1e-5))

        pixel_batch = self.canonical_homography.court_to_pixels_batch(court_batch)
        self.assertTrue(np.allclose(pixel_batch, pts_img, atol=1e-4))

    def test_bwf_judgment_center_in(self):
        """A shuttle landing dead center on the near court (3.05, 3.35) must be IN."""
        res = self.canonical_homography.judge_landing(3.05, 3.35, is_singles=True)
        self.assertEqual(res["decision"], "IN")
        self.assertGreater(res["margin_cm"], 100.0)

    def test_bwf_judgment_baseline_margin(self):
        """Test millimeter-precision landing near the baseline."""
        # 5 cm inside baseline
        res_in = self.canonical_homography.judge_landing(3.05, 0.05, is_singles=True)
        self.assertEqual(res_in["decision"], "IN")
        self.assertEqual(res_in["nearest_line"], "NEAR_BASELINE")
        self.assertAlmostEqual(res_in["margin_cm"], 5.0, delta=0.1)

        # Exactly on the baseline outer edge (0.00 m)
        res_edge = self.canonical_homography.judge_landing(3.05, 0.00, is_singles=True)
        self.assertEqual(res_edge["decision"], "IN")
        self.assertAlmostEqual(res_edge["margin_cm"], 0.0, delta=0.1)

        # 5 cm outside baseline (-0.05 m)
        res_out = self.canonical_homography.judge_landing(3.05, -0.05, is_singles=True)
        self.assertEqual(res_out["decision"], "OUT")
        self.assertEqual(res_out["nearest_line"], "NEAR_BASELINE")
        self.assertAlmostEqual(res_out["margin_cm"], -5.0, delta=0.1)

    def test_bwf_judgment_doubles_alley(self):
        """
        Shuttle landing in the doubles alley (X = 0.20 m):
        - Must be IN for Doubles.
        - Must be OUT for Singles.
        """
        alley_x = 0.20
        alley_y = 3.00

        # Doubles: inside doubles sideline (0.00 to 6.10)
        res_doubles = self.canonical_homography.judge_landing(alley_x, alley_y, is_singles=False)
        self.assertEqual(res_doubles["decision"], "IN")
        self.assertEqual(res_doubles["nearest_line"], "LEFT_SIDELINE")
        self.assertAlmostEqual(res_doubles["margin_cm"], 20.0, delta=0.1)

        # Singles: outside singles sideline (0.46 to 5.64), distance = 0.46 - 0.20 = 0.26 m = 26 cm
        res_singles = self.canonical_homography.judge_landing(alley_x, alley_y, is_singles=True)
        self.assertEqual(res_singles["decision"], "OUT")
        self.assertEqual(res_singles["nearest_line"], "LEFT_SIDELINE")
        self.assertAlmostEqual(res_singles["margin_cm"], -26.0, delta=0.1)

    def test_bwf_judgment_corner_diagonal_margin(self):
        """
        Shuttle landing outside both left sideline and baseline (e.g. -0.03, -0.04 m):
        Euclidean distance outside corner should be sqrt(3^2 + 4^2) = 5 cm.
        """
        res_corner = self.canonical_homography.judge_landing(-0.03, -0.04, is_singles=False)
        self.assertEqual(res_corner["decision"], "OUT")
        self.assertAlmostEqual(res_corner["margin_cm"], -5.0, delta=0.1)

    def test_save_and_load_calibration(self):
        """Verify calibration file persistence."""
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            self.canonical_homography.save_calibration(tmp_path)
            loaded = CourtHomography.load_calibration(tmp_path)
            self.assertTrue(np.allclose(self.canonical_homography.H, loaded.H))

            # Test prediction identity
            orig_court = self.canonical_homography.pixel_to_court(640.0, 450.0)
            loaded_court = loaded.pixel_to_court(640.0, 450.0)
            self.assertTrue(np.allclose(orig_court, loaded_court))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_invalid_homography_matrix(self):
        """Verify error handling on non-invertible singular matrices."""
        singular_h = np.zeros((3, 3))
        with self.assertRaises(ValueError):
            CourtHomography(singular_h)

    def test_insufficient_points(self):
        """Verify error handling when less than 4 points are supplied."""
        with self.assertRaises(ValueError):
            CourtHomography.from_point_correspondences(
                [(0, 0), (1, 1), (2, 2)],
                [(0, 0), (1, 1), (2, 2)]
            )

    def test_auto_court_detector_empty_frame(self):
        """Verify detector handles empty/black frame gracefully without crashing."""
        from thesis.platforms.jetson_nano.homography.auto_court_detector import AutoCourtDetector
        black_img = np.zeros((720, 1280, 3), dtype=np.uint8)
        detector = AutoCourtDetector()
        res = detector.detect_court(black_img)
        self.assertIsNone(res)

    def test_auto_court_detector_synthetic_court(self):
        """Verify detector successfully identifies court lines from clean synthetic image."""
        from thesis.platforms.jetson_nano.homography.auto_court_detector import (
            AutoCourtDetector,
            compute_line_intersection,
        )
        # Test parallel line intersection returns None
        l1 = (0.0, 100.0, 1280.0, 100.0)
        l2 = (0.0, 200.0, 1280.0, 200.0)
        self.assertIsNone(compute_line_intersection(l1, l2))

        # Test orthogonal line intersection
        l_horiz = (0.0, 500.0, 1280.0, 500.0)
        l_vert = (640.0, 0.0, 640.0, 720.0)
        pt = compute_line_intersection(l_horiz, l_vert)
        self.assertIsNotNone(pt)
        self.assertAlmostEqual(pt[0], 640.0, delta=0.01)
        self.assertAlmostEqual(pt[1], 500.0, delta=0.01)

        # Create synthetic court image
        synth_img = np.full((720, 1280, 3), 40, dtype=np.uint8)  # dark background
        white = (255, 255, 255)
        # Draw 4 boundaries:
        # Near baseline (y=650)
        cv2.line(synth_img, (200, 650), (1080, 650), white, 4)
        # Far baseline (y=200)
        cv2.line(synth_img, (400, 200), (880, 200), white, 4)
        # Left sideline
        cv2.line(synth_img, (200, 650), (400, 200), white, 4)
        # Right sideline
        cv2.line(synth_img, (1080, 650), (880, 200), white, 4)

        detector = AutoCourtDetector()
        homography = detector.detect_court(synth_img, court_type="FULL_COURT_DOUBLES")
        self.assertIsNotNone(homography)
        self.assertEqual(homography.H.shape, (3, 3))

    def test_realtime_landing_judge_settle_and_overlay(self):
        """Verify real-time landing judge triggers on trajectory settle and renders HUD."""
        from thesis.platforms.jetson_nano.homography.landing_judge import RealTimeLandingJudge

        judge = RealTimeLandingJudge(
            homography=self.canonical_homography,
            is_singles=True,
            settle_window_size=4,
            max_settle_displacement_px=5.0,
        )

        # Ingest flying trajectory towards center of court
        flying_stream = [
            (10, (640.0, 300.0)),
            (11, (640.0, 350.0)),
            (12, (640.0, 400.0)),
            (13, (640.0, 450.0)),
        ]
        for f_idx, pt in flying_stream:
            dec = judge.update(f_idx, pt)
            self.assertIsNone(dec)

        # Ingest settled points at (640, 450)
        settle_stream = [
            (14, (640.5, 450.2)),
            (15, (640.2, 450.1)),
            (16, (640.1, 450.0)),
            (17, (640.0, 450.0)),
        ]
        decision = None
        for f_idx, pt in settle_stream:
            dec = judge.update(f_idx, pt)
            if dec is not None:
                decision = dec

        self.assertIsNotNone(decision)
        self.assertEqual(decision.decision, "IN")
        self.assertGreater(decision.margin_cm, 50.0)
        self.assertLess(decision.evaluation_latency_ms, 5.0)  # Sub-millisecond on modern CPU

        # Further updates should not trigger new decision until reset
        subsequent_dec = judge.update(18, (640.0, 450.0))
        self.assertIsNone(subsequent_dec)

        # Test overlay rendering
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        rendered = judge.render_overlay(dummy_frame, decision)
        self.assertEqual(rendered.shape, (720, 1280, 3))
        # Verify rendered image has non-zero pixels from HUD banner
        self.assertGreater(np.sum(rendered), 0)

        # Test reset
        judge.reset()
        self.assertFalse(judge.landing_decided)
        self.assertIsNone(judge.last_decision)


if __name__ == "__main__":
    unittest.main()
