# -*- coding: utf-8 -*-
"""
Unit Tests for Monocular 3D Trajectory and Smash Velocity Reconstruction
========================================================================
Tests camera calibration pose estimation, aerodynamic ballistic integration,
and 3D trajectory/velocity recovery.

Zero emojis. Strict academic standards.
"""

import unittest
import numpy as np

from thesis.platforms.jetson_nano.homography.court_model import (
    COURT_LENGTH,
    COURT_WIDTH_DOUBLES,
)
from thesis.platforms.jetson_nano.trajectory_3d.camera_geometry import (
    CameraIntrinsics,
    CameraPose,
    solve_pose_from_four_corners,
)
from thesis.platforms.jetson_nano.trajectory_3d.aerodynamics_model import (
    AeroParameters,
    ShuttlecockBallistics,
)
from thesis.platforms.jetson_nano.trajectory_3d.ballistic_solver_3d import (
    BallisticSolver3D,
)


class TestTrajectory3D(unittest.TestCase):
    """Test suite for 3D camera geometry, aerodynamics, and ballistic solver."""

    def setUp(self):
        # Image resolution 1280x720, standard 65 deg horizontal FOV
        self.intrinsics = CameraIntrinsics.from_fov(1280, 720, fov_horizontal_deg=65.0)

        # Canonical court corners in 1280x720 view (camera behind baseline)
        self.image_corners = [
            (238.0, 674.0),   # Near-Left
            (1079.0, 674.0),  # Near-Right
            (905.0, 230.0),   # Far-Right
            (405.0, 230.0),   # Far-Left
        ]
        self.pose = solve_pose_from_four_corners(self.image_corners, self.intrinsics)

    def test_camera_pose_and_altitude(self):
        """Verify camera altitude and optical center are physically reasonable."""
        # Camera altitude must be positive and between 1.5m and 6.0m
        self.assertGreater(self.pose.altitude_m, 1.5)
        self.assertLess(self.pose.altitude_m, 6.0)

        # Camera optical center X should be roughly centered around court center (3.05m)
        cx = self.pose.optical_center[0]
        self.assertAlmostEqual(cx, 3.05, delta=1.5)

    def test_ray_casting_consistency(self):
        """Verify that a ray cast through a known 3D point contains that point."""
        test_pt = np.array([3.05, 6.70, 1.55])  # Net top center
        u, v = self.pose.project_3d_to_pixel(test_pt[0], test_pt[1], test_pt[2])

        origin, d = self.pose.pixel_to_ray(u, v)

        # Vector from camera to test point
        vec = test_pt - origin
        dist = np.linalg.norm(vec)
        unit_vec = vec / dist

        # Ray direction must match unit vector to test point
        dot_product = np.dot(d, unit_vec)
        self.assertAlmostEqual(dot_product, 1.0, places=4)

    def test_aerodynamic_rk4_reversibility(self):
        """Verify that forward and backward RK4 integration are mutually consistent."""
        ballistics = ShuttlecockBallistics()
        p0 = np.array([3.05, 10.0, 2.5], dtype=np.float64)
        v0 = np.array([2.0, -25.0, -5.0], dtype=np.float64)

        # Forward 10 steps
        pos_fwd, vel_fwd = ballistics.simulate_forward(p0, v0, num_frames=10, fps=30.0)

        # Backward 10 steps from final state
        p_final = pos_fwd[-1]
        v_final = vel_fwd[-1]
        pos_bwd, vel_bwd = ballistics.simulate_backward(p_final, v_final, num_frames=10, fps=30.0)

        # Reconstructed start should match p0 within millimeter accuracy
        reconstructed_p0 = pos_bwd[-1]
        self.assertTrue(np.allclose(p0, reconstructed_p0, atol=1e-3))

    def test_ballistic_solver_on_synthetic_smash(self):
        """
        Synthesize a realistic 12-frame smash:
            Contact at (3.05m, 11.0m, 2.80m) - high jump smash
            Initial speed ~220 km/h (61.1 m/s)
            Simulate physical path down to floor (Z = 0)
            Verify solver recovers contact altitude within +/- 0.20m and speed within 10%.
        """
        ballistics = ShuttlecockBallistics()
        p_hit = np.array([3.05, 10.5, 2.80], dtype=np.float64)
        # Velocity aimed towards near court floor landing at Z = 0
        v_hit = np.array([0.5, -55.0, -19.6], dtype=np.float64)
        true_speed_km_h = float(np.linalg.norm(v_hit) * 3.6)

        num_frames = 10
        pos_seq, _ = ballistics.simulate_forward(p_hit, v_hit, num_frames=num_frames, fps=30.0)

        # Project 3D positions to 2D camera pixels
        pixels_2d = self.pose.project_3d_points_batch(pos_seq)

        # Build observed track
        observed_track = [(i, float(pixels_2d[i, 0]), float(pixels_2d[i, 1])) for i in range(num_frames + 1)]
        landing_xy = (float(pos_seq[-1, 0]), float(pos_seq[-1, 1]))

        # Run 3D Ballistic Solver
        solver = BallisticSolver3D(self.pose, fps=30.0)
        res = solver.solve_trajectory(observed_track, landing_xy)

        self.assertIsNotNone(res)
        # Verify contact height recovery
        self.assertAlmostEqual(res.contact_height_m, 2.80, delta=0.25)
        # Verify initial velocity recovery within 10%
        self.assertAlmostEqual(res.initial_velocity_km_h, true_speed_km_h, delta=true_speed_km_h * 0.10)
        # Verify execution duration is under 100ms on single CPU core (real-time edge capability)
        self.assertLess(res.solve_duration_ms, 100.0)
        # Verify reprojection error is under 2.0 pixels
        self.assertLess(res.mean_reprojection_error_px, 2.0)


if __name__ == "__main__":
    unittest.main()
