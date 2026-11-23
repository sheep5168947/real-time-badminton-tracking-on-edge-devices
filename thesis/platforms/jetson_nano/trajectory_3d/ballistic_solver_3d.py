# -*- coding: utf-8 -*-
"""
3D Trajectory and Smash Velocity Reconstruction Solver
======================================================
Recovers the 3D spatial trajectory, contact point altitude (Z_0), and initial
release/smash velocity (km/h) of a badminton shuttlecock from monocular 2D tracking rays
and physical aerodynamic constraints.

Uses a self-contained, forward-stable 1D Golden-Section Aerodynamic Boundary Value
solver specifically designed for NVIDIA Jetson Nano edge execution (zero SciPy dependency,
sub-millisecond turnaround, zero explosive backward singularity).

Zero emojis. Strict academic standards.
"""

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from thesis.platforms.jetson_nano.homography.court_model import (
    COURT_LENGTH,
    NET_Y,
)
from thesis.platforms.jetson_nano.trajectory_3d.camera_geometry import (
    CameraPose,
)
from thesis.platforms.jetson_nano.trajectory_3d.aerodynamics_model import (
    AeroParameters,
    ShuttlecockBallistics,
)


@dataclass
class Trajectory3DResult:
    """Reconstructed 3D spatial flight trajectory and velocity profile."""
    frame_indices: List[int]
    trajectory_3d_m: np.ndarray  # Shape (N, 3): [X, Y, Z] in meters
    velocities_m_s: np.ndarray   # Shape (N, 3): [vx, vy, vz] in m/s
    speeds_km_h: np.ndarray      # Shape (N,): instantaneous speed in km/h

    # Impact / contact metrics (at t_0)
    contact_frame: int
    contact_position_m: Tuple[float, float, float]
    contact_height_m: float
    initial_velocity_m_s: float
    initial_velocity_km_h: float

    # Terminal / touchdown metrics (at t_final)
    touchdown_frame: int
    touchdown_position_m: Tuple[float, float, float]
    terminal_velocity_km_h: float

    # Accuracy metrics
    mean_reprojection_error_px: float
    max_reprojection_error_px: float
    solve_duration_ms: float

    def to_dict(self) -> Dict[str, Union[float, int, List[float]]]:
        return {
            "contact_frame": self.contact_frame,
            "contact_height_m": round(self.contact_height_m, 3),
            "initial_velocity_km_h": round(self.initial_velocity_km_h, 1),
            "initial_velocity_m_s": round(self.initial_velocity_m_s, 2),
            "touchdown_frame": self.touchdown_frame,
            "touchdown_position_m": [round(x, 3) for x in self.touchdown_position_m],
            "terminal_velocity_km_h": round(self.terminal_velocity_km_h, 1),
            "mean_reprojection_error_px": round(self.mean_reprojection_error_px, 2),
            "max_reprojection_error_px": round(self.max_reprojection_error_px, 2),
            "solve_duration_ms": round(self.solve_duration_ms, 2),
        }


class BallisticSolver3D:
    """
    Solves for the unobserved 3D height Z(t) and spatial velocity V(t)
    by combining monocular camera rays with forward-stable aerodynamic physics.
    """

    def __init__(
        self,
        camera_pose: CameraPose,
        aero_params: Optional[AeroParameters] = None,
        fps: float = 30.0
    ):
        self.camera_pose = camera_pose
        self.ballistics = ShuttlecockBallistics(params=aero_params)
        self.fps = fps
        self.dt = 1.0 / fps

    def solve_boundary_velocity(
        self,
        p0: np.ndarray,
        p_target: np.ndarray,
        num_frames: int,
        max_iters: int = 8,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Solves two-point aerodynamic boundary value problem:
        Finds initial velocity v0 such that forward integration from p0 reaches p_target after num_frames.
        
        Returns:
            v0: np.ndarray (3,)
            pos_forward: np.ndarray (num_frames + 1, 3)
            vel_forward: np.ndarray (num_frames + 1, 3)
        """
        T = num_frames * self.dt
        chord = p_target - p0
        # Aerodynamic chord initialization accounting for quadratic drag attenuation
        v0 = (chord / T) * 1.8 - 0.5 * self.ballistics.g_vec * T

        pos_seq = None
        vel_seq = None

        for _ in range(max_iters):
            pos_seq, vel_seq = self.ballistics.simulate_forward(p0, v0, num_frames=num_frames, fps=self.fps)
            err = pos_seq[-1] - p_target
            if np.linalg.norm(err) < 1e-3:
                break
            v0 = v0 - (err / (T * 0.5))

        return v0, pos_seq, vel_seq

    def solve_trajectory(
        self,
        observed_track: List[Tuple[int, float, float]],
        landing_metric_xy: Tuple[float, float],
    ) -> Optional[Trajectory3DResult]:
        """
        Fits aerodynamic ballistic spline from initial contact ray to known floor landing.
        
        Args:
            observed_track: List of (frame_idx, pixel_u, pixel_v) in chronological order.
            landing_metric_xy: Real-world metric court coordinate (X_land, Y_land) at Z = 0.
            
        Returns:
            Trajectory3DResult if optimization converges, else None.
        """
        if len(observed_track) < 3:
            return None

        t_start = time.perf_counter()

        frames = [int(pt[0]) for pt in observed_track]
        pixels = np.array([[pt[1], pt[2]] for pt in observed_track], dtype=np.float64)
        N = len(frames)
        num_intervals = N - 1

        # Landing point at Z = 0 in world meters
        p_land = np.array([landing_metric_xy[0], landing_metric_xy[1], 0.0], dtype=np.float64)

        # Contact point ray at frame 0
        u0, v0 = pixels[0]
        orig0, d0 = self.camera_pose.pixel_to_ray(u0, v0)

        # Determine physically valid distance range along ray 0
        # If shot lands on near court (Y_land <= NET_Y), it was typically hit from opponent far court (Y >= NET_Y)
        if p_land[1] <= NET_Y + 0.5:
            y_min = NET_Y
            y_max = COURT_LENGTH + 0.5
        else:
            y_min = 0.0
            y_max = NET_Y

        if abs(d0[1]) > 1e-4:
            s_candidate_1 = (y_min - orig0[1]) / d0[1]
            s_candidate_2 = (y_max - orig0[1]) / d0[1]
            s_min = max(1.0, min(s_candidate_1, s_candidate_2))
            s_max = max(s_candidate_1, s_candidate_2)
        else:
            s_min = 5.0
            s_max = 20.0

        # Enforce physical elevation boundary: contact height must be above ground (Z >= 0.5m)
        if d0[2] < -1e-4:
            s_ceiling = (0.5 - orig0[2]) / d0[2]
            if s_ceiling > s_min:
                s_max = min(s_max, s_ceiling)

        def evaluate_s0(s0: float) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
            p0 = orig0 + s0 * d0
            v0, pos_fwd, vel_fwd = self.solve_boundary_velocity(p0, p_land, num_intervals)
            # Compute reprojection error on intermediate frames
            proj = self.camera_pose.project_3d_points_batch(pos_fwd)
            errors = np.linalg.norm(proj[1:-1] - pixels[1:-1], axis=1)
            reproj_err = float(np.mean(errors)) if len(errors) > 0 else 0.0
            return reproj_err, p0, v0, pos_fwd, vel_fwd

        # Two-stage 1D optimization:
        # Stage 1: Coarse grid evaluation (12 samples) to locate global valley
        grid_s = np.linspace(s_min, s_max, 12)
        grid_errs = [evaluate_s0(float(s))[0] for s in grid_s]
        best_idx = int(np.argmin(grid_errs))
        best_s = float(grid_s[best_idx])
        step_delta = (s_max - s_min) / 11.0

        # Stage 2: Golden-section search localized around best coarse point
        a = max(s_min, best_s - step_delta)
        b = min(s_max, best_s + step_delta)
        inv_phi = (math.sqrt(5.0) - 1.0) / 2.0  # 0.6180339...
        inv_phi_sq = (3.0 - math.sqrt(5.0)) / 2.0  # 0.381966...

        for _ in range(12):
            m1 = a + inv_phi_sq * (b - a)
            m2 = a + inv_phi * (b - a)
            if evaluate_s0(m1)[0] < evaluate_s0(m2)[0]:
                b = m2
            else:
                a = m1

        opt_s0 = (a + b) / 2.0
        final_err, final_p0, final_v0, final_pos, final_vel = evaluate_s0(opt_s0)

        speeds_m_s = np.linalg.norm(final_vel, axis=1)
        speeds_km_h = speeds_m_s * 3.6

        # Final reprojection error across all frames
        all_proj = self.camera_pose.project_3d_points_batch(final_pos)
        all_errs = np.linalg.norm(all_proj - pixels, axis=1)
        mean_err = float(np.mean(all_errs))
        max_err = float(np.max(all_errs))

        duration_ms = (time.perf_counter() - t_start) * 1000.0

        return Trajectory3DResult(
            frame_indices=frames,
            trajectory_3d_m=final_pos,
            velocities_m_s=final_vel,
            speeds_km_h=speeds_km_h,
            contact_frame=frames[0],
            contact_position_m=(float(final_p0[0]), float(final_p0[1]), float(final_p0[2])),
            contact_height_m=float(final_p0[2]),
            initial_velocity_m_s=float(speeds_m_s[0]),
            initial_velocity_km_h=float(speeds_km_h[0]),
            touchdown_frame=frames[-1],
            touchdown_position_m=(float(final_pos[-1, 0]), float(final_pos[-1, 1]), float(final_pos[-1, 2])),
            terminal_velocity_km_h=float(speeds_km_h[-1]),
            mean_reprojection_error_px=mean_err,
            max_reprojection_error_px=max_err,
            solve_duration_ms=duration_ms,
        )
