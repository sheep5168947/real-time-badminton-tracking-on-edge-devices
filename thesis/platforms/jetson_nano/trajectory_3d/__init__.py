# -*- coding: utf-8 -*-
"""
Jetson Nano Monocular 3D Trajectory & Aerodynamic Velocity Solver
=================================================================
Provides camera calibration pose estimation, aerodynamic ballistic integration,
and 3D smash velocity reconstruction from monocular tracking.

Zero emojis. Strict academic standards.
"""

from thesis.platforms.jetson_nano.trajectory_3d.camera_geometry import (
    KEYPOINTS_3D,
    CameraIntrinsics,
    CameraPose,
    solve_camera_pose_from_landmarks,
    solve_pose_from_four_corners,
)
from thesis.platforms.jetson_nano.trajectory_3d.aerodynamics_model import (
    AeroParameters,
    ShuttlecockBallistics,
)
from thesis.platforms.jetson_nano.trajectory_3d.ballistic_solver_3d import (
    BallisticSolver3D,
    Trajectory3DResult,
)

__all__ = [
    "KEYPOINTS_3D",
    "CameraIntrinsics",
    "CameraPose",
    "solve_camera_pose_from_landmarks",
    "solve_pose_from_four_corners",
    "AeroParameters",
    "ShuttlecockBallistics",
    "BallisticSolver3D",
    "Trajectory3DResult",
]
