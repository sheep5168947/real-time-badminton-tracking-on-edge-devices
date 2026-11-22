# -*- coding: utf-8 -*-
"""
Monocular Camera Geometry and 3D Ray Casting
============================================
Establishes the pinhole camera projection model, estimates camera intrinsics (K),
computes 6-DOF camera pose (R, t) relative to the BWF badminton court coordinate frame,
and provides sub-millimeter 3D ray back-projection for monocular tracking.

Zero emojis. Strict academic standards.
"""

import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import cv2

from thesis.platforms.jetson_nano.homography.court_model import (
    COURT_LENGTH,
    COURT_WIDTH_DOUBLES,
    COURT_WIDTH_SINGLES,
    KEYPOINTS,
    NET_Y,
    NET_HEIGHT_POSTS,
)


# Official 3D metric coordinates for BWF court landmarks (X, Y, Z in meters)
# Z = 0 is court surface; Z > 0 is elevation above court floor
KEYPOINTS_3D: Dict[str, Tuple[float, float, float]] = {
    "NEAR_LEFT_DOUBLES_CORNER": (0.0, 0.0, 0.0),
    "NEAR_RIGHT_DOUBLES_CORNER": (COURT_WIDTH_DOUBLES, 0.0, 0.0),
    "FAR_RIGHT_DOUBLES_CORNER": (COURT_WIDTH_DOUBLES, COURT_LENGTH, 0.0),
    "FAR_LEFT_DOUBLES_CORNER": (0.0, COURT_LENGTH, 0.0),
    "NEAR_LEFT_SINGLES_CORNER": (0.46, 0.0, 0.0),
    "NEAR_RIGHT_SINGLES_CORNER": (5.64, 0.0, 0.0),
    "FAR_RIGHT_SINGLES_CORNER": (5.64, COURT_LENGTH, 0.0),
    "FAR_LEFT_SINGLES_CORNER": (0.46, COURT_LENGTH, 0.0),
    "NET_LEFT_POST": (0.0, NET_Y, NET_HEIGHT_POSTS),
    "NET_RIGHT_POST": (COURT_WIDTH_DOUBLES, NET_Y, NET_HEIGHT_POSTS),
    "NET_CENTER_TOP": (COURT_WIDTH_DOUBLES / 2.0, NET_Y, 1.524),
}


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsic parameters."""
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0

    @property
    def K(self) -> np.ndarray:
        """3x3 Camera Calibration Matrix."""
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

    @property
    def dist_coeffs(self) -> np.ndarray:
        """OpenCV distortion vector [k1, k2, p1, p2]."""
        return np.array([self.k1, self.k2, self.p1, self.p2], dtype=np.float64)

    @classmethod
    def from_fov(cls, width: int, height: int, fov_horizontal_deg: float = 65.0) -> "CameraIntrinsics":
        """
        Estimate intrinsics from image resolution and manufacturer nominal horizontal FOV.
        """
        cx = width / 2.0
        cy = height / 2.0
        fx = cx / math.tan(math.radians(fov_horizontal_deg / 2.0))
        fy = fx  # Square pixels assumption
        return cls(fx=fx, fy=fy, cx=cx, cy=cy)


class CameraPose:
    """
    6-DOF Camera Extrinsics (Rotation and Translation) in Court World Frame.
    World Frame:
        Origin: Near-Left Doubles Baseline Corner (0, 0, 0).
        X: Width (0.0 to 6.10 m).
        Y: Length (0.0 to 13.40 m).
        Z: Height above ground (meters, up).
    """

    def __init__(self, R: np.ndarray, t: np.ndarray, intrinsics: CameraIntrinsics):
        self.R = np.asarray(R, dtype=np.float64).reshape(3, 3)
        self.t = np.asarray(t, dtype=np.float64).reshape(3, 1)
        self.intrinsics = intrinsics

        # Camera optical center in world coordinates: C = -R^T * t
        self.optical_center = (-self.R.T @ self.t).flatten()
        self.altitude_m = float(self.optical_center[2])

        # Precompute inverted matrices for microsecond ray casting
        ret, k_inv = cv2.invert(intrinsics.K, flags=cv2.DECOMP_LU)
        self.K_inv = k_inv if ret != 0.0 else np.linalg.inv(intrinsics.K)
        self.R_inv = self.R.T

    def project_3d_to_pixel(self, X: float, Y: float, Z: float) -> Tuple[float, float]:
        """
        Project world 3D coordinate (X, Y, Z in meters) to image pixel coordinate (u, v).
        """
        P_world = np.array([[X], [Y], [Z]], dtype=np.float64)
        P_cam = self.R @ P_world + self.t
        if P_cam[2, 0] <= 0.0:
            raise ValueError(f"Point ({X}, {Y}, {Z}) is behind the camera optical plane.")

        p_norm = P_cam[:2] / P_cam[2, 0]
        u = float(self.intrinsics.fx * p_norm[0, 0] + self.intrinsics.cx)
        v = float(self.intrinsics.fy * p_norm[1, 0] + self.intrinsics.cy)
        return u, v

    def project_3d_points_batch(self, points_3d: np.ndarray) -> np.ndarray:
        """
        Batch projection of N world points (N, 3) to 2D image pixels (N, 2).
        """
        pts = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
        rvec, _ = cv2.Rodrigues(self.R)
        projected, _ = cv2.projectPoints(
            pts, rvec, self.t, self.intrinsics.K, self.intrinsics.dist_coeffs
        )
        return projected.reshape(-1, 2)

    def pixel_to_ray(self, u: float, v: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Cast a 3D line ray in world space corresponding to image pixel (u, v).
        
        Returns:
            ray_origin: np.ndarray of shape (3,) - Camera optical center C.
            ray_direction: np.ndarray of shape (3,) - Unit direction vector d.
        """
        p_homo = np.array([u, v, 1.0], dtype=np.float64)
        # Normalized camera coordinates
        d_cam = self.K_inv @ p_homo
        # Rotate into world coordinates
        d_world = self.R_inv @ d_cam
        unit_d = d_world / np.linalg.norm(d_world)
        return self.optical_center.copy(), unit_d.flatten()

    def ray_plane_intersection(self, u: float, v: float, plane_z: float = 0.0) -> Tuple[float, float, float]:
        """
        Find intersection of the pixel ray with a horizontal plane at height Z = plane_z.
        """
        origin, d = self.pixel_to_ray(u, v)
        if abs(d[2]) < 1e-6:
            raise ValueError("Ray is parallel to the horizontal plane.")
        scale = (plane_z - origin[2]) / d[2]
        if scale <= 0:
            raise ValueError("Intersection is behind the camera.")
        pt = origin + scale * d
        return float(pt[0]), float(pt[1]), float(pt[2])

    def to_dict(self) -> Dict[str, Union[float, List[List[float]]]]:
        return {
            "rotation_matrix": self.R.tolist(),
            "translation_vector": self.t.flatten().tolist(),
            "optical_center": self.optical_center.tolist(),
            "camera_altitude_m": round(self.altitude_m, 3),
            "fx": self.intrinsics.fx,
            "fy": self.intrinsics.fy,
            "cx": self.intrinsics.cx,
            "cy": self.intrinsics.cy,
        }


def solve_camera_pose_from_landmarks(
    landmark_pixels: Dict[str, Tuple[float, float]],
    intrinsics: CameraIntrinsics,
    use_ransac: bool = False,
) -> CameraPose:
    """
    Computes 6-DOF camera pose relative to court world frame using Perspective-n-Point (PnP).
    Requires at least 4 known court landmarks with known 3D locations in KEYPOINTS_3D.
    """
    object_points = []
    image_points = []

    for name, pixel in landmark_pixels.items():
        if name in KEYPOINTS_3D:
            object_points.append(KEYPOINTS_3D[name])
            image_points.append(pixel)

    if len(object_points) < 4:
        raise ValueError(f"At least 4 known landmarks required for PnP, found {len(object_points)}.")

    obj_pts = np.array(object_points, dtype=np.float64).reshape(-1, 1, 3)
    img_pts = np.array(image_points, dtype=np.float64).reshape(-1, 1, 2)

    if use_ransac:
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_pts, img_pts, intrinsics.K, intrinsics.dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )
    else:
        # Fallback to SOLVEPNP_ITERATIVE on Jetson Nano OpenCV 4.1 where IPPE is unavailable
        pnp_flag = getattr(cv2, "SOLVEPNP_IPPE", cv2.SOLVEPNP_ITERATIVE)
        success, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts, intrinsics.K, intrinsics.dist_coeffs, flags=pnp_flag
        )

    if not success:
        raise RuntimeError("PnP solver failed to converge.")

    R, _ = cv2.Rodrigues(rvec)
    return CameraPose(R=R, t=tvec, intrinsics=intrinsics)


def solve_pose_from_four_corners(
    corners: List[Tuple[float, float]],
    intrinsics: CameraIntrinsics,
) -> CameraPose:
    """
    Convenience solver for canonical 4 corners:
        [Near-Left, Near-Right, Far-Right, Far-Left]
    """
    if len(corners) != 4:
        raise ValueError(f"Exactly 4 corners required, provided {len(corners)}")

    landmarks = {
        "NEAR_LEFT_DOUBLES_CORNER": corners[0],
        "NEAR_RIGHT_DOUBLES_CORNER": corners[1],
        "FAR_RIGHT_DOUBLES_CORNER": corners[2],
        "FAR_LEFT_DOUBLES_CORNER": corners[3],
    }
    return solve_camera_pose_from_landmarks(landmarks, intrinsics)
