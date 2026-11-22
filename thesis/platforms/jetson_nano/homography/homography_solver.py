# -*- coding: utf-8 -*-
"""
Court Homography Matrix Solver and Metric Landing Judgment
==========================================================
Computes projective homography between 2D camera pixel coordinates (u, v)
and real-world 2D metric court coordinates (X, Y in meters) on the Z=0 plane.
Provides sub-centimeter landing position reconstruction and official BWF
in/out boundary classification.

Strict academic precision. Zero emojis.
"""

import json
import math
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import cv2

from thesis.platforms.jetson_nano.homography.court_model import (
    COURT_LENGTH,
    COURT_WIDTH_DOUBLES,
    COURT_WIDTH_SINGLES,
    KEYPOINTS,
    NET_Y,
    SINGLES_LEFT_X,
    SINGLES_RIGHT_X,
    get_court_boundaries,
)


class CourtHomography:
    """
    Projective Homography Transformer for 2D Court Plane (Z=0).
    Maps image pixel coordinates (u, v) to metric court coordinates (X, Y in meters)
    and vice versa using an 8-DOF planar homography matrix H.
    """

    def __init__(self, H: np.ndarray):
        """
        Initialize with a 3x3 homography matrix mapping image pixels to court meters:
            [X', Y', W']^T = H * [u, v, 1]^T
            X = X' / W', Y = Y' / W'
        """
        if H.shape != (3, 3):
            raise ValueError(f"Homography matrix must be 3x3, got {H.shape}")
        self.H = np.asarray(H, dtype=np.float64)

        ret, inv_matrix = cv2.invert(self.H, flags=cv2.DECOMP_LU)
        if ret == 0.0 or abs(ret) < 1e-12 or np.all(np.isnan(inv_matrix)):
            raise ValueError("Homography matrix is singular and cannot be inverted.")
        self.H_inv = inv_matrix.astype(np.float64)

    @classmethod
    def from_point_correspondences(
        cls,
        image_points: Union[List[Tuple[float, float]], np.ndarray],
        court_points: Union[List[Tuple[float, float]], np.ndarray],
        method: int = 0,
        ransac_reproj_threshold: float = 3.0,
    ) -> "CourtHomography":
        """
        Compute homography matrix from paired 2D coordinates.
        Requires at least 4 corresponding point pairs.
        
        Args:
            image_points: List of (u, v) pixel coordinates in camera view.
            court_points: List of (X, Y) metric coordinates on court plane in meters.
            method: cv2.findHomography method flag (0 for standard least squares,
                    cv2.RANSAC for robust estimation with outliers).
            ransac_reproj_threshold: Maximum allowed reprojection error for RANSAC.
        """
        pts_img = np.asarray(image_points, dtype=np.float32).reshape(-1, 1, 2)
        pts_court = np.asarray(court_points, dtype=np.float32).reshape(-1, 1, 2)

        if len(pts_img) < 4:
            raise ValueError(f"At least 4 point pairs are required, provided {len(pts_img)}")

        H, mask = cv2.findHomography(pts_img, pts_court, method, ransac_reproj_threshold)
        if H is None:
            raise RuntimeError("Failed to compute homography from given point correspondences.")

        return cls(H)

    @classmethod
    def from_four_corners(
        cls,
        image_corners: List[Tuple[float, float]],
        court_type: str = "FULL_COURT_DOUBLES",
    ) -> "CourtHomography":
        """
        Convenience factory to compute homography from 4 canonical corners:
        Order must be:
            [Near-Left, Near-Right, Far-Right, Far-Left]
        
        Supported court_type:
            - FULL_COURT_DOUBLES: (0,0), (6.10,0), (6.10,13.40), (0,13.40)
            - FULL_COURT_SINGLES: (0.46,0), (5.64,0), (5.64,13.40), (0.46,13.40)
            - NEAR_COURT_DOUBLES: (0,0), (6.10,0), (6.10,6.70), (0,6.70)
        """
        if len(image_corners) != 4:
            raise ValueError("Exactly 4 corner image points required: [NL, NR, FR, FL]")

        if court_type == "FULL_COURT_DOUBLES":
            court_pts = [
                KEYPOINTS["NEAR_LEFT_DOUBLES_CORNER"],
                KEYPOINTS["NEAR_RIGHT_DOUBLES_CORNER"],
                KEYPOINTS["FAR_RIGHT_DOUBLES_CORNER"],
                KEYPOINTS["FAR_LEFT_DOUBLES_CORNER"],
            ]
        elif court_type == "FULL_COURT_SINGLES":
            court_pts = [
                KEYPOINTS["NEAR_LEFT_SINGLES_CORNER"],
                KEYPOINTS["NEAR_RIGHT_SINGLES_CORNER"],
                KEYPOINTS["FAR_RIGHT_SINGLES_CORNER"],
                KEYPOINTS["FAR_LEFT_SINGLES_CORNER"],
            ]
        elif court_type == "NEAR_COURT_DOUBLES":
            court_pts = [
                KEYPOINTS["NEAR_LEFT_DOUBLES_CORNER"],
                KEYPOINTS["NEAR_RIGHT_DOUBLES_CORNER"],
                KEYPOINTS["NET_RIGHT_POST"],
                KEYPOINTS["NET_LEFT_POST"],
            ]
        else:
            raise ValueError(f"Unsupported court_type: {court_type}")

        return cls.from_point_correspondences(image_corners, court_pts)

    def pixel_to_court(self, u: float, v: float) -> Tuple[float, float]:
        """
        Transform a single pixel coordinate (u, v) to metric court coordinates (X, Y) in meters.
        """
        pt = np.array([u, v, 1.0], dtype=np.float64)
        proj = self.H @ pt
        if np.isclose(proj[2], 0.0):
            raise ZeroDivisionError("Projective scale factor W is zero.")
        return float(proj[0] / proj[2]), float(proj[1] / proj[2])

    def court_to_pixel(self, x: float, y: float) -> Tuple[float, float]:
        """
        Transform a single metric court coordinate (X, Y) in meters to image pixel coordinate (u, v).
        """
        pt = np.array([x, y, 1.0], dtype=np.float64)
        proj = self.H_inv @ pt
        if np.isclose(proj[2], 0.0):
            raise ZeroDivisionError("Projective scale factor W is zero.")
        return float(proj[0] / proj[2]), float(proj[1] / proj[2])

    def pixels_to_court_batch(self, points: np.ndarray) -> np.ndarray:
        """
        Vectorized transformation of multiple (u, v) pixel points to court meters.
        points shape: (N, 2)
        returns shape: (N, 2)
        """
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, self.H)
        return transformed.reshape(-1, 2)

    def court_to_pixels_batch(self, points: np.ndarray) -> np.ndarray:
        """
        Vectorized transformation of multiple (X, Y) court meter points to image pixels.
        points shape: (N, 2)
        returns shape: (N, 2)
        """
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, self.H_inv)
        return transformed.reshape(-1, 2)

    def judge_landing(
        self,
        x_m: float,
        y_m: float,
        is_singles: bool = True,
        near_court_only: bool = False,
    ) -> Dict[str, Union[str, float, bool]]:
        """
        Evaluate landing point against official BWF court boundary specifications.
        
        According to BWF rules, all boundary lines form part of the court area.
        A landing point on the boundary line is considered IN.
        
        Args:
            x_m: Metric X coordinate in meters (0 to 6.10).
            y_m: Metric Y coordinate in meters (0 to 13.40).
            is_singles: True for singles court, False for doubles court.
            near_court_only: If True, evaluates only near half (Y <= 6.70).
            
        Returns:
            Dictionary containing:
                decision: 'IN' or 'OUT'
                margin_cm: Distance in centimeters to the nearest boundary line.
                           Positive if IN (margin to nearest outer edge),
                           Negative if OUT (distance beyond boundary).
                nearest_line: Name of the closest boundary line (e.g. 'NEAR_BASELINE', 'LEFT_SIDELINE').
                court_x: Metric X coordinate in meters.
                court_y: Metric Y coordinate in meters.
        """
        bounds = get_court_boundaries(is_singles=is_singles, near_court_only=near_court_only)

        # Distances to the 4 bounding edges (positive inside, negative outside)
        dist_left = x_m - bounds.x_min
        dist_right = bounds.x_max - x_m
        dist_near = y_m - bounds.y_min
        dist_far = bounds.y_max - y_m

        is_in = (dist_left >= 0.0) and (dist_right >= 0.0) and (dist_near >= 0.0) and (dist_far >= 0.0)

        lines_info = [
            ("LEFT_SIDELINE", dist_left),
            ("RIGHT_SIDELINE", dist_right),
            ("NEAR_BASELINE", dist_near),
            ("FAR_BASELINE" if not near_court_only else "NET_LINE", dist_far),
        ]

        if is_in:
            # When IN, margin is the distance to the nearest boundary edge (safety margin)
            nearest_name, min_dist = min(lines_info, key=lambda item: item[1])
            margin_cm = round(min_dist * 100.0, 2)
            decision = "IN"
        else:
            # When OUT, margin is the negative distance outside the violated edge
            # If multiple edges are violated (e.g. corner out), compute Euclidean distance to corner
            out_x = max(0.0, bounds.x_min - x_m) if x_m < bounds.x_min else max(0.0, x_m - bounds.x_max)
            out_y = max(0.0, bounds.y_min - y_m) if y_m < bounds.y_min else max(0.0, y_m - bounds.y_max)
            out_dist = math.hypot(out_x, out_y)
            margin_cm = -round(out_dist * 100.0, 2)
            decision = "OUT"

            # Nearest line determination
            nearest_name, _ = min(lines_info, key=lambda item: abs(item[1]))

        return {
            "decision": decision,
            "margin_cm": margin_cm,
            "nearest_line": nearest_name,
            "court_x": round(float(x_m), 4),
            "court_y": round(float(y_m), 4),
            "is_singles": is_singles,
        }

    def judge_pixel_landing(
        self,
        u: float,
        v: float,
        is_singles: bool = True,
        near_court_only: bool = False,
    ) -> Dict[str, Union[str, float, bool]]:
        """
        Convenience method to judge landing directly from image pixel coordinates (u, v).
        """
        x_m, y_m = self.pixel_to_court(u, v)
        result = self.judge_landing(x_m, y_m, is_singles=is_singles, near_court_only=near_court_only)
        result["pixel_u"] = round(float(u), 2)
        result["pixel_v"] = round(float(v), 2)
        return result

    def save_calibration(self, filepath: str) -> None:
        """
        Save homography matrix to JSON configuration file.
        """
        data = {
            "homography_matrix": self.H.tolist(),
            "court_length": COURT_LENGTH,
            "court_width_doubles": COURT_WIDTH_DOUBLES,
            "court_width_singles": COURT_WIDTH_SINGLES,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load_calibration(cls, filepath: str) -> "CourtHomography":
        """
        Load homography matrix from JSON configuration file.
        """
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        H = np.array(data["homography_matrix"], dtype=np.float64)
        return cls(H)
