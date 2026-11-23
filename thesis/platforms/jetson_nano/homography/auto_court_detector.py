# -*- coding: utf-8 -*-
"""
Automated Badminton Court Corner and Line Detector
==================================================
Automatically extracts court boundaries and 4 primary corners from camera frames
using color thresholding, Hough Line transforms, spatial clustering, and
geometric perspective constraints. Computes and validates CourtHomography.

Zero emojis. Strict academic standards.
"""

import json
import math
import os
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
)
from thesis.platforms.jetson_nano.homography.homography_solver import (
    CourtHomography,
)


@dataclass
class CourtDetectorConfig:
    """Hyperparameters for automatic court line detection."""
    # Color thresholding
    min_white_gray: int = 150
    max_white_saturation: int = 80
    
    # Canny edge detector
    canny_low: int = 50
    canny_high: int = 150
    
    # Hough line transform
    hough_rho: float = 1.0
    hough_theta: float = np.pi / 180.0
    hough_threshold: int = 50
    min_line_length: int = 50
    max_line_gap: int = 20
    
    # Orientation filtering (degrees)
    max_horizontal_angle: float = 20.0
    min_vertical_angle: float = 30.0
    max_vertical_angle: float = 88.0
    
    # Clustering tolerances
    horizontal_cluster_dist_px: float = 20.0
    vertical_cluster_dist_px: float = 30.0


def compute_line_intersection(
    l1: Tuple[float, float, float, float],
    l2: Tuple[float, float, float, float]
) -> Optional[Tuple[float, float]]:
    """
    Computes the 2D intersection point between two line segments (x1, y1, x2, y2).
    Returns (x, y) if lines intersect, or None if lines are parallel.
    """
    x1, y1, x2, y2 = l1
    x3, y3, x4, y4 = l2

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None

    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return float(px), float(py)


class AutoCourtDetector:
    """
    End-to-end automatic detector for badminton court lines and corners.
    Detects boundaries without manual user annotation.
    """

    def __init__(self, config: Optional[CourtDetectorConfig] = None):
        self.config = config or CourtDetectorConfig()

    def extract_line_mask(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract binary mask of high-contrast white/yellow court lines.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # White line mask (high intensity, low saturation)
        white_mask = (gray >= self.config.min_white_gray) & (hsv[:, :, 1] <= self.config.max_white_saturation)
        
        # Morphological opening to remove small noise artifacts
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        cleaned_mask = cv2.morphologyEx((white_mask * 255).astype(np.uint8), cv2.MORPH_OPEN, kernel)
        return cleaned_mask

    def detect_line_segments(
        self,
        frame: np.ndarray
    ) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
        """
        Extract line segments and classify into horizontal (transverse) and vertical (longitudinal).
        """
        mask = self.extract_line_mask(frame)
        edges = cv2.Canny(mask, self.config.canny_low, self.config.canny_high)

        raw_lines = cv2.HoughLinesP(
            edges,
            self.config.hough_rho,
            self.config.hough_theta,
            self.config.hough_threshold,
            minLineLength=self.config.min_line_length,
            maxLineGap=self.config.max_line_gap,
        )

        horizontal_segments: List[Tuple[int, int, int, int]] = []
        vertical_segments: List[Tuple[int, int, int, int]] = []

        if raw_lines is None:
            return horizontal_segments, vertical_segments

        for line in raw_lines:
            seg = line[0] if (len(line.shape) > 1 or hasattr(line[0], "__len__")) else line
            x1, y1, x2, y2 = int(seg[0]), int(seg[1]), int(seg[2]), int(seg[3])
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            angle = math.degrees(math.atan2(dy, dx))

            if angle <= self.config.max_horizontal_angle:
                horizontal_segments.append((x1, y1, x2, y2))
            elif self.config.min_vertical_angle <= angle <= self.config.max_vertical_angle:
                vertical_segments.append((x1, y1, x2, y2))

        return horizontal_segments, vertical_segments

    def cluster_vertical_lines(
        self,
        segments: List[Tuple[int, int, int, int]],
        eval_y: float
    ) -> List[Tuple[float, float, float, float]]:
        """
        Group longitudinal segments into distinct lines by projecting to bottom intercept eval_y.
        Returns fitted lines represented as (x1, y1, x2, y2).
        """
        if not segments:
            return []

        # Compute bottom intercept for each segment
        projected = []
        for x1, y1, x2, y2 in segments:
            dy = y2 - y1
            dx = x2 - x1
            if dy != 0:
                slope = dx / dy
                x_bottom = x1 + slope * (eval_y - y1)
            else:
                x_bottom = (x1 + x2) / 2.0
            projected.append((x1, y1, x2, y2, x_bottom))

        projected.sort(key=lambda s: s[4])

        # Cluster by bottom intercept proximity
        clusters: List[List[Tuple[int, int, int, int]]] = []
        for s in projected:
            seg = (s[0], s[1], s[2], s[3])
            x_b = s[4]
            if not clusters:
                clusters.append([seg])
            else:
                # Check mean x_bottom of last cluster
                last_cluster = clusters[-1]
                # Compare against segment's x_b
                if abs(x_b - projected[len([item for c in clusters[:-1] for item in c])][4]) < self.config.vertical_cluster_dist_px:
                    last_cluster.append(seg)
                else:
                    clusters.append([seg])

        # Fit single line equation for each cluster
        fitted_lines = []
        for c in clusters:
            pts = []
            for x1, y1, x2, y2 in c:
                pts.append([x1, y1])
                pts.append([x2, y2])
            pts = np.array(pts, dtype=np.float32)
            [vx, vy, x0, y0] = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
            vx, vy, x0, y0 = float(vx[0]), float(vy[0]), float(x0[0]), float(y0[0])

            # Generate endpoints spanning image height
            if abs(vy) > 1e-4:
                top_y = 0.0
                bot_y = eval_y
                top_x = x0 + (top_y - y0) * (vx / vy)
                bot_x = x0 + (bot_y - y0) * (vx / vy)
                fitted_lines.append((bot_x, bot_y, top_x, top_y))

        # Sort left to right by bottom x coordinate
        fitted_lines.sort(key=lambda l: l[0])
        return fitted_lines

    def cluster_horizontal_lines(
        self,
        segments: List[Tuple[int, int, int, int]],
        img_w: float
    ) -> List[Tuple[float, float, float, float]]:
        """
        Group transverse segments into distinct lines by mean Y coordinate.
        Returns fitted lines represented as (x1, y1, x2, y2).
        """
        if not segments:
            return []

        # Sort by average Y
        sorted_segs = sorted(segments, key=lambda s: (s[1] + s[3]) / 2.0)

        clusters: List[List[Tuple[int, int, int, int]]] = []
        for seg in sorted_segs:
            avg_y = (seg[1] + seg[3]) / 2.0
            if not clusters:
                clusters.append([seg])
            else:
                cluster_mean_y = sum((s[1] + s[3]) / 2.0 for s in clusters[-1]) / len(clusters[-1])
                if abs(avg_y - cluster_mean_y) < self.config.horizontal_cluster_dist_px:
                    clusters[-1].append(seg)
                else:
                    clusters.append([seg])

        # Fit horizontal lines spanning image width
        fitted_lines = []
        for c in clusters:
            pts = []
            for x1, y1, x2, y2 in c:
                pts.append([x1, y1])
                pts.append([x2, y2])
            pts = np.array(pts, dtype=np.float32)
            [vx, vy, x0, y0] = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
            vx, vy, x0, y0 = float(vx[0]), float(vy[0]), float(x0[0]), float(y0[0])

            if abs(vx) > 1e-4:
                left_x = 0.0
                right_x = img_w
                left_y = y0 + (left_x - x0) * (vy / vx)
                right_y = y0 + (right_x - x0) * (vy / vx)
                fitted_lines.append((left_x, left_y, right_x, right_y))

        # Sort top to bottom (far to near) by Y coordinate
        fitted_lines.sort(key=lambda l: (l[1] + l[3]) / 2.0)
        return fitted_lines

    def detect_court(
        self,
        frame: np.ndarray,
        court_type: str = "FULL_COURT_DOUBLES"
    ) -> Optional[CourtHomography]:
        """
        Detect the 4 primary court corners and return an initialized CourtHomography.
        
        Args:
            frame: BGR video frame.
            court_type: FULL_COURT_DOUBLES or NEAR_COURT_DOUBLES.
            
        Returns:
            CourtHomography if detection succeeded and passed geometric checks, else None.
        """
        h, w = frame.shape[:2]
        h_segs, v_segs = self.detect_line_segments(frame)

        if len(h_segs) < 2 or len(v_segs) < 2:
            return None

        h_lines = self.cluster_horizontal_lines(h_segs, float(w))
        v_lines = self.cluster_vertical_lines(v_segs, float(h))

        if len(h_lines) < 2 or len(v_lines) < 2:
            return None

        # Outermost vertical lines: Leftmost and Rightmost
        left_sideline = v_lines[0]
        right_sideline = v_lines[-1]

        # Outermost horizontal lines: Bottom (Near Baseline) and Top (Far Baseline / Net)
        near_baseline = h_lines[-1]
        far_baseline = h_lines[0]

        # Calculate 4 corner intersections
        near_left = compute_line_intersection(left_sideline, near_baseline)
        near_right = compute_line_intersection(right_sideline, near_baseline)
        far_right = compute_line_intersection(right_sideline, far_baseline)
        far_left = compute_line_intersection(left_sideline, far_baseline)

        if None in (near_left, near_right, far_right, far_left):
            return None

        corners = [near_left, near_right, far_right, far_left]

        # Geometry validity checks:
        # 1. Image boundary check
        margin = -50.0  # Allow slight extrapolation
        for u, v in corners:
            if u < margin or u > w - margin or v < margin or v > h - margin:
                return None

        # 2. Perspective convergence check (bottom width must be wider than top width)
        bottom_w = math.hypot(near_right[0] - near_left[0], near_right[1] - near_left[1])
        top_w = math.hypot(far_right[0] - far_left[0], far_right[1] - far_left[1])
        if bottom_w <= top_w * 0.90:  # In normal camera perspective, near baseline is wider
            return None

        try:
            homography = CourtHomography.from_four_corners(corners, court_type=court_type)
            homography.detected_image_points = {
                "NEAR_LEFT_DOUBLES_CORNER": near_left,
                "NEAR_RIGHT_DOUBLES_CORNER": near_right,
                "FAR_RIGHT_DOUBLES_CORNER": far_right,
                "FAR_LEFT_DOUBLES_CORNER": far_left,
            }
            return homography
        except Exception:
            return None
