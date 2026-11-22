# -*- coding: utf-8 -*-
"""
BWF Standard Badminton Court Geometry Model
===========================================
Defines the official dimensions, lines, keypoints, and spatial coordinate system
stipulated by the Badminton World Federation (BWF).

Coordinate System:
- Origin (0, 0) is at the Near-Left Doubles Baseline Corner.
- X axis (Width): 0.0 m (Left) to 6.10 m (Right).
- Y axis (Length): 0.0 m (Near Baseline) to 13.40 m (Far Baseline).
- Net is at Y = 6.70 m.

Strict academic precision. Zero emojis.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

# Official BWF Specifications (Metric in meters)
COURT_LENGTH = 13.40
COURT_WIDTH_DOUBLES = 6.10
COURT_WIDTH_SINGLES = 5.18
ALLEY_WIDTH = 0.46  # (6.10 - 5.18) / 2
SINGLES_LEFT_X = 0.46
SINGLES_RIGHT_X = 5.64

NET_Y = 6.70
SHORT_SERVICE_DIST_FROM_NET = 1.98
NEAR_SHORT_SERVICE_Y = NET_Y - SHORT_SERVICE_DIST_FROM_NET  # 4.72 m
FAR_SHORT_SERVICE_Y = NET_Y + SHORT_SERVICE_DIST_FROM_NET   # 8.68 m

DOUBLES_LONG_SERVICE_OFFSET = 0.76
NEAR_DOUBLES_LONG_SERVICE_Y = DOUBLES_LONG_SERVICE_OFFSET        # 0.76 m
FAR_DOUBLES_LONG_SERVICE_Y = COURT_LENGTH - DOUBLES_LONG_SERVICE_OFFSET  # 12.64 m

NET_HEIGHT_POSTS = 1.55
NET_HEIGHT_CENTER = 1.524
LINE_WIDTH = 0.04  # 40 mm standard white/yellow line width

# Key Standard Reference Points (X, Y) in meters
KEYPOINTS: Dict[str, Tuple[float, float]] = {
    # Near Court (Player's side, Y = 0 to 6.70)
    "NEAR_LEFT_DOUBLES_CORNER": (0.0, 0.0),
    "NEAR_RIGHT_DOUBLES_CORNER": (6.10, 0.0),
    "NEAR_LEFT_SINGLES_CORNER": (SINGLES_LEFT_X, 0.0),
    "NEAR_RIGHT_SINGLES_CORNER": (SINGLES_RIGHT_X, 0.0),
    "NEAR_CENTER_LINE_BASELINE": (3.05, 0.0),
    "NEAR_SHORT_SERVICE_LEFT_DOUBLES": (0.0, NEAR_SHORT_SERVICE_Y),
    "NEAR_SHORT_SERVICE_RIGHT_DOUBLES": (6.10, NEAR_SHORT_SERVICE_Y),
    "NEAR_SHORT_SERVICE_LEFT_SINGLES": (SINGLES_LEFT_X, NEAR_SHORT_SERVICE_Y),
    "NEAR_SHORT_SERVICE_RIGHT_SINGLES": (SINGLES_RIGHT_X, NEAR_SHORT_SERVICE_Y),
    "NEAR_SHORT_SERVICE_CENTER": (3.05, NEAR_SHORT_SERVICE_Y),
    "NEAR_DOUBLES_LONG_SERVICE_LEFT": (0.0, NEAR_DOUBLES_LONG_SERVICE_Y),
    "NEAR_DOUBLES_LONG_SERVICE_RIGHT": (6.10, NEAR_DOUBLES_LONG_SERVICE_Y),

    # Net line (Y = 6.70)
    "NET_LEFT_POST": (0.0, NET_Y),
    "NET_RIGHT_POST": (6.10, NET_Y),
    "NET_CENTER": (3.05, NET_Y),

    # Far Court (Opponent's side, Y = 6.70 to 13.40)
    "FAR_SHORT_SERVICE_LEFT_DOUBLES": (0.0, FAR_SHORT_SERVICE_Y),
    "FAR_SHORT_SERVICE_RIGHT_DOUBLES": (6.10, FAR_SHORT_SERVICE_Y),
    "FAR_SHORT_SERVICE_CENTER": (3.05, FAR_SHORT_SERVICE_Y),
    "FAR_DOUBLES_LONG_SERVICE_LEFT": (0.0, FAR_DOUBLES_LONG_SERVICE_Y),
    "FAR_DOUBLES_LONG_SERVICE_RIGHT": (6.10, FAR_DOUBLES_LONG_SERVICE_Y),
    "FAR_LEFT_DOUBLES_CORNER": (0.0, COURT_LENGTH),
    "FAR_RIGHT_DOUBLES_CORNER": (6.10, COURT_LENGTH),
    "FAR_LEFT_SINGLES_CORNER": (SINGLES_LEFT_X, COURT_LENGTH),
    "FAR_RIGHT_SINGLES_CORNER": (SINGLES_RIGHT_X, COURT_LENGTH),
    "FAR_CENTER_LINE_BASELINE": (3.05, COURT_LENGTH),
}

@dataclass(frozen=True)
class CourtBoundaries:
    """Metric boundaries of the court."""
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    is_singles: bool = True

def get_court_boundaries(is_singles: bool = True, near_court_only: bool = False) -> CourtBoundaries:
    """
    Get bounding box in meters for in/out decision.
    If near_court_only is True, y_max is clamped to NET_Y (for camera on player side).
    """
    x_min = SINGLES_LEFT_X if is_singles else 0.0
    x_max = SINGLES_RIGHT_X if is_singles else COURT_WIDTH_DOUBLES
    y_min = 0.0
    y_max = NET_Y if near_court_only else COURT_LENGTH
    return CourtBoundaries(x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, is_singles=is_singles)
