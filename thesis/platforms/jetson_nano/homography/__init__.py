# -*- coding: utf-8 -*-
"""
Jetson Nano Smart Court Homography Package
==========================================
Provides standard BWF court geometry definitions, homography mapping,
metric landing position reconstruction, automated court boundary detection,
and online real-time landing judgment.

Zero emojis. Strict academic standards.
"""

from thesis.platforms.jetson_nano.homography.court_model import (
    COURT_LENGTH,
    COURT_WIDTH_DOUBLES,
    COURT_WIDTH_SINGLES,
    KEYPOINTS,
    NET_Y,
    SINGLES_LEFT_X,
    SINGLES_RIGHT_X,
    CourtBoundaries,
    get_court_boundaries,
)
from thesis.platforms.jetson_nano.homography.homography_solver import (
    CourtHomography,
)
from thesis.platforms.jetson_nano.homography.auto_court_detector import (
    AutoCourtDetector,
    CourtDetectorConfig,
)
from thesis.platforms.jetson_nano.homography.landing_judge import (
    LandingDecision,
    RealTimeLandingJudge,
)

__all__ = [
    "COURT_LENGTH",
    "COURT_WIDTH_DOUBLES",
    "COURT_WIDTH_SINGLES",
    "KEYPOINTS",
    "NET_Y",
    "SINGLES_LEFT_X",
    "SINGLES_RIGHT_X",
    "CourtBoundaries",
    "get_court_boundaries",
    "CourtHomography",
    "AutoCourtDetector",
    "CourtDetectorConfig",
    "LandingDecision",
    "RealTimeLandingJudge",
]
