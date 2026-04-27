# -*- coding: utf-8 -*-
"""Lucas-Kanade sparse optical-flow estimator implementing :class:`TrajectoryEstimator`.

Tracks Shi-Tomasi corners between consecutive frames using
``cv2.calcOpticalFlowPyrLK`` with a forward-backward consistency check: each
point is tracked forward then back, and any pair with a round-trip error above
0.5 px is discarded before the affine fit.  This eliminates most false matches
that would otherwise corrupt the rotation estimate.  Tuned for accuracy over
speed (window 21×21, 3 pyramid levels, tight convergence).
"""

import cv2
import numpy as np

from src.logging.logger import Logger
from src.trajectory.estimator import TrajectoryEstimator

_log = Logger("vidtracker.trajectory.lucas_kanade")


class LucasKanadeFlowEstimator(TrajectoryEstimator):
    """Lucas-Kanade sparse optical-flow implementation of :class:`TrajectoryEstimator`."""

    def __init__(self, max_corners: int = 500, quality_level: float = 0.3,
                 min_distance: int = 15, block_size: int = 7):
        """Initialise the Lucas-Kanade optical-flow estimator.

        Args:
            max_corners: Maximum number of Shi-Tomasi corners to detect per frame.
            quality_level: Minimum accepted quality ratio relative to the strongest corner.
            min_distance: Minimum pixel distance between detected corners.
            block_size: Neighbourhood size used when computing corner response.

        """
        self._max_corners: int = max_corners
        self._quality_level: float = quality_level
        self._min_distance: int = min_distance
        self._block_size: int = block_size
        self._win_size: tuple[int, int] = (21, 21)
        self._max_level: int = 3
        self._criteria: tuple[int, int, float] = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 0.01
        )
        self._call_count: int = 0

    def track(self, gray: np.ndarray, prev_gray: np.ndarray,
              prev_pts: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Track points from *prev_gray* into *gray* using Lucas-Kanade.

        Args:
            gray: Current grayscale frame.
            prev_gray: Previous grayscale frame.
            prev_pts: Points to track of shape ``(N, 1, 2)``; re-detected from
                *prev_gray* when ``None``.

        Returns:
            Tuple ``(prev_pts, next_pts)`` of matched points, each ``(N, 1, 2)``.
            Both arrays are empty when no features are found or tracked.

        """
        if prev_pts is None:
            prev_pts = cv2.goodFeaturesToTrack(
                prev_gray, self._max_corners, self._quality_level, self._min_distance,
                None, None, self._block_size,
            )
        if prev_pts is None:
            _log.debug("No features detected in previous frame.")
            empty = np.empty((0, 1, 2), dtype=np.float32)
            return empty, empty

        next_pts, status_fwd, _ = cv2.calcOpticalFlowPyrLK(  # type: ignore[call-overload]
            prev_gray, gray, prev_pts, None, None, None,
            self._win_size, self._max_level, self._criteria,
        )
        if next_pts is None or status_fwd is None:
            empty = np.empty((0, 1, 2), dtype=np.float32)
            return empty, empty

        # Backward pass: track the same points back to the previous frame.
        # Points with a round-trip error > 1 px are unreliable and dropped.
        back_pts, status_bwd, _ = cv2.calcOpticalFlowPyrLK(  # type: ignore[call-overload]
            gray, prev_gray, next_pts, None, None, None,
            self._win_size, self._max_level, self._criteria,
        )
        roundtrip_err = np.linalg.norm(
            (prev_pts - back_pts).reshape(-1, 2), axis=1
        )
        mask = (
            (status_fwd.flatten() == 1)
            & (status_bwd.flatten() == 1)
            & (roundtrip_err < 0.5)
        )
        self._call_count += 1
        if self._call_count % 100 == 0:
            _log.debug(
                "LK [frame %d]: %d / %d points (fb-consistent).",
                self._call_count, int(mask.sum()), len(prev_pts),
            )
        return prev_pts[mask], next_pts[mask]

    def estimate(self, frame: np.ndarray, prev_frame: np.ndarray) -> np.ndarray:
        """Estimate per-feature displacements between two consecutive BGR frames.

        Args:
            frame: Current BGR frame.
            prev_frame: Previous BGR frame.

        Returns:
            Float32 array of shape ``(N, 2)`` with (dx, dy) displacement per tracked point.
            Returns an empty array when no features are detected.

        """
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        good_prev, good_next = self.track(gray, prev_gray)
        return (good_next - good_prev).reshape(-1, 2)


