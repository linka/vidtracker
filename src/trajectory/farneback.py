"""Dense Farneback optical-flow estimator implementing :class:`TrajectoryEstimator`.

Computes a per-pixel flow field with ``cv2.calcOpticalFlowFarneback``, then
samples it at Shi-Tomasi corner locations to produce sparse correspondences
compatible with :class:`~src.trajectory.camera_motion.CameraMotionEstimator`.
Tuned for speed over accuracy (2 pyramid levels, small window, 2 solver
iterations); flow vectors above ``max_flow_px`` are dropped as outliers before
the RANSAC affine fit handles the rest.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.logging.logger import Logger
from src.trajectory.estimator import TrajectoryEstimator

_log = Logger("vidtracker.trajectory.farneback")


class FarnebackFlowEstimator(TrajectoryEstimator):
    """Dense Gunnar-Farneback optical-flow implementation of :class:`TrajectoryEstimator`.

    Computes a per-pixel flow field with :func:`cv2.calcOpticalFlowFarneback`, then
    samples it at Shi-Tomasi corner locations to produce ``(prev_pts, next_pts)``
    correspondences that are drop-in compatible with :class:`CameraMotionEstimator`.
    """

    def __init__(
        self,
        pyr_scale: float = 0.5,
        levels: int = 2,
        winsize: int = 9,
        iterations: int = 2,
        poly_n: int = 5,
        poly_sigma: float = 1.2,
        max_corners: int = 200,
        quality_level: float = 0.3,
        min_distance: int = 7,
        block_size: int = 7,
        max_flow_px: float = 50.0,
    ):
        """Initialise the Farneback estimator.

        Args:
            pyr_scale: Scale factor between pyramid levels (0 < pyr_scale < 1).
                0.5 means each level is half the size of the previous.
            levels: Number of pyramid levels.
            winsize: Averaging window size; larger values make the flow smoother
                but less sensitive to fast local motion.
            iterations: Number of solver iterations per pyramid level.
            poly_n: Pixel neighbourhood size for polynomial expansion (5 or 7).
            poly_sigma: Standard deviation of the Gaussian used to smooth the
                polynomial expansion coefficients (1.1–1.5).
            max_corners: Maximum Shi-Tomasi corners sampled from the dense field.
            quality_level: Minimum corner quality relative to the strongest corner.
            min_distance: Minimum pixel spacing between sampled corners.
            block_size: Neighbourhood size for Shi-Tomasi corner response.
            max_flow_px: Flow vectors with magnitude above this threshold are
                discarded before returning correspondences (rough outlier guard;
                RANSAC inside :class:`CameraMotionEstimator` handles the rest).

        """
        self._pyr_scale = pyr_scale
        self._levels = levels
        self._winsize = winsize
        self._iterations = iterations
        self._poly_n = poly_n
        self._poly_sigma = poly_sigma
        self._max_corners = max_corners
        self._quality_level = quality_level
        self._min_distance = min_distance
        self._block_size = block_size
        self._max_flow_px = max_flow_px
        self._call_count: int = 0

    # ------------------------------------------------------------------
    # public interface
    # ------------------------------------------------------------------

    def track(
        self,
        gray: np.ndarray,
        prev_gray: np.ndarray,
        prev_pts: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute dense Farneback flow and return sparse point correspondences.

        The dense flow field is sampled at Shi-Tomasi corner locations (or at
        the supplied *prev_pts*) to produce ``(N, 1, 2)`` point arrays that can
        be passed directly to :func:`cv2.estimateAffinePartial2D`.

        Args:
            gray: Current grayscale frame.
            prev_gray: Previous grayscale frame.
            prev_pts: Points to sample of shape ``(N, 1, 2)``; re-detected from
                *prev_gray* via Shi-Tomasi when ``None``.

        Returns:
            Tuple ``(prev_pts, next_pts)`` of shape ``(M, 1, 2)`` each, after
            dropping vectors whose magnitude exceeds *max_flow_px*.
            Both arrays are empty when no features are found.

        """
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None,
            self._pyr_scale, self._levels, self._winsize,
            self._iterations, self._poly_n, self._poly_sigma, 0,
        )

        if prev_pts is None:
            prev_pts = cv2.goodFeaturesToTrack(
                prev_gray, self._max_corners, self._quality_level,
                self._min_distance, None, None, self._block_size,
            )
        if prev_pts is None:
            _log.debug("No features detected in previous frame.")
            empty = np.empty((0, 1, 2), dtype=np.float32)
            return empty, empty

        pts = prev_pts.reshape(-1, 2)
        h, w = flow.shape[:2]
        xi = np.clip(pts[:, 0].astype(np.int32), 0, w - 1)
        yi = np.clip(pts[:, 1].astype(np.int32), 0, h - 1)

        dx = flow[yi, xi, 0]
        dy = flow[yi, xi, 1]
        mag = np.hypot(dx, dy)
        valid = mag <= self._max_flow_px

        self._call_count += 1
        if self._call_count % 100 == 0:
            _log.debug(
                "Farneback [frame %d]: %d / %d points within %.0f px threshold.",
                self._call_count, int(valid.sum()), len(pts), self._max_flow_px,
            )

        next_pts = (pts + np.stack([dx, dy], axis=1)).astype(np.float32).reshape(-1, 1, 2)
        return prev_pts[valid], next_pts[valid]

    def estimate(self, frame: np.ndarray, prev_frame: np.ndarray) -> np.ndarray:
        """Compute the dense Farneback flow field between two BGR frames.

        Args:
            frame: Current BGR frame.
            prev_frame: Previous BGR frame.

        Returns:
            Float32 array of shape ``(H * W, 2)`` with ``(dx, dy)`` per pixel.

        """
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None,
            self._pyr_scale, self._levels, self._winsize,
            self._iterations, self._poly_n, self._poly_sigma, 0,
        )
        return flow.reshape(-1, 2)

