"""Stateful camera-motion estimator combining optical flow and affine decomposition.

Accepts any flow back-end that satisfies the :class:`_FlowTracker` protocol
(Lucas-Kanade or Farneback).  For each frame pair it fits a similarity transform
with ``cv2.estimateAffinePartial2D``, strips the scale component before
composing it into the cumulative pose matrix, and appends ``(cum_x, cum_y,
cum_angle_deg)`` to the trajectory.  Scale is stripped because even a 0.1 %
per-frame scale error compounds to a 6× drift over 1 800 frames.
"""

from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np

from src.logging.logger import Logger
from src.trajectory.lucas_kanade import LucasKanadeFlowEstimator

_log = Logger("vidtracker.trajectory.camera_motion")


class _FlowTracker(Protocol):
    """Structural interface required by :class:`CameraMotionEstimator`."""

    def track(
        self,
        gray: np.ndarray,
        prev_gray: np.ndarray,
        prev_pts: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]: ...


class CameraMotionEstimator:
    """Estimates cumulative camera motion via sparse optical flow and affine decomposition.

    Maintains state across frames: call :meth:`initialize` with the first frame, then
    call :meth:`step` for every subsequent frame.

    The flow back-end can be replaced at construction time with any object that
    implements :class:`_FlowTracker` — for example
    :class:`~src.trajectory.farneback.FarnebackFlowEstimator`::

        from src.trajectory.farneback import FarnebackFlowEstimator
        estimator = CameraMotionEstimator(flow=FarnebackFlowEstimator())
    """

    def __init__(
        self,
        max_corners: int = 200,
        quality_level: float = 0.01,
        min_distance: int = 30,
        block_size: int = 7,
        min_points: int = 50,
        flow: _FlowTracker | None = None,
    ):
        """Set up the estimator; does not yet accept frames.

        Args:
            max_corners: Maximum Shi-Tomasi corners per frame (used only when
                *flow* is ``None``).
            quality_level: Corner quality threshold (used only when *flow* is
                ``None``).
            min_distance: Minimum pixel spacing between corners (used only when
                *flow* is ``None``).
            block_size: Neighbourhood size for corner detection (used only when
                *flow* is ``None``).
            min_points: Re-detect features when the tracked count drops below
                this value.
            flow: Optional flow back-end implementing :class:`_FlowTracker`.
                Defaults to :class:`~src.trajectory.lucas_kanade.LucasKanadeFlowEstimator`
                with the other constructor arguments.

        """
        self._flow: _FlowTracker = (
            flow if flow is not None
            else LucasKanadeFlowEstimator(max_corners, quality_level, min_distance, block_size)
        )
        self._min_points: int = min_points
        self._cumulative: np.ndarray = np.eye(3, dtype=np.float64)
        self._trajectory: list[tuple[float, float, float]] = []
        self._prev_gray: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None

    def initialize(self, frame: np.ndarray) -> None:
        """Detect initial feature points from the first frame.

        Args:
            frame: First BGR frame of the sequence.

        """
        self._prev_gray: np.ndarray | None = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._prev_pts: np.ndarray | None = None
        self._prev_pts, _ = self._flow.track(self._prev_gray, self._prev_gray)
        _log.info("Initialized with %d feature points.", len(self._prev_pts))

    def step(self, frame: np.ndarray) -> tuple[float, float, float] | None:
        """Process one frame and return the updated cumulative camera pose.

        Args:
            frame: Next BGR frame in the sequence.

        Returns:
            ``(cum_x, cum_y, cum_angle_deg)`` if the affine transform could be estimated,
            otherwise ``None``.

        Raises:
            RuntimeError: If :meth:`initialize` has not been called first.

        """
        if self._prev_gray is None:
            raise RuntimeError("Call initialize() with the first frame before step().")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        good_prev, good_next = self._flow.track(gray, self._prev_gray, self._prev_pts)

        result: tuple[float, float, float] | None = None
        if len(good_prev) >= 4:
            T, _ = cv2.estimateAffinePartial2D(good_prev, good_next)
            if T is not None:
                # Strip scale: estimateAffinePartial2D returns a similarity transform
                # (rotation + scale + translation). Scale compounds exponentially over
                # thousands of frames even at 1.001x/frame, causing unbounded drift.
                angle = np.arctan2(T[1, 0], T[0, 0])
                cos_a, sin_a = np.cos(angle), np.sin(angle)
                T_rigid = np.array([
                    [cos_a, -sin_a, T[0, 2]],
                    [sin_a,  cos_a, T[1, 2]],
                    [0.0,    0.0,   1.0    ],
                ], dtype=np.float64)
                self._cumulative = self._cumulative @ T_rigid

                cum_x = float(self._cumulative[0, 2])
                cum_y = float(self._cumulative[1, 2])
                cum_angle = float(np.degrees(np.arctan2(self._cumulative[1, 0], self._cumulative[0, 0])))
                self._trajectory.append((cum_x, cum_y, cum_angle))
                result: tuple[float, float, float] = (cum_x, cum_y, cum_angle)

        if len(good_next) < self._min_points:
            _log.warning("Only %d points remaining (< %d); re-detecting features.",
                         len(good_next), self._min_points)
            self._prev_pts = self._flow.track(gray, gray)[0]
        else:
            self._prev_pts = good_next.reshape(-1, 1, 2)
        self._prev_gray = gray
        return result

    @property
    def trajectory(self) -> list[tuple[float, float, float]]:
        """Accumulated list of ``(cum_x, cum_y, cum_angle_deg)`` poses."""
        return list(self._trajectory)

    def reset(self) -> None:
        """Clear all accumulated state; call :meth:`initialize` again to restart."""
        self._cumulative: np.ndarray = np.eye(3, dtype=np.float64)
        self._trajectory: list[tuple[float, float, float]] = []
        self._prev_gray: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None
        _log.info("Estimator state reset.")
