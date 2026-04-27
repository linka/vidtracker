"""Abstract base class defining the trajectory estimator interface.

All optical-flow back-ends (:class:`~src.trajectory.lucas_kanade.LucasKanadeFlowEstimator`,
:class:`~src.trajectory.farneback.FarnebackFlowEstimator`) implement this interface
so that :class:`~src.trajectory.camera_motion.CameraMotionEstimator` can accept
either interchangeably via the :class:`_FlowTracker` protocol.
"""

from abc import ABC, abstractmethod
import numpy as np


class TrajectoryEstimator(ABC):
    """Abstract base class for all trajectory / motion estimators."""

    @abstractmethod
    def estimate(self, frame: np.ndarray, prev_frame: np.ndarray) -> np.ndarray:
        """Estimate motion/trajectory from consecutive frames.

        Returns displacement vectors of shape (N, 2).
        """
        ...

    def reset(self) -> None:
        """Reset internal state between sequences. Stateless estimators may leave this as-is."""
