"""Tests for CameraMotionEstimator pose accumulation logic."""

import numpy as np
import pytest

from src.trajectory.camera_motion import CameraMotionEstimator


def _gray(h: int = 64, w: int = 64) -> np.ndarray:
    return np.zeros((h, w), dtype=np.uint8)


def _bgr(h: int = 64, w: int = 64) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


class _FakeFlow:
    """Stub flow tracker that returns a configurable rigid translation."""

    def __init__(self, dx: float = 0.0, dy: float = 0.0, n: int = 20) -> None:
        self._dx = dx
        self._dy = dy
        self._n = n

    def track(
        self,
        gray: np.ndarray,
        prev_gray: np.ndarray,
        prev_pts: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        xs = np.linspace(10, 50, self._n, dtype=np.float32)
        ys = np.linspace(10, 50, self._n, dtype=np.float32)
        prev = np.stack([xs, ys], axis=1).reshape(-1, 1, 2)
        nxt = prev + np.array([self._dx, self._dy], dtype=np.float32)
        return prev, nxt


class TestCameraMotionEstimator:
    def test_requires_initialize_before_step(self) -> None:
        est = CameraMotionEstimator(flow=_FakeFlow())
        with pytest.raises(RuntimeError, match="initialize"):
            est.step(_bgr())

    def test_trajectory_empty_before_any_step(self) -> None:
        est = CameraMotionEstimator(flow=_FakeFlow())
        est.initialize(_bgr())
        assert est.trajectory == []

    def test_identity_flow_produces_zero_displacement(self) -> None:
        est = CameraMotionEstimator(flow=_FakeFlow(dx=0.0, dy=0.0))
        est.initialize(_bgr())
        result = est.step(_bgr())
        assert result is not None
        cum_x, cum_y, _ = result
        assert cum_x == pytest.approx(0.0, abs=0.1)
        assert cum_y == pytest.approx(0.0, abs=0.1)

    def test_pure_translation_accumulates(self) -> None:
        est = CameraMotionEstimator(flow=_FakeFlow(dx=5.0, dy=0.0))
        est.initialize(_bgr())
        for _ in range(3):
            est.step(_bgr())
        traj = est.trajectory
        assert len(traj) == 3
        # Each step adds ~5 px; after 3 steps expect ~15 px total
        assert traj[-1][0] == pytest.approx(15.0, abs=1.0)
        assert traj[-1][1] == pytest.approx(0.0, abs=1.0)

    def test_trajectory_property_returns_copy(self) -> None:
        est = CameraMotionEstimator(flow=_FakeFlow(dx=1.0, dy=0.0))
        est.initialize(_bgr())
        est.step(_bgr())
        t1 = est.trajectory
        t1.clear()
        assert len(est.trajectory) == 1  # internal list unaffected

    def test_reset_clears_state(self) -> None:
        est = CameraMotionEstimator(flow=_FakeFlow(dx=3.0, dy=0.0))
        est.initialize(_bgr())
        est.step(_bgr())
        est.reset()
        assert est.trajectory == []
        # After reset, step() must raise until re-initialized
        with pytest.raises(RuntimeError):
            est.step(_bgr())

    def test_displacement_direction_y(self) -> None:
        est = CameraMotionEstimator(flow=_FakeFlow(dx=0.0, dy=8.0))
        est.initialize(_bgr())
        result = est.step(_bgr())
        assert result is not None
        cum_x, cum_y, _ = result
        assert abs(cum_y) > abs(cum_x)
