"""Tests for smooth_coords Gaussian path smoother."""

import pytest

from src.gps.track import smooth_coords


class TestSmoothCoords:
    def test_zero_sigma_is_noop(self) -> None:
        coords = [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]
        assert smooth_coords(coords, sigma=0.0) == coords

    def test_negative_sigma_is_noop(self) -> None:
        coords = [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]
        assert smooth_coords(coords, sigma=-1.0) == coords

    def test_fewer_than_three_points_is_noop(self) -> None:
        coords = [(1.0, 2.0), (3.0, 4.0)]
        assert smooth_coords(coords, sigma=2.0) == coords

    def test_preserves_length(self) -> None:
        coords = [(float(i), float(i)) for i in range(100)]
        out = smooth_coords(coords, sigma=5.0)
        assert len(out) == 100

    def test_straight_line_preserved_interior(self) -> None:
        # A perfectly straight line should be unchanged in the interior.
        # Reflect padding introduces a boundary effect within ~3σ samples of
        # each end, so only check the middle portion.
        sigma = 3.0
        coords = [(48.0 + i * 0.001, 25.0 + i * 0.001) for i in range(50)]
        out = smooth_coords(coords, sigma=sigma)
        margin = int(3 * sigma + 1)
        for (la, lo), (lb, ob) in zip(coords[margin:-margin], out[margin:-margin], strict=True):
            assert la == pytest.approx(lb, abs=1e-9)
            assert lo == pytest.approx(ob, abs=1e-9)

    def test_reduces_noise(self) -> None:
        # Alternating ±0.01° noise on top of a constant path.
        base_lat, base_lon = 48.0, 25.0
        coords = [
            (base_lat + (0.01 if i % 2 == 0 else -0.01), base_lon)
            for i in range(30)
        ]
        out = smooth_coords(coords, sigma=3.0)
        # Smoothed values should be much closer to base than raw ±0.01
        for lat, _ in out[5:-5]:  # skip edges
            assert abs(lat - base_lat) < 0.005

    def test_single_point_returns_unchanged(self) -> None:
        coords = [(48.0, 25.0)]
        assert smooth_coords(coords, sigma=2.0) == coords
