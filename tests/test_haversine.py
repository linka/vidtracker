"""Tests for the haversine distance formula."""

import pytest

from src.visualization.map import haversine


class TestHaversine:
    def test_same_point_is_zero(self) -> None:
        assert haversine(48.2658, 25.9185, 48.2658, 25.9185) == pytest.approx(0.0)

    def test_one_degree_latitude(self) -> None:
        # 1° of latitude ≈ 111 195 m (varies slightly; accept ±500 m)
        d = haversine(0.0, 0.0, 1.0, 0.0)
        assert 110_000 < d < 112_000

    def test_one_degree_longitude_at_equator(self) -> None:
        # At the equator, 1° longitude ≈ same as 1° latitude
        d = haversine(0.0, 0.0, 0.0, 1.0)
        assert 110_000 < d < 112_000

    def test_one_degree_longitude_shrinks_at_high_lat(self) -> None:
        # At 60°N, 1° longitude ≈ 55.6 km
        d = haversine(60.0, 0.0, 60.0, 1.0)
        assert 54_000 < d < 57_000

    def test_symmetry(self) -> None:
        a = haversine(48.0, 25.0, 49.0, 26.0)
        b = haversine(49.0, 26.0, 48.0, 25.0)
        assert a == pytest.approx(b)

    def test_known_distance(self) -> None:
        # Kyiv (50.4501, 30.5234) to Lviv (49.8397, 24.0297) ≈ 469 km
        d = haversine(50.4501, 30.5234, 49.8397, 24.0297)
        assert 460_000 < d < 480_000
