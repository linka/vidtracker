"""Tests for GpsTrack: parsing, anchor lookup, and GPS-anchored trajectory conversion."""

import math
import textwrap
from pathlib import Path

import pytest

from src.gps.track import GpsTrack


_EE_CONTENT = textwrap.dedent("""\
    ExifTool Version Number         : 13.57
    File Name                       : video.mp4

    Sample Time                     : 0
    GPS Latitude                    : 48.2658
    GPS Longitude                   : 25.9185

    Sample Time                     : 1
    GPS Latitude                    : 48.2668
    GPS Longitude                   : 25.9195

    Sample Time                     : 2
    GPS Latitude                    : 48.2678
    GPS Longitude                   : 25.9205
""")


@pytest.fixture()
def ee_file(tmp_path: Path) -> Path:
    p = tmp_path / "telemetry.txt"
    p.write_text(_EE_CONTENT, encoding="utf-8")
    return p


@pytest.fixture()
def track(ee_file: Path) -> GpsTrack:
    return GpsTrack.from_ee_file(ee_file, fps=10.0)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

class TestFromEeFile:
    def test_anchor_count(self, track: GpsTrack) -> None:
        assert len(track) == 3

    def test_first_anchor_frame(self, track: GpsTrack) -> None:
        anchor = track.anchor_at_or_before(0)
        assert anchor is not None
        assert anchor[0] == 0  # round(0 * 10) = 0

    def test_frame_index_scaled_by_fps(self, ee_file: Path) -> None:
        t = GpsTrack.from_ee_file(ee_file, fps=30.0)
        a1 = t.anchor_at_or_before(30)
        assert a1 is not None
        assert a1[0] == 30  # round(1 * 30)

    def test_coordinates_parsed_correctly(self, track: GpsTrack) -> None:
        a = track.anchor_at_or_before(0)
        assert a is not None
        assert a[1] == pytest.approx(48.2658)
        assert a[2] == pytest.approx(25.9185)


# ---------------------------------------------------------------------------
# anchor_at_or_before
# ---------------------------------------------------------------------------

class TestAnchorAtOrBefore:
    def test_exact_match(self, track: GpsTrack) -> None:
        a = track.anchor_at_or_before(10)  # sample 1 → frame 10
        assert a is not None
        assert a[0] == 10

    def test_between_anchors_returns_earlier(self, track: GpsTrack) -> None:
        a = track.anchor_at_or_before(15)  # between frame 10 and 20
        assert a is not None
        assert a[0] == 10

    def test_before_all_anchors_returns_none(self, track: GpsTrack) -> None:
        # Build a track whose first anchor is at frame 5; query frame 3.
        t = GpsTrack([(5, 48.0, 25.0)])
        assert t.anchor_at_or_before(3) is None

    def test_last_anchor(self, track: GpsTrack) -> None:
        a = track.anchor_at_or_before(999)
        assert a is not None
        assert a[0] == 20  # sample 2 → frame 20 at fps=10


# ---------------------------------------------------------------------------
# trajectory_to_gps
# ---------------------------------------------------------------------------

class TestTrajectoryToGps:
    def test_empty_trajectory(self, track: GpsTrack) -> None:
        result = track.trajectory_to_gps([], 48.2658, 25.9185, mpp=1.0, yaw=0.0)
        assert result == []

    def test_zero_displacement_stays_at_anchor(self, track: GpsTrack) -> None:
        # trajectory[9] = frame 10 = anchor at sample 1 (lat=48.2668, lon=25.9195)
        # 10 poses of zero displacement; frames 1..10
        traj = [(0.0, 0.0, 0.0)] * 10
        coords = track.trajectory_to_gps(traj, 48.2658, 25.9185, mpp=1.0, yaw=0.0)
        # all points should be at the corresponding anchor (or start for frame < 10)
        assert coords[0] == pytest.approx((48.2658, 25.9185), rel=1e-6)
        # frame 10 (index 9) is exactly the anchor, delta==0 so GPS == anchor
        assert coords[9] == pytest.approx((48.2668, 25.9195), rel=1e-6)

    def test_north_displacement_increases_latitude(self, track: GpsTrack) -> None:
        # yaw=0: camera faces North, so +y in pixel space = North
        # one pose: 1000 px north (cum_y = -1000 in screen coords moves south;
        # use cum_y positive with yaw=0 formula: delta_north = cum_x*0 + cum_y*1)
        traj = [(0.0, 1000.0, 0.0)]
        coords = track.trajectory_to_gps(traj, 48.2658, 25.9185, mpp=1.0, yaw=0.0)
        lat, lon = coords[0]
        assert lat > 48.2658
        assert lon == pytest.approx(25.9185, abs=1e-7)

    def test_output_length_matches_trajectory(self, track: GpsTrack) -> None:
        traj = [(float(i), 0.0, 0.0) for i in range(25)]
        coords = track.trajectory_to_gps(traj, 48.2658, 25.9185, mpp=1.0, yaw=0.0)
        assert len(coords) == 25
