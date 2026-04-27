"""GPS track parser and anchor-based trajectory converter for ExifTool telemetry files.

DJI drones embed 1 Hz GPS telemetry in the MP4 container.  ``exiftool -ee``
extracts it as a text file with ``Sample Time / GPS Latitude / GPS Longitude``
blocks.  :class:`GpsTrack` parses that file and converts a pixel-space optical-
flow trajectory into GPS coordinates by anchoring each frame to the nearest
preceding GPS fix — resetting accumulated optical-flow drift at every anchor
rather than letting it compound over the full video duration.

:func:`smooth_coords` provides optional Gaussian smoothing applied to the final
rendered (lat, lon) path to remove high-frequency jitter without touching the
underlying trajectory or GPS anchors.
"""

from __future__ import annotations

import bisect
import math
import re
from pathlib import Path

import numpy as np

from src.logging.logger import Logger

_log = Logger("vidtracker.gps.track")

_LAT_DEG_PER_M: float = 1.0 / 111_320.0


class GpsTrack:
    """GPS anchors parsed from an ExifTool telemetry file.

    Each anchor is a ``(frame_idx, lat, lon)`` triple derived from the
    ``Sample Time`` / ``GPS Latitude`` / ``GPS Longitude`` fields that
    ExifTool extracts from DJI drone MP4 files at 1 Hz.
    """

    def __init__(self, anchors: list[tuple[int, float, float]]) -> None:
        self._anchors = sorted(anchors, key=lambda a: a[0])
        self._frames = [a[0] for a in self._anchors]

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    @classmethod
    def from_ee_file(cls, path: Path | str, fps: float) -> "GpsTrack":
        """Parse an ExifTool ``-ee`` telemetry text file.

        Args:
            path: Path to the ``.txt`` file produced by ``exiftool -ee``.
            fps: Video frame rate used to convert sample-time (seconds) to
                frame index (``frame_idx = round(sample_time * fps)``).

        Returns:
            A :class:`GpsTrack` populated with one anchor per GPS sample.

        """
        text = Path(path).read_text(encoding="utf-8", errors="replace")

        anchors: list[tuple[int, float, float]] = []
        cur_time: int | None = None
        cur_lat: float | None = None
        cur_lon: float | None = None

        for line in text.splitlines():
            if m := re.match(r"Sample Time\s*:\s*(\d+)", line):
                # flush previous block if complete
                if cur_time is not None and cur_lat is not None and cur_lon is not None:
                    anchors.append((round(cur_time * fps), cur_lat, cur_lon))
                cur_time = int(m.group(1))
                cur_lat = cur_lon = None
            elif m := re.match(r"GPS Latitude\s*:\s*([+-]?\d+\.?\d*)", line):
                cur_lat = float(m.group(1))
            elif m := re.match(r"GPS Longitude\s*:\s*([+-]?\d+\.?\d*)", line):
                cur_lon = float(m.group(1))

        # flush last block
        if cur_time is not None and cur_lat is not None and cur_lon is not None:
            anchors.append((round(cur_time * fps), cur_lat, cur_lon))

        _log.info("Parsed %d GPS anchors from %s (fps=%.3f).", len(anchors), path, fps)
        return cls(anchors)

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def anchor_at_or_before(self, frame_idx: int) -> tuple[int, float, float] | None:
        """Return the last anchor whose frame index is ≤ *frame_idx*.

        Returns ``None`` when no anchor precedes *frame_idx*.
        """
        pos = bisect.bisect_right(self._frames, frame_idx)
        if pos == 0:
            return None
        return self._anchors[pos - 1]

    def trajectory_to_gps(
        self,
        trajectory: list[tuple[float, float, float]],
        start_lat: float,
        start_lon: float,
        mpp: float,
        yaw: float,
    ) -> list[tuple[float, float]]:
        """Convert a pixel-space trajectory to GPS coordinates.

        Each trajectory point is expressed relative to the nearest GPS anchor
        that precedes it; optical flow accumulation is reset at every anchor,
        preventing unbounded drift.

        Args:
            trajectory: Sequence of ``(cum_x, cum_y, angle_deg)`` poses produced
                by :class:`~src.trajectory.camera_motion.CameraMotionEstimator`.
                Element ``i`` (0-based) is assumed to correspond to frame ``i + 1``.
            start_lat: GPS latitude of the trajectory origin.
            start_lon: GPS longitude of the trajectory origin.
            mpp: Metres-per-pixel scale factor.
            yaw: Camera heading at the first frame in degrees clockwise from North.

        Returns:
            List of ``(lat, lon)`` pairs, one per trajectory element.

        """
        lon_deg_per_m = 1.0 / (111_320.0 * math.cos(math.radians(start_lat)))
        cos_y = math.cos(math.radians(yaw))
        sin_y = math.sin(math.radians(yaw))

        coords: list[tuple[float, float]] = []
        for i, (cum_x, cum_y, _) in enumerate(trajectory):
            frame = i + 1
            anchor = self.anchor_at_or_before(frame)

            if anchor is None:
                anchor_lat, anchor_lon = start_lat, start_lon
                anchor_cum_x = anchor_cum_y = 0.0
            else:
                anchor_frame, anchor_lat, anchor_lon = anchor
                if anchor_frame == 0:
                    anchor_cum_x = anchor_cum_y = 0.0
                else:
                    ai = anchor_frame - 1  # 0-based index of anchor frame
                    if ai < len(trajectory):
                        anchor_cum_x, anchor_cum_y = trajectory[ai][0], trajectory[ai][1]
                    else:
                        anchor_cum_x = anchor_cum_y = 0.0

            dx = cum_x - anchor_cum_x
            dy = cum_y - anchor_cum_y
            delta_north = dx * sin_y + dy * cos_y
            delta_east = -dx * cos_y + dy * sin_y
            lat = anchor_lat + delta_north * mpp * _LAT_DEG_PER_M
            lon = anchor_lon + delta_east * mpp * lon_deg_per_m
            coords.append((lat, lon))

        return coords

    def __len__(self) -> int:
        return len(self._anchors)


def filter_jumps(
    coords: list[tuple[float, float]], max_factor: float = 5.0
) -> list[tuple[float, float]]:
    """Remove spike outliers from a GPS path by interpolating over large jumps.

    A point is a spike when *both* the step arriving at it and the step leaving
    it exceed ``max_factor × median_step``.  A genuine sharp turn produces one
    large step; a bad estimate produces two (in then out), which is what this
    filter targets.  Flagged positions are replaced by linear interpolation
    between their nearest valid neighbours so the path length is unchanged.

    Args:
        coords: Sequence of ``(lat, lon)`` pairs.
        max_factor: Multiplier on the median step distance used as threshold.
            ``0`` or negative disables filtering.

    Returns:
        Cleaned list of ``(lat, lon)`` pairs with the same length as *coords*.

    """
    if max_factor <= 0 or len(coords) < 3:
        return coords

    arr = np.array(coords, dtype=np.float64)
    cos_lat = np.cos(np.radians(arr[:, 0].mean()))
    dlat = np.diff(arr[:, 0])
    dlon = np.diff(arr[:, 1]) * cos_lat
    steps = np.hypot(dlat, dlon)  # (N-1,)

    threshold = max_factor * float(np.median(steps))

    # spike: large step IN (i-1 → i) AND large step OUT (i → i+1)
    outlier = np.zeros(len(coords), dtype=bool)
    outlier[1:-1] = (steps[:-1] > threshold) & (steps[1:] > threshold)

    if not outlier.any():
        return coords

    result = arr.copy()
    valid_idx = np.where(~outlier)[0]
    for i in np.where(outlier)[0]:
        prev_v = valid_idx[valid_idx < i]
        next_v = valid_idx[valid_idx > i]
        if len(prev_v) == 0 or len(next_v) == 0:
            continue
        p0, p1 = int(prev_v[-1]), int(next_v[0])
        t = (i - p0) / (p1 - p0)
        result[i] = arr[p0] * (1 - t) + arr[p1] * t

    return [(float(r[0]), float(r[1])) for r in result]


def smooth_coords(
    coords: list[tuple[float, float]], sigma: float
) -> list[tuple[float, float]]:
    """Apply Gaussian smoothing to a sequence of ``(lat, lon)`` pairs.

    Uses reflect-padded convolution so path endpoints are not pulled toward
    the centroid.  Returns *coords* unchanged when ``sigma <= 0`` or fewer
    than three points are present.

    Args:
        coords: Sequence of ``(lat, lon)`` pairs.
        sigma: Standard deviation of the Gaussian kernel in samples (frames).

    Returns:
        Smoothed list of ``(lat, lon)`` pairs with the same length as *coords*.

    """
    if sigma <= 0 or len(coords) < 3:
        return coords

    arr = np.array(coords, dtype=np.float64)
    radius = max(1, int(3.0 * sigma + 0.5))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()

    smoothed = np.stack([
        np.convolve(np.pad(arr[:, i], radius, mode="reflect"), kernel, mode="valid")
        for i in range(2)
    ], axis=1)
    return [(float(r[0]), float(r[1])) for r in smoothed]
