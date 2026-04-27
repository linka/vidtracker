"""Shared trajectory-to-GPS conversion pipeline used by both map visualisers.

Provides two functions:

- :func:`dead_reckon` — converts a pixel-space trajectory to GPS using yaw
  rotation and a metres-per-pixel scale factor (no external GPS required).
- :func:`build_coords` — full pipeline: GPS-anchored conversion (or dead-
  reckoning when no track is supplied), followed by optional jump filtering
  and Gaussian smoothing.  Both visualisers call this single function.
"""

from __future__ import annotations

import math

import numpy as np

from src.gps.track import GpsTrack, filter_jumps, smooth_coords

_LAT_DEG_PER_M: float = 1.0 / 111_320.0


def dead_reckon(
    trajectory: list[tuple[float, float, float]],
    start_lat: float,
    start_lon: float,
    mpp: float,
    yaw: float,
) -> list[tuple[float, float]]:
    """Convert a pixel-space trajectory to GPS via yaw-rotated dead-reckoning.

    Args:
        trajectory: Sequence of ``(cum_x, cum_y, angle_deg)`` poses.
        start_lat: GPS latitude of the trajectory origin.
        start_lon: GPS longitude of the trajectory origin.
        mpp: Metres per pixel.
        yaw: Camera heading at the first frame, degrees clockwise from North.

    Returns:
        List of ``(lat, lon)`` pairs, one per trajectory element.

    """
    if not trajectory:
        return []
    traj = np.array(trajectory, dtype=np.float64)
    lon_deg_per_m = 1.0 / (111_320.0 * math.cos(math.radians(start_lat)))
    cos_y = math.cos(math.radians(yaw))
    sin_y = math.sin(math.radians(yaw))
    delta_north = traj[:, 0] * sin_y + traj[:, 1] * cos_y
    delta_east = -traj[:, 0] * cos_y + traj[:, 1] * sin_y
    lats = start_lat + delta_north * mpp * _LAT_DEG_PER_M
    lons = start_lon + delta_east * mpp * lon_deg_per_m
    return list(zip(lats.tolist(), lons.tolist(), strict=False))


def build_coords(
    trajectory: list[tuple[float, float, float]],
    start_lat: float,
    start_lon: float,
    mpp: float,
    yaw: float,
    gps_track: GpsTrack | None = None,
    max_jump_factor: float = 0.0,
    smooth_sigma: float = 0.0,
) -> list[tuple[float, float]]:
    """Full pipeline: trajectory → cleaned, smoothed GPS coordinates.

    Args:
        trajectory: Sequence of ``(cum_x, cum_y, angle_deg)`` poses.
        start_lat: GPS latitude of the trajectory origin.
        start_lon: GPS longitude of the trajectory origin.
        mpp: Metres per pixel.
        yaw: Camera heading at the first frame, degrees clockwise from North.
        gps_track: When provided, anchors each frame to its nearest GPS fix
            instead of dead-reckoning from the start position.
        max_jump_factor: Passed to :func:`~src.gps.track.filter_jumps`.
            ``0`` disables spike removal.
        smooth_sigma: Passed to :func:`~src.gps.track.smooth_coords`.
            ``0`` disables smoothing.

    Returns:
        List of ``(lat, lon)`` pairs with the same length as *trajectory*.

    """
    coords = (
        gps_track.trajectory_to_gps(trajectory, start_lat, start_lon, mpp, yaw)
        if gps_track is not None
        else dead_reckon(trajectory, start_lat, start_lon, mpp, yaw)
    )
    return smooth_coords(filter_jumps(coords, max_jump_factor), smooth_sigma)
