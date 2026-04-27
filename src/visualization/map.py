"""Folium-based map visualizer for rendering pixel-space trajectories as GPS overlays.

Converts the cumulative ``(cum_x, cum_y)`` pixel trajectory produced by
:class:`~src.trajectory.camera_motion.CameraMotionEstimator` to GPS coordinates
using the configured metres-per-pixel scale and initial camera yaw, then saves
an interactive Folium HTML map.  When a :class:`~src.gps.track.GpsTrack` is
provided the conversion anchors each frame to its nearest GPS fix; without it
the whole path is dead-reckoned from the start position.  Optional Gaussian
smoothing is applied to the final (lat, lon) sequence before export.
"""

from math import atan2, cos, radians, sin, sqrt
from pathlib import Path

import folium
from cycler import L  # noqa: F401

from src.gps.track import GpsTrack
from src.logging.logger import Logger
from src.visualization.coords import build_coords

_log = Logger("vidtracker.visualization.map_visualizer")
_DEFAULT_MAP_FILENAME: str = "map_trajectory.html"


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the great-circle distance in metres between two GPS coordinates.

    Args:
        lat1: Latitude of the first point in decimal degrees.
        lon1: Longitude of the first point in decimal degrees.
        lat2: Latitude of the second point in decimal degrees.
        lon2: Longitude of the second point in decimal degrees.

    Returns:
        Distance in metres.

    """
    R = 6_371_000.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))


class MapVisualizer:
    """Converts a pixel-space trajectory to GPS coordinates and renders it with Folium."""

    def __init__(self, output_path: Path, meters_per_pixel: float = 10.0, zoom_start: int = 18):
        """Initialise the visualiser with projection and output settings.

        Args:
            meters_per_pixel: Scale factor mapping pixel displacement to metres.
                Calibrate against a known GPS distance for accuracy.
            output_path: Directory where the map file is written; created if absent.
                The file is always saved as :data:`_DEFAULT_MAP_FILENAME` inside this directory.
            zoom_start: Initial Folium zoom level (higher = more zoomed in).

        """
        self._mpp = meters_per_pixel
        self._output_path = Path(output_path)
        self._zoom_start = zoom_start

    def render(
        self, trajectory: list[tuple[float, float, float]],
        start_lat: float, start_lon: float, start_yaw: float = 0.0,
        gps_track: GpsTrack | None = None,
        max_jump_factor: float = 0.0,
        smooth_sigma: float = 0.0,
    ) -> Path:
        """Build and save a Folium map from a pixel-space trajectory.

        Args:
            trajectory: List of ``(cum_x, cum_y, angle_deg)`` poses produced by
                :class:`~src.trajectory.camera_motion.CameraMotionEstimator`.
            start_lat: GPS latitude of the first frame in decimal degrees.
            start_lon: GPS longitude of the first frame in decimal degrees.
            start_yaw: Camera heading at the first frame in degrees clockwise from
                North.  Rotates the pixel-space trajectory into geographic
                coordinates (default 0 = camera faces North).
            gps_track: Optional GPS track used to anchor the trajectory at each
                1 Hz GPS sample, preventing optical-flow drift accumulation.
            max_jump_factor: Threshold multiplier for spike removal — steps
                larger than ``max_jump_factor × median_step`` on both sides of
                a point cause it to be interpolated away.  ``0`` disables.
            smooth_sigma: Standard deviation of the Gaussian smoothing kernel in
                frames.  ``0`` disables smoothing.

        Returns:
            Path to the saved HTML file.

        """
        _log.info(
            "Rendering map for %d poses (start: %.4f, %.4f, yaw: %.1f°, gps=%s).",
            len(trajectory), start_lat, start_lon, start_yaw,
            f"{len(gps_track)} anchors" if gps_track else "none",
        )

        coords = build_coords(
            trajectory, start_lat, start_lon, self._mpp, start_yaw,
            gps_track=gps_track, max_jump_factor=max_jump_factor, smooth_sigma=smooth_sigma,
        )

        m = folium.Map(location=[start_lat, start_lon], zoom_start=self._zoom_start)

        folium.CircleMarker(
            location=list(coords[0]),
            radius=7,
            color="green",
            fill=True,
            fill_color="green",
            fill_opacity=1.0,
            popup="Start",
        ).add_to(m)
        folium.CircleMarker(
            location=list(coords[-1]),
            radius=9,
            color="#ffa500",
            fill=False,
            popup="End",
        ).add_to(m)
        folium.CircleMarker(
            location=list(coords[-1]),
            radius=6,
            color="#ffa500",
            fill=True,
            fill_color="#ffa500",
            fill_opacity=1.0,
        ).add_to(m)
        folium.PolyLine(locations=coords, color="#000080", weight=1, opacity=0.9).add_to(m)

        self._output_path.mkdir(parents=True, exist_ok=True)
        file_path: Path = self._output_path / _DEFAULT_MAP_FILENAME
        m.save(str(file_path))
        _log.info("Map saved to %s.", file_path)
        return file_path

    @property
    def output_path(self) -> Path:
        """Output directory; the map file is saved as :data:`_DEFAULT_MAP_FILENAME` inside it."""
        return self._output_path
