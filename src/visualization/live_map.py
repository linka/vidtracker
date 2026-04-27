"""Real-time video player with an OSM map overlay showing the growing camera trajectory.

Downloads and stitches OSM tiles once at startup, then on every frame renders a
side-by-side OpenCV window: the raw video with a HUD (frame index, elapsed time,
current lat/lon) on the left, and the stitched map with the growing trajectory
polyline and a direction triangle on the right.  GPS anchoring and Gaussian path
smoothing are applied per-frame when configured, matching the behaviour of the
static :class:`~src.visualization.map.MapVisualizer`.
"""

from __future__ import annotations

import math
from io import BytesIO

import cv2
import mercantile
import numpy as np
import requests
from PIL import Image

from src.gps.track import GpsTrack, filter_jumps, smooth_coords
from src.logging.logger import Logger

_log = Logger("vidtracker.visualization.live_map")

_TILE_SIZE: int = 256
_DISPLAY_SIZE: int = 600  # pixels for the map panel shown on screen
_TILE_URL: str = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
_OSM_HEADERS: dict[str, str] = {"User-Agent": "vidtracker/0.1 (educational use)"}


class LiveMapVisualizer:
    """Displays video frames alongside a live OSM map with the growing camera trajectory.

    Usage::

        with LiveMapVisualizer(lat, lon, mpp=1.2) as lv:
            lv.setup()          # downloads and stitches tiles once
            for frame, pose in zip(frames, poses):
                if not lv.update(frame, trajectory_so_far):
                    break       # user pressed 'q'
    """

    def __init__(
        self,
        center_lat: float,
        center_lon: float,
        mpp: float = 1.2,
        zoom: int = 15,
        radius_km: float = 0.3,
        fps: float = 30.0,
        yaw: float = 0.0,
        gps_track: GpsTrack | None = None,
        max_jump_factor: float = 0.0,
        smooth_sigma: float = 0.0,
        window: str = "vidtracker",
    ):
        """Initialise the visualiser; call :meth:`setup` before :meth:`update`.

        Args:
            center_lat: GPS latitude of the trajectory origin (degrees).
            center_lon: GPS longitude of the trajectory origin (degrees).
            mpp: Metres-per-pixel scale used to convert pixel trajectory to GPS.
            zoom: OSM tile zoom level (15 gives ~4 m/px tile resolution).
            radius_km: Half-side of the map square in kilometres (full square = 2×radius).
            fps: Video frame rate used to compute elapsed time in the HUD.
            yaw: Camera heading at the first frame in degrees clockwise from North.
                Rotates the pixel-space trajectory into geographic coordinates.
            gps_track: Optional GPS track used to anchor the trajectory at each
                1 Hz GPS sample, preventing optical-flow drift accumulation.
            max_jump_factor: Threshold multiplier for spike removal — steps
                larger than ``max_jump_factor × median_step`` on both sides of
                a point cause it to be interpolated away.  ``0`` disables.
            smooth_sigma: Standard deviation of the Gaussian smoothing kernel in
                frames applied to the rendered path.  ``0`` disables smoothing.
            window: OpenCV window title.

        """
        self._center_lat = center_lat
        self._center_lon = center_lon
        self._mpp = mpp
        self._zoom = zoom
        self._radius_km = radius_km
        self._fps = fps
        self._yaw = yaw
        self._window = window

        self._gps_track = gps_track
        self._max_jump_factor = max_jump_factor
        self._smooth_sigma = smooth_sigma

        self._map_full: np.ndarray | None = None  # full-resolution stitched map
        self._map_display: np.ndarray | None = None  # pre-scaled copy for display
        self._scale: float = 1.0  # display_size / full_size
        self._min_x: int = 0
        self._min_y: int = 0

    def setup(self) -> None:
        """Download OSM tiles, stitch them into a single image, and prepare the display copy.

        Raises:
            RuntimeError: If any tile download fails.

        """
        d_lat = self._radius_km / 111.0
        d_lon = self._radius_km / (111.0 * math.cos(math.radians(self._center_lat)))

        tiles = list(
            mercantile.tiles(
                self._center_lon - d_lon,
                self._center_lat - d_lat,
                self._center_lon + d_lon,
                self._center_lat + d_lat,
                self._zoom,
            )
        )
        _log.info("Downloading %d OSM tiles (zoom %d)…", len(tiles), self._zoom)

        xs = [t.x for t in tiles]
        ys = [t.y for t in tiles]
        self._min_x, min_y = min(xs), min(ys)
        self._min_y = min_y
        max_x, max_y = max(xs), max(ys)

        width = (max_x - self._min_x + 1) * _TILE_SIZE
        height = (max_y - self._min_y + 1) * _TILE_SIZE
        canvas = Image.new("RGB", (width, height))

        for tile in tiles:
            url = _TILE_URL.format(z=tile.z, x=tile.x, y=tile.y)
            response = requests.get(url, headers=_OSM_HEADERS, timeout=10)
            if response.status_code != 200:
                raise RuntimeError(f"Tile download failed ({response.status_code}): {url}")
            img = Image.open(BytesIO(response.content)).convert("RGB")
            px = (tile.x - self._min_x) * _TILE_SIZE
            py = (tile.y - self._min_y) * _TILE_SIZE
            canvas.paste(img, (px, py))
            _log.debug("Tile %d/%d/%d downloaded.", tile.z, tile.x, tile.y)

        self._map_full = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
        self._scale = _DISPLAY_SIZE / max(width, height)
        disp_w = int(width * self._scale)
        disp_h = int(height * self._scale)
        self._map_display = cv2.resize(self._map_full, (disp_w, disp_h))
        _log.info("Map stitched: %dx%d px → display %dx%d px.", width, height, disp_w, disp_h)

    def update(
        self, frame: np.ndarray, trajectory: list[tuple[float, float, float]], frame_idx: int = 0
    ) -> bool:
        """Render one frame of the side-by-side display.

        Args:
            frame: Current BGR video frame.
            trajectory: All poses accumulated so far as ``(cum_x, cum_y, angle_deg)``.
            frame_idx: Current frame number shown in the HUD.

        Returns:
            ``True`` to continue, ``False`` when the user presses ``q`` or ``Esc``.

        """
        if self._map_display is None or self._map_full is None:
            _log.warning("setup() has not been called; skipping display.")
            return True

        # --- map panel ---
        map_canvas = self._map_display.copy()
        lat_deg_per_m = 1.0 / 111_320.0
        lon_deg_per_m = 1.0 / (111_320.0 * math.cos(math.radians(self._center_lat)))
        cos_y = math.cos(math.radians(self._yaw))
        sin_y = math.sin(math.radians(self._yaw))

        cur_lat, cur_lon = self._center_lat, self._center_lon

        if self._gps_track is not None:
            gps_coords = self._gps_track.trajectory_to_gps(
                trajectory,
                self._center_lat,
                self._center_lon,
                self._mpp,
                self._yaw,
            )
        else:
            gps_coords = []
            for cum_x, cum_y, _ in trajectory:
                delta_north = cum_x * sin_y + cum_y * cos_y
                delta_east = -cum_x * cos_y + cum_y * sin_y
                lat = self._center_lat + delta_north * self._mpp * lat_deg_per_m
                lon = self._center_lon + delta_east * self._mpp * lon_deg_per_m
                gps_coords.append((lat, lon))

        gps_coords = filter_jumps(gps_coords, self._max_jump_factor)
        gps_coords = smooth_coords(gps_coords, self._smooth_sigma)
        if gps_coords:
            cur_lat, cur_lon = gps_coords[-1]

        points: list[tuple[int, int]] = [
            self._gps_to_display_px(lat, lon) for lat, lon in gps_coords
        ]

        for i in range(1, len(points)):
            cv2.line(map_canvas, points[i - 1], points[i], (128, 0, 0), 1)

        start_px = points[0] if points else self._gps_to_display_px(
            self._center_lat, self._center_lon
        )
        cv2.circle(map_canvas, start_px, 7, (0, 200, 0), -1)

        if points:
            pos = points[-1]
            cv2.circle(map_canvas, pos, 9, (0, 165, 255), 1)   # outline ring
            cv2.circle(map_canvas, pos, 6, (0, 165, 255), -1)  # filled dot

        # shared layout — both panels: pad on top/sides, strip on bottom
        pad = 10
        strip = 58
        bg = (28, 28, 28)
        font = cv2.FONT_HERSHEY_PLAIN
        h = map_canvas.shape[0]  # raw map content height drives both panels

        # --- video panel: passe-partout + HUD ---
        content_w = int(frame.shape[1] * h / frame.shape[0])
        video_panel = cv2.copyMakeBorder(
            cv2.resize(frame, (content_w, h)),
            pad,
            strip,
            pad,
            pad,
            cv2.BORDER_CONSTANT,
            value=bg,
        )
        vid_sep = pad + h
        cv2.line(video_panel, (0, vid_sep), (video_panel.shape[1], vid_sep), (55, 55, 55), 1)

        elapsed = frame_idx / max(self._fps, 1.0)
        h_val, rem = divmod(int(elapsed), 3600)
        m_val, s_val = divmod(rem, 60)
        x0, y0 = pad + 4, vid_sep + 20
        cv2.putText(
            video_panel,
            f"Frame {frame_idx:>6}    {h_val:02d}:{m_val:02d}:{s_val:02d}",
            (x0, y0),
            font,
            0.85,
            (190, 190, 190),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            video_panel,
            f"Lat {cur_lat:+.6f}   Lon {cur_lon:+.6f}",
            (x0, y0 + 24),
            font,
            0.85,
            (80, 210, 120),
            1,
            cv2.LINE_AA,
        )

        # --- map panel: passe-partout + legend ---
        map_panel = cv2.copyMakeBorder(
            map_canvas,
            pad,
            strip,
            pad,
            pad,
            cv2.BORDER_CONSTANT,
            value=bg,
        )
        map_w = map_panel.shape[1]
        map_sep = pad + h
        cv2.line(map_panel, (0, map_sep), (map_w, map_sep), (55, 55, 55), 1)

        # legend row 1: coloured pins + zoom level
        y1 = map_sep + 19
        cv2.circle(map_panel, (pad + 8, y1 - 4), 5, (0, 200, 0), -1)
        cv2.putText(map_panel, "Start", (pad + 18, y1), font, 0.75, (190, 190, 190), 1, cv2.LINE_AA)
        cv2.circle(map_panel, (pad + 72, y1 - 4), 5, (0, 165, 255), -1)
        cv2.putText(
            map_panel, "Position", (pad + 82, y1), font, 0.75, (190, 190, 190), 1, cv2.LINE_AA
        )
        zoom_label = f"Zoom {self._zoom}"
        (tw, _), _ = cv2.getTextSize(zoom_label, font, 0.75, 1)
        cv2.putText(
            map_panel,
            zoom_label,
            (map_w - pad - tw, y1),
            font,
            0.75,
            (150, 150, 150),
            1,
            cv2.LINE_AA,
        )

        # legend row 2: adaptive scale bar
        tile_m_per_px = (
            2
            * math.pi
            * 6_378_137
            * math.cos(math.radians(self._center_lat))
            / (2**self._zoom * _TILE_SIZE)
        )
        display_m_per_px = tile_m_per_px / max(self._scale, 1e-6)
        scale_m = next(
            (m for m in (50, 100, 200, 500, 1_000, 2_000) if 30 <= m / display_m_per_px <= 150),
            100,
        )
        bar_px = max(4, int(scale_m / display_m_per_px))
        y2 = map_sep + 43
        bx0, bx1 = pad + 8, pad + 8 + bar_px
        cv2.line(map_panel, (bx0, y2), (bx1, y2), (170, 170, 170), 2)
        cv2.line(map_panel, (bx0, y2 - 3), (bx0, y2 + 3), (170, 170, 170), 1)
        cv2.line(map_panel, (bx1, y2 - 3), (bx1, y2 + 3), (170, 170, 170), 1)
        scale_label = f"{scale_m} m" if scale_m < 1_000 else f"{scale_m // 1_000} km"
        cv2.putText(
            map_panel, scale_label, (bx1 + 5, y2 + 4), font, 0.70, (155, 155, 155), 1, cv2.LINE_AA
        )

        hint = "Press ESC to close"
        (hw, _), _ = cv2.getTextSize(hint, font, 0.70, 1)
        cv2.putText(
            map_panel, hint, (map_w - pad - hw, y2 + 4), font, 0.70, (100, 100, 100), 1, cv2.LINE_AA
        )

        combined = np.hstack([video_panel, map_panel])
        cv2.imshow(self._window, combined)
        key = cv2.waitKey(1)
        return key != ord("q") and key != 27

    def close(self) -> None:
        """Destroy the OpenCV window."""
        cv2.destroyWindow(self._window)
        _log.info("Live map window closed.")

    def __enter__(self) -> LiveMapVisualizer:
        """Return self to support use as a context manager."""
        return self

    def __exit__(self, *_: object) -> None:
        """Close the window on context exit."""
        self.close()

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _gps_to_full_px(self, lat: float, lon: float) -> tuple[int, int]:
        """Return pixel position ``(x, y)`` on the full-resolution stitched map."""
        tile = mercantile.tile(lon, lat, self._zoom)
        bounds = mercantile.bounds(tile)
        frac_x = (lon - bounds.west) / (bounds.east - bounds.west)
        frac_y = (bounds.north - lat) / (bounds.north - bounds.south)
        px = (tile.x - self._min_x) * _TILE_SIZE + int(frac_x * _TILE_SIZE)
        py = (tile.y - self._min_y) * _TILE_SIZE + int(frac_y * _TILE_SIZE)
        return px, py

    def _gps_to_display_px(self, lat: float, lon: float) -> tuple[int, int]:
        """Return pixel position ``(x, y)`` scaled to the display-size map."""
        px, py = self._gps_to_full_px(lat, lon)
        return int(px * self._scale), int(py * self._scale)

    @staticmethod
    def _draw_direction_triangle(
        img: np.ndarray,
        center: tuple[int, int],
        angle_rad: float,
        size: int = 10,
        color: tuple[int, int, int] = (0, 165, 255),
    ) -> None:
        """Draw a filled triangle at *center* pointing in the direction of *angle_rad*.

        Args:
            img: BGR image to draw on (modified in place).
            center: Pixel coordinates ``(x, y)`` of the triangle tip.
            angle_rad: Direction angle in radians (screen convention: right = 0,
                down = π/2).
            size: Distance in pixels from center to the tip vertex.
            color: BGR fill colour.

        """
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        cx, cy = center

        tip = (cx + int(size * cos_a), cy + int(size * sin_a))
        base_l = (cx + int(size * 0.5 * (-sin_a - cos_a)), cy + int(size * 0.5 * (cos_a - sin_a)))
        base_r = (cx + int(size * 0.5 * (sin_a - cos_a)), cy + int(size * 0.5 * (-cos_a - sin_a)))

        cv2.fillPoly(img, [np.array([tip, base_l, base_r], dtype=np.int32)], color)
