"""Entry point for the vidtracker camera-trajectory pipeline.

Wires together every sub-system: video reading, optical-flow estimation,
GPS anchoring, smoothing, live visualisation, and static map export.
All user-facing knobs (algorithm choice, scale, yaw, GPS file, smoothing
strength) are exposed as CLI arguments so that no source edits are needed
between runs.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from src.gps.track import GpsTrack
from src.logging.logger import Logger
from src.reporting.reporter import Reporter
from src.trajectory.camera_motion import CameraMotionEstimator
from src.trajectory.farneback import FarnebackFlowEstimator
from src.trajectory.lucas_kanade import LucasKanadeFlowEstimator
from src.trajectory.raft import RaftFlowEstimator
from src.video.reader import VideoReader
from src.visualization.live_map import LiveMapVisualizer
from src.visualization.map import MapVisualizer
from src.visualization.progress import ProgressBar

# Estimated for FC7303, 1920 width, 50m altitude, 73° FOV
# as m_per_px = (2 * h * math.tan(fov / 2)) / W
_DEFAULT_MPP: float = 0.0385

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Camera trajectory tracker")
    parser.add_argument("video", type=Path, help="Path to input video file")
    parser.add_argument("--lat", type=float, default=48.2658, help="Start GPS latitude")
    parser.add_argument("--lon", type=float, default=25.9185, help="Start GPS longitude")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("out/"),
        help="Output HTML map path (default: out/)",
    )
    parser.add_argument(
        "--mpp",
        type=float,
        default=_DEFAULT_MPP,
        metavar="METERS_PER_PIXEL",
        help="Pixel-to-metre scale factor for GPS projection (default: 0.0385)",
    )
    parser.add_argument(
        "--yaw",
        type=float,
        default=0.0,
        metavar="DEGREES",
        help="Initial camera heading in degrees clockwise from North (default: 0.0)",
    )
    parser.add_argument(
        "--flow",
        choices=["lk", "farneback", "raft"],
        default="farneback",
        help="Optical-flow algorithm: 'lk' = Lucas-Kanade, 'farneback' = dense Farneback,"
             " 'raft' = RAFT-Small (requires torch + torchvision) (default: farneback)",
    )
    parser.add_argument(
        "--raft-scale",
        type=float,
        default=0.5,
        metavar="SCALE",
        help="Input downscale factor for RAFT inference (0.5 = half resolution, ~4× less"
             " memory); ignored for other flow algorithms (default: 0.5)",
    )
    parser.add_argument(
        "--gps",
        type=Path,
        default=None,
        metavar="TELEMETRY_TXT",
        help="ExifTool telemetry file (-ee output) for GPS-anchored trajectory.",
    )
    parser.add_argument(
        "--max-jump",
        type=float,
        default=0.0,
        metavar="FACTOR",
        help="Remove trajectory spikes whose step exceeds FACTOR × median step on both"
             " sides (0 = off, try 5, default: 0).",
    )
    parser.add_argument(
        "--smooth",
        type=float,
        default=0.0,
        metavar="SIGMA",
        help="Gaussian smoothing of the rendered path in frames (0 = off, default: 0).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Show live video + map overlay while processing (press q/Esc to quit).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the full camera-tracking pipeline and render the trajectory on a map."""
    args = parse_args()

    Logger.configure(args.output / "trajectory.log")
    log = Logger("vidtracker.main")

    if args.flow == "farneback":
        flow = FarnebackFlowEstimator()
    elif args.flow == "raft":
        flow = RaftFlowEstimator(scale=args.raft_scale)
    else:
        flow = LucasKanadeFlowEstimator()
    estimator = CameraMotionEstimator(flow=flow)
    visualizer = MapVisualizer(output_path=args.output, meters_per_pixel=args.mpp)

    gps_track: GpsTrack | None = None

    with VideoReader(str(args.video)) as reader, Reporter(results_dir=args.output) as reporter:
        if args.gps is not None:
            gps_track = GpsTrack.from_ee_file(args.gps, reader.fps)

        args.output.mkdir(parents=True, exist_ok=True)
        config = {
            "run_at": datetime.now(UTC).isoformat(),
            "video": str(args.video),
            "lat": args.lat,
            "lon": args.lon,
            "mpp": args.mpp,
            "yaw": args.yaw,
            "flow": args.flow,
            "gps": str(args.gps) if args.gps else None,
            "smooth": args.smooth,
            "live": args.live,
            "output": str(args.output),
            "video_fps": reader.fps,
            "video_frames": reader.frame_count,
        }
        (args.output / "run_config.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )
        log.info("Run config saved to %s/run_config.json.", args.output)
        live = (
            LiveMapVisualizer(
                args.lat, args.lon, mpp=args.mpp, fps=reader.fps,
                yaw=args.yaw, gps_track=gps_track,
                max_jump_factor=args.max_jump, smooth_sigma=args.smooth,
                window=f"vidtracker — {args.video.name}",
            )
            if args.live else None
        )
        if live is not None:
            live.setup()

        first_frame = reader.read()
        if first_frame is None:
            raise RuntimeError(f"Cannot read first frame from {args.video}")

        estimator.initialize(first_frame)

        with ProgressBar(total=reader.frame_count) as progress:
            for frame_idx, frame in enumerate(reader, start=1):
                result: tuple[float, float, float] | None = estimator.step(frame)
                if result is not None:
                    cum_x, cum_y, angle = result
                    reporter.record(frame_idx, cum_x, cum_y, angle=angle)
                if live is not None:
                    if not live.update(frame, estimator.trajectory, frame_idx):
                        log.info("Live view closed by user at frame %d.", frame_idx)
                        break
                progress.update(frame_idx)

        if live is not None:
            live.close()

    trajectory: list[tuple[int | float, int | float, int | float]] = estimator.trajectory
    log.info("Processed %d frames with valid pose estimates.", len(trajectory))

    map_path: Path = visualizer.render(
        trajectory, start_lat=args.lat, start_lon=args.lon,
        start_yaw=args.yaw, gps_track=gps_track,
        max_jump_factor=args.max_jump, smooth_sigma=args.smooth,
    )
    log.info("Map saved to %s", map_path)


if __name__ == "__main__":
    main()
