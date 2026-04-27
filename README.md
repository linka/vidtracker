# vidtracker

Camera trajectory estimation from video using optical flow. Tracks camera motion frame-by-frame, accumulates a 2-D pose, and renders the trajectory on an interactive GPS map. Supports GPS-anchored mode that resets optical-flow drift at every 1 Hz GPS sample.

## Environment setup

### 1. Install uv

```bash
curl -Ls https://astral.sh/uv/install.sh | sh
```

Verify: `uv --version`

### 2. Clone and install dependencies

```bash
git clone <repo-url> vidtracker
cd vidtracker
uv sync              # installs all runtime + dev dependencies into .venv
```

Runtime dependencies (`opencv-python`, `numpy`, `folium`, `mercantile`, `requests`, `Pillow`) are declared in `pyproject.toml` and resolved automatically.

### 3. Activate the environment (optional)

```bash
source .venv/bin/activate   # macOS / Linux
.venv\Scripts\activate      # Windows
```

Or prefix every command with `uv run` to skip activation entirely (as shown in the examples below).

### 4. Prepare a GPS telemetry file (optional)

If you want GPS-anchored trajectories, extract the embedded telemetry from the drone MP4 with [ExifTool](https://exiftool.org/) ([installation](https://exiftool.org/install.html#Unix)):

```bash
exiftool -ee data/video1.MP4 > data/video1.ee.txt
```

The `-ee` flag extracts embedded stream metadata (1 Hz GPS, IMU) into a text file that `--gps` then reads.

### 5. Run the tests

```bash
uv run pytest
```

## Usage

```bash
uv run main.py <video> [options]
```

### Arguments

| Argument | Description | Default |
|---|---|---|
| `video` | Path to input video file | *(required)* |
| `--lat` | GPS latitude of the first frame | `48.2658` |
| `--lon` | GPS longitude of the first frame | `25.9185` |
| `--output` | Output directory for map and log | `out/` |
| `--mpp` | Metres per pixel scale factor, calculated from FOV | `0.0385` |
| `--yaw` | Camera heading at first frame, degrees clockwise from North | `0.0` |
| `--flow` | Optical-flow algorithm: `lk`, `farneback`, or `raft` | `farneback` |
| `--raft-scale` | Input downscale factor for RAFT inference (`0.5` = half resolution, ~4× less memory); ignored for other algorithms | `0.5` |
| `--gps` | ExifTool telemetry file (`exiftool -ee`) for GPS-anchored trajectory | *(off)* |
| `--max-jump` | Remove trajectory spikes: interpolates over points where the step in and step out both exceed `FACTOR × median step`; `0` disables | `0` |
| `--smooth` | Gaussian smoothing of the rendered path in frames (σ); `0` disables | `0` |
| `--live` | Show live video + map overlay while processing (press `q` or `Esc` to quit) | *(off)* |

### Example

```bash
uv run main.py --live --gps data/video1.ee.txt --flow lk --mpp 0.0385 --yaw -135.20 data/video1.MP4
```

```
(vidtracker) ➜  vidtracker git:(main) ✗ uv run main.py --live --gps data/video1.ee.txt  --flow lk --mpp 0.0385 --yaw -135.20 data/video1.MP4 
[=========-o+o->                               ]  22.6% (4277/18888) | 02:02 elapsed |   32.9 ms/frame
```

### Runs

All runs on `data/video1.MP4` — 18 888 frames at 29.97 fps (630 s), DJI FC7303, 1920×1080, 50 m altitude. GPS anchoring via `data/video1.ee.txt`.
Start: 48.2628 N, 25.9140 E, yaw −135.2°, mpp 0.0385.

| Run | Algorithm | Smooth σ | Notes | Open map |
|---|---|---|---|---|
| `farneback+smooth.1` | Farneback (dense) | 5 | Fast; slight staircase artefacts at sharp turns due to integer-quantised flow | `open out/farneback+smooth.1/map_trajectory.html` |
| `lk+smooth15.1` | Lucas-Kanade (sparse, FB-check) | 15 | Cleaner corners than Farneback; heavier smoothing visibly rounds tight bends | `open out/lk+smooth15.1/map_trajectory.html` |
| `lk+smooth15.3` | Lucas-Kanade (sparse, FB-check) | 15 | Re-run of lk+smooth15.1 confirming result reproducibility | `open out/lk+smooth15.3/map_trajectory.html` |
| `lk+smooth20.1` | Lucas-Kanade (sparse, FB-check) | 20 | σ=20 over-smooths — short detours collapse into straight segments | `open out/lk+smooth20.1/map_trajectory.html` |
| `raft+smooth5.1` | RAFT-Small (deep, MPS) | 5 | Most accurate corners; ~8× slower than LK, requires torch+torchvision | `open out/raft+smooth5.1/map_trajectory.html` |

### Live map

Add `--live` to open a side-by-side OpenCV window while the video processes:

```bash
uv run main.py --live --gps data/video1.ee.txt --yaw -135.20 data/video1.MP4
```

The window shows two panels:

```
┌─────────────────────────┬──────────────────────────┐
│                         │   OSM tile map           │
│   Video frame           │   with growing path      │
│                         │   and direction arrow    │
├─────────────────────────┼──────────────────────────┤
│ Frame 04277  00:02:22   │ ● Start  ● Position      │
│ Lat +48.263  Lon +25.91 │ Zoom 15     ←  100 m    │
└─────────────────────────┴──────────────────────────┘
```

- The trajectory grows in real time.
- Press `q` or `Esc` to stop early — already-processed frames are still saved.
- OSM tiles are downloaded once at startup; an internet connection is required.
- The `--zoom` level controls tile resolution (default 15, ~4 m/px); higher values give more detail but download more tiles.

### Output

All output is written to the directory specified by `--output` (default `out/`):

| File | Description |
|---|---|
| `map_trajectory.html` | Interactive Folium map with start/end markers and trajectory polyline |
| `run_config.json` | All CLI arguments and video metadata saved at the start of each run |
| `trajectory.log` | Timestamped log of the run |
| `report.csv` | Per-frame statistics: frame index, cumulative x/y displacement, angle |

## Project structure

```
vidtracker/
├── main.py                          # Entry point and CLI
├── src/
│   ├── gps/
│   │   └── track.py                 # GpsTrack — ExifTool parser, GPS-anchored conversion
│   ├── video/
│   │   └── reader.py                # VideoReader — iterable OpenCV capture wrapper
│   ├── trajectory/
│   │   ├── estimator.py             # TrajectoryEstimator — abstract base class
│   │   ├── camera_motion.py         # CameraMotionEstimator — affine, stateful accumulator
│   │   ├── lucas_kanade.py          # LucasKanadeFlowEstimator — sparse LK with FB check
│   │   ├── farneback.py             # FarnebackFlowEstimator — dense Farneback flow
│   │   └── raft.py                  # RaftFlowEstimator — RAFT-Small deep flow (MPS/CUDA/CPU)
│   ├── visualization/
│   │   ├── coords.py                # build_coords — shared GPS conversion pipeline
│   │   ├── map.py                   # MapVisualizer — pixel trajectory → Folium HTML map
│   │   ├── live_map.py              # LiveMapVisualizer — real-time video + OSM overlay
│   │   └── progress.py              # ProgressBar — in-place terminal progress bar
│   ├── reporting/
│   │   └── reporter.py              # Reporter — buffered CSV writer
│   └── logging/
│       └── logger.py                # Logger — structured console + file logger
```

## How it works

1. **Feature detection** — Shi-Tomasi corners are detected in each frame.
2. **Optical flow** — Lucas-Kanade (sparse) or Farneback (dense) tracks corners between frames. Lucas-Kanade applies a forward-backward consistency check (< 0.5 px round-trip error) to drop unreliable matches.
3. **Affine decomposition** — `estimateAffinePartial2D` fits a similarity transform (rotation + translation, scale stripped to prevent drift) to the matched point pairs.
4. **Pose accumulation** — Transforms are composed into a cumulative camera pose.
5. **GPS anchoring** — When `--gps` is provided, the pixel-space trajectory is anchored to the nearest 1 Hz GPS fix that precedes each frame. Optical flow provides interpolation between GPS samples; drift is reset at every anchor.
6. **GPS projection** — Pixel displacements (relative to the last anchor) are scaled by `--mpp`, rotated by `--yaw`, and converted to latitude/longitude offsets.
7. **Map rendering** — A Folium HTML map is saved with a polyline, start marker (green), and end marker (red). The optional live view shows a side-by-side OpenCV window with a real-time OSM tile overlay and HUD.
