"""RAFT-Small deep optical-flow estimator implementing :class:`TrajectoryEstimator`.

Uses torchvision's pretrained RAFT-Small model to produce a dense flow field,
then samples it at Shi-Tomasi corner locations — the same sparse-from-dense
strategy as :class:`~src.trajectory.farneback.FarnebackFlowEstimator` — so the
output is drop-in compatible with :class:`~src.trajectory.camera_motion.CameraMotionEstimator`.

Device priority: MPS (Apple Silicon) → CUDA → CPU.  On an M2 MacBook,
RAFT-Small runs at roughly 8–12 fps at 1080p via MPS; downscaling to half
resolution doubles throughput at negligible quality cost.

Requires ``torch`` and ``torchvision``::

    uv add torch torchvision
"""

from __future__ import annotations

import cv2
import numpy as np

try:
    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

from src.logging.logger import Logger
from src.trajectory.estimator import TrajectoryEstimator

_log = Logger("vidtracker.trajectory.raft")


def _best_device() -> "torch.device":
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class RaftFlowEstimator(TrajectoryEstimator):
    """RAFT-Small optical-flow implementation of :class:`TrajectoryEstimator`.

    Runs the full RAFT-Small network each frame to produce a dense flow field,
    then samples it at Shi-Tomasi corner locations (or at supplied *prev_pts*)
    to return ``(N, 1, 2)`` point correspondences.
    """

    def __init__(
        self,
        device: str | None = None,
        max_corners: int = 200,
        quality_level: float = 0.3,
        min_distance: int = 7,
        block_size: int = 7,
        max_flow_px: float = 50.0,
        scale: float = 0.5,
    ):
        """Initialise RAFT-Small and load pretrained weights.

        Args:
            device: Torch device string (``"mps"``, ``"cuda"``, ``"cpu"``).
                Auto-detected when ``None``: prefers MPS → CUDA → CPU.
            max_corners: Maximum Shi-Tomasi corners sampled from the dense field.
            quality_level: Minimum corner quality relative to the strongest corner.
            min_distance: Minimum pixel spacing between sampled corners.
            block_size: Neighbourhood size for Shi-Tomasi corner response.
            max_flow_px: Flow vectors with magnitude above this threshold are
                discarded before returning correspondences.
            scale: Input downscale factor applied before inference and undone
                afterwards.  ``0.5`` (default) halves each dimension, reducing
                the 4D correlation volume to ~¼ its full-resolution size and
                keeping peak memory under 512 MB on M2.

        Raises:
            ImportError: If ``torch`` or ``torchvision`` are not installed.

        """
        if not _TORCH_AVAILABLE:
            raise ImportError(
                "torch and torchvision are required for RaftFlowEstimator. "
                "Install with: uv add torch torchvision"
            )

        self._device = torch.device(device) if device else _best_device()
        self._max_corners = max_corners
        self._quality_level = quality_level
        self._min_distance = min_distance
        self._block_size = block_size
        self._max_flow_px = max_flow_px
        self._scale = scale
        self._call_count: int = 0

        weights = Raft_Small_Weights.DEFAULT
        self._transforms = weights.transforms()
        self._model = raft_small(weights=weights, progress=False).to(self._device).eval()
        _log.info("RAFT-Small loaded on %s (scale=%.2f).", self._device, self._scale)

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _run_raft(self, prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray:
        """Return a ``(H, W, 2)`` flow field in original-frame coordinates."""
        orig_h, orig_w = gray.shape[:2]

        if self._scale != 1.0:
            new_w = max(1, int(orig_w * self._scale))
            new_h = max(1, int(orig_h * self._scale))
            prev_gray = cv2.resize(prev_gray, (new_w, new_h))
            gray = cv2.resize(gray, (new_w, new_h))

        # Grayscale → 3-channel uint8 → (1, 3, H, W) tensor
        prev_rgb = cv2.cvtColor(prev_gray, cv2.COLOR_GRAY2RGB)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        t1 = torch.from_numpy(prev_rgb).permute(2, 0, 1).unsqueeze(0)
        t2 = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)

        t1, t2 = self._transforms(t1, t2)
        t1, t2 = t1.to(self._device), t2.to(self._device)

        # RAFT requires H and W to be divisible by 8; pad if needed.
        in_h, in_w = t1.shape[-2], t1.shape[-1]
        pad_h = (8 - in_h % 8) % 8
        pad_w = (8 - in_w % 8) % 8
        if pad_h or pad_w:
            t1 = torch.nn.functional.pad(t1, [0, pad_w, 0, pad_h])
            t2 = torch.nn.functional.pad(t2, [0, pad_w, 0, pad_h])

        with torch.no_grad():
            flows = self._model(t1, t2)

        # Crop padded dimensions, convert (1, 2, H, W) → (H, W, 2)
        flow = flows[-1][0, :, :in_h, :in_w].cpu().numpy().transpose(1, 2, 0)

        if self._scale != 1.0:
            flow = cv2.resize(flow, (orig_w, orig_h)) / self._scale

        return flow

    # ------------------------------------------------------------------
    # public interface
    # ------------------------------------------------------------------

    def track(
        self,
        gray: np.ndarray,
        prev_gray: np.ndarray,
        prev_pts: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run RAFT-Small and return sparse point correspondences.

        Args:
            gray: Current grayscale frame.
            prev_gray: Previous grayscale frame.
            prev_pts: Points to sample of shape ``(N, 1, 2)``; re-detected from
                *prev_gray* via Shi-Tomasi when ``None``.

        Returns:
            Tuple ``(prev_pts, next_pts)`` of shape ``(M, 1, 2)`` each, after
            dropping vectors whose magnitude exceeds *max_flow_px*.
            Both arrays are empty when no features are found.

        """
        flow = self._run_raft(prev_gray, gray)

        if prev_pts is None:
            prev_pts = cv2.goodFeaturesToTrack(
                prev_gray, self._max_corners, self._quality_level,
                self._min_distance, None, None, self._block_size,
            )
        if prev_pts is None:
            _log.debug("No features detected in previous frame.")
            empty = np.empty((0, 1, 2), dtype=np.float32)
            return empty, empty

        pts = prev_pts.reshape(-1, 2)
        h, w = flow.shape[:2]
        xi = np.clip(pts[:, 0].astype(np.int32), 0, w - 1)
        yi = np.clip(pts[:, 1].astype(np.int32), 0, h - 1)

        dx = flow[yi, xi, 0]
        dy = flow[yi, xi, 1]
        mag = np.hypot(dx, dy)
        valid = mag <= self._max_flow_px

        self._call_count += 1
        if self._call_count % 100 == 0:
            _log.debug(
                "RAFT [frame %d]: %d / %d points within %.0f px threshold.",
                self._call_count, int(valid.sum()), len(pts), self._max_flow_px,
            )

        next_pts = (pts + np.stack([dx, dy], axis=1)).astype(np.float32).reshape(-1, 1, 2)
        return prev_pts[valid], next_pts[valid]

    def estimate(self, frame: np.ndarray, prev_frame: np.ndarray) -> np.ndarray:
        """Compute the dense RAFT flow field between two BGR frames.

        Args:
            frame: Current BGR frame.
            prev_frame: Previous BGR frame.

        Returns:
            Float32 array of shape ``(H * W, 2)`` with ``(dx, dy)`` per pixel.

        """
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return self._run_raft(prev_gray, gray).reshape(-1, 2)
