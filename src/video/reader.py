"""Iterable video reader wrapping OpenCV's VideoCapture.

Exposes the capture as a context manager and a Python iterator so callers can
use a plain ``for frame in reader`` loop.  Metadata (fps, frame count) is
available immediately after opening; frames are decoded lazily on each iteration.
"""

import cv2
import numpy as np

from src.logging.logger import Logger

_log = Logger("vidtracker.video.reader")


class VideoReader:
    """Iterable wrapper around :class:`cv2.VideoCapture` with context-manager support."""

    def __init__(self, path: str):
        """Open the video at *path*; raise :exc:`IOError` if it cannot be read."""
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise OSError(f"Cannot open video: {path}")
        _log.info("Opened %s — %dx%d @ %.2f fps, %d frames",
                  path, self.width, self.height, self.fps, self.frame_count)

    @property
    def fps(self) -> float:
        """Frames per second reported by the video container."""
        return self._cap.get(cv2.CAP_PROP_FPS)

    @property
    def frame_count(self) -> int:
        """Total number of frames in the video (may be approximate for some containers)."""
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    @property
    def width(self) -> int:
        """Frame width in pixels."""
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        """Frame height in pixels."""
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read(self) -> np.ndarray | None:
        """Read and return the next BGR frame, or ``None`` at end of stream."""
        ret, frame = self._cap.read()
        return frame if ret else None

    def __iter__(self):
        """Return self so the instance can be used directly in a for-loop."""
        return self

    def __next__(self) -> np.ndarray:
        """Return the next frame, or raise :exc:`StopIteration` at end of stream."""
        frame = self.read()
        if frame is None:
            raise StopIteration
        return frame

    def release(self) -> None:
        """Release the underlying :class:`cv2.VideoCapture` and free its resources."""
        self._cap.release()
        _log.debug("VideoCapture released.")

    def __enter__(self):
        """Return self to support use as a context manager."""
        return self

    def __exit__(self, *_):
        """Release the underlying capture on context exit."""
        self.release()
