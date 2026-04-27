r"""Terminal progress bar with an ASCII drone as the moving cursor.

Renders an in-place bar (``\r`` overwrite) showing percentage, current/total
frame counts, elapsed time, and milliseconds per frame.  The drone glyph
(``-o+o->``) crawls along the bar as processing advances.  Used as a context
manager; the bar is cleared on exit so subsequent log lines are not obscured.
"""

import sys  # noqa: I001
import time


_DRONE: str = "-o+o->"
_BAR_WIDTH: int = 40


def _fmt_duration(seconds: float) -> str:
    """Format *seconds* as ``mm:ss`` or ``h:mm:ss`` for display."""
    s: int = int(seconds)
    h, remainder = divmod(s, 3600)
    m, sec = divmod(remainder, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


class ProgressBar:
    """In-place terminal progress bar driven by frame count.

    Renders a single line overwritten on each :meth:`update` call::

        [========-o+o->        ]  42.0% (420/1000) | 00:12 elapsed | 28.5 ms/frame
    """

    def __init__(self, total: int, bar_width: int = _BAR_WIDTH) -> None:
        """Initialise the progress bar and start the elapsed-time clock.

        Args:
            total: Total number of steps (frames). Pass 0 to render without a total.
            bar_width: Character width of the filled/empty track (excluding brackets).

        """
        self._total: int = total
        self._bar_width: int = bar_width
        self._start: float = time.perf_counter()
        self._last_time: float = self._start
        self._last_frame: int = 0

    def update(self, current: int) -> None:
        """Redraw the bar for *current* completed steps.

        Args:
            current: Number of steps completed so far.

        """
        now: float = time.perf_counter()
        elapsed: float = now - self._start
        frames_since_last: int = current - self._last_frame
        time_since_last: float = now - self._last_time
        ms_per_frame: float = (
            time_since_last / frames_since_last * 1000 if frames_since_last else 0.0
        )

        self._last_time = now
        self._last_frame = current

        if self._total > 0:
            pct: float = min(current / self._total, 1.0)
            filled: int = int(self._bar_width * pct)
            track: str = "=" * filled + _DRONE + " " * max(self._bar_width - filled, 0)
            progress_label: str = f"{pct * 100:5.1f}% ({current}/{self._total})"
        else:
            track = _DRONE + " " * self._bar_width
            progress_label = f"{current} frames"

        timing_label: str = f"{_fmt_duration(elapsed)} elapsed | {ms_per_frame:6.1f} ms/frame"
        sys.stdout.write(f"\r[{track}] {progress_label} | {timing_label}")
        sys.stdout.flush()

    def close(self) -> None:
        """Print total elapsed time and advance past the progress line."""
        total_elapsed: float = time.perf_counter() - self._start
        avg_ms: float = (total_elapsed / self._last_frame * 1000) if self._last_frame else 0.0
        sys.stdout.write(
            f"\nDone — {_fmt_duration(total_elapsed)} total | {avg_ms:.1f} ms/frame avg\n"
        )
        sys.stdout.flush()

    def __enter__(self) -> "ProgressBar":
        """Return self to support use as a context manager."""
        return self

    def __exit__(self, *_: object) -> None:
        """Finalize the progress bar on context exit."""
        self.close()
