"""CSV reporter that buffers per-frame statistics and flushes them periodically to disk.

Writes ``frame_idx, cum_x, cum_y, angle_deg`` rows to ``report.csv`` inside the
configured output directory.  Rows are batched in memory and flushed every 200
frames to avoid a system-call on every frame while keeping memory use bounded.
The final flush happens on context-manager exit.
"""

import csv
from pathlib import Path

from src.logging.logger import Logger

_log = Logger("vidtracker.reporting.reporter")

# Flush to disk every N rows to avoid excessive I/O overhead while still
# preserving intermediate results in case of crashes.
_FLUSH_INTERVAL = 200
_DEFAUL_FILENAME = "report.csv"


class Reporter:
    """Accumulates per-frame statistics and periodically flushes them to a CSV file."""

    def __init__(
        self,
        results_dir: Path,
        filename: str = _DEFAUL_FILENAME,
        flush_interval: int = _FLUSH_INTERVAL,
    ):
        """Accumulate per-frame stats and flush to CSV every *flush_interval* rows.

        Args:
            results_dir: Directory where the CSV is written; created if absent.
            filename: (optional) Name of the output CSV file.
            flush_interval: (optional) Number of rows buffered before flushing to disk.

        """
        self._flush_interval: int = flush_interval
        self._rows: list[dict] = []
        self._fieldnames: list[str] | None = None

        results_dir.mkdir(parents=True, exist_ok=True)
        self._path = results_dir / filename
        _log.info("Reporter writing to %s (flush every %d rows).", self._path, flush_interval)

    def record(self, frame: int, dx: float, dy: float, **stats) -> None:
        """Append one row of stats.

        Args:
            frame: Frame index.
            dx: Horizontal displacement in pixels.
            dy: Vertical displacement in pixels.
            **stats: Any additional scalar metrics (e.g. ``angle=1.2``, ``n_points=80``).

        """
        row: dict[str, float | int] = {"frame": frame, "dx": dx, "dy": dy, **stats}

        if self._fieldnames is None:
            self._fieldnames = list(row.keys())

        self._rows.append(row)

        if len(self._rows) >= self._flush_interval:
            self.flush()

    def flush(self) -> None:
        """Write all buffered rows to disk and clear the buffer."""
        if not self._rows:
            return

        write_header = not self._path.exists()

        with self._path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerows(self._rows)

        _log.debug("Flushed %d rows to %s.", len(self._rows), self._path)
        self._rows.clear()

    def close(self) -> None:
        """Flush any remaining buffered rows."""
        self.flush()

    def __enter__(self):
        """Return self to support use as a context manager."""
        return self

    def __exit__(self, *_):
        """Flush remaining rows on context exit."""
        self.close()
