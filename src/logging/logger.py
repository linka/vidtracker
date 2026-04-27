"""Project-wide logger wrapping :mod:`logging` with a consistent format.

Call ``Logger.configure(path)`` once at startup to attach a file handler; all
subsequently created :class:`Logger` instances share the same root configuration.
Each module creates its own named logger (e.g. ``Logger("vidtracker.gps.track")``)
so log output can be filtered by subsystem.
"""

import logging  # noqa: I001
from pathlib import Path


_FMT = logging.Formatter(
    fmt="%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


class Logger:
    """Named logger that propagates to the root handler configured via :meth:`configure`."""

    def __init__(self, name: str, level: int = logging.DEBUG):
        """Return a named logger that writes through the shared root handler.

        Args:
            name: Dotted logger name (e.g. ``"vidtracker.video.reader"``).
            level: Minimum severity for this logger; defaults to ``logging.DEBUG``.

        """
        self._logger = logging.getLogger(name)
        self._logger.setLevel(level)
        self._logger.propagate = True

    @classmethod
    def configure(cls, log_file: Path, level: int = logging.DEBUG) -> None:
        """Install a shared :class:`~logging.FileHandler` on the root logger.

        Must be called once at program startup before any log messages are emitted.
        All :class:`Logger` instances propagate to this handler automatically.

        Args:
            log_file: Path to the log file; parent directories are created if absent.
            level: Minimum severity to record; defaults to ``logging.DEBUG``.

        """
        root = logging.getLogger()
        root.setLevel(level)

        log_file.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_file, encoding="utf-8")
        handler.setLevel(level)
        handler.setFormatter(_FMT)
        root.addHandler(handler)

    def debug(self, msg: str, *args, **kwargs) -> None:
        """Emit a DEBUG-level message."""
        self._logger.debug(msg, *args, **kwargs)

    def info(self, msg: str, *args, **kwargs) -> None:
        """Emit an INFO-level message."""
        self._logger.info(msg, *args, **kwargs)

    def warning(self, msg: str, *args, **kwargs) -> None:
        """Emit a WARNING-level message."""
        self._logger.warning(msg, *args, **kwargs)

    def error(self, msg: str, *args, **kwargs) -> None:
        """Emit an ERROR-level message."""
        self._logger.error(msg, *args, **kwargs)

    def critical(self, msg: str, *args, **kwargs) -> None:
        """Emit a CRITICAL-level message."""
        self._logger.critical(msg, *args, **kwargs)

    def exception(self, msg: str, *args, **kwargs) -> None:
        """Emit an ERROR-level message with the current exception traceback attached."""
        self._logger.exception(msg, *args, **kwargs)
