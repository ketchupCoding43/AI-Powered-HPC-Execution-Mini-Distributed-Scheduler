from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

from logging_ctx import get_run_id


class RunIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        record.run_id = get_run_id() or "-"
        return True


class InMemoryLogHandler(logging.Handler):
    def __init__(self, capacity: int = 4000) -> None:
        super().__init__()
        self.capacity = capacity
        self._records: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            item = {
                "created": record.created,
                "level": record.levelname,
                "logger": record.name,
                "run_id": getattr(record, "run_id", "-"),
                "message": self.format(record),
            }
        except Exception:
            return

        self._records.append(item)
        if len(self._records) > self.capacity:
            overflow = len(self._records) - self.capacity
            del self._records[:overflow]

    def snapshot(self) -> list[dict]:
        return list(self._records)


_memory_handler: InMemoryLogHandler | None = None


def get_memory_handler() -> InMemoryLogHandler | None:
    return _memory_handler


def configure_logging() -> None:
    global _memory_handler
    if _memory_handler is not None:
        return

    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, log_level, logging.INFO)

    root = logging.getLogger()
    root.setLevel(level)

    fmt = logging.Formatter(
        fmt="%(asctime)s %(levelname)s [%(run_id)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    run_filter = RunIdFilter()

    logs_dir = Path(os.getenv("LOG_DIR", "logs"))
    logs_dir.mkdir(parents=True, exist_ok=True)
    file_path = logs_dir / "app.log"

    file_handler = RotatingFileHandler(
        filename=str(file_path),
        maxBytes=int(os.getenv("LOG_MAX_BYTES", str(2 * 1024 * 1024))),
        backupCount=int(os.getenv("LOG_BACKUP_COUNT", "3")),
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(fmt)
    file_handler.addFilter(run_filter)

    _memory_handler = InMemoryLogHandler(capacity=int(os.getenv("LOG_MEMORY_CAP", "4000")))
    _memory_handler.setLevel(level)
    _memory_handler.setFormatter(fmt)
    _memory_handler.addFilter(run_filter)

    # Avoid duplicate handlers on reloads
    root.handlers = []
    root.addHandler(file_handler)
    root.addHandler(_memory_handler)

