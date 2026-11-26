"""Centralized logging configuration for training, evaluation, and API serving."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"


class _JsonFormatter(logging.Formatter):
    """Structured JSON line formatter for production API and pipeline logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _resolve_level(level: Union[int, str, None]) -> int:
    raw = os.getenv("BONEGUARD_LOG_LEVEL") if level is None else level
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        candidate = logging.getLevelName(raw.strip().upper())
        if isinstance(candidate, int):
            return candidate
    return logging.INFO


def get_logger(
    name: str = "boneguard",
    level: Optional[Union[int, str]] = None,
    log_file: Optional[Union[str, Path]] = None,
    json_format: bool = False,
) -> logging.Logger:
    """Return a configured logger without duplicating handlers across repeated calls."""
    resolved_level = _resolve_level(level)
    logger = logging.getLogger(name)
    logger.setLevel(resolved_level)
    logger.propagate = False

    formatter: logging.Formatter = (
        _JsonFormatter() if json_format else logging.Formatter(_DEFAULT_FORMAT, datefmt=_DEFAULT_DATEFMT)
    )

    if not logger.handlers:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(resolved_level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if log_file is not None:
        target_path = Path(log_file).resolve()
        existing_files = {
            Path(getattr(h, "baseFilename", "")).resolve()
            for h in logger.handlers
            if isinstance(h, logging.FileHandler)
        }
        if target_path not in existing_files:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(target_path, encoding="utf-8")
            file_handler.setLevel(resolved_level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


def configure_logging(
    level: Optional[Union[int, str]] = None,
    log_dir: Optional[Union[str, Path]] = None,
    log_filename: Optional[str] = None,
    json_format: bool = False,
) -> logging.Logger:
    """Configure the root ``boneguard`` logger and optional file sink."""
    log_path: Optional[Path] = None
    if log_dir is not None:
        filename = log_filename or "boneguard.log"
        log_path = Path(log_dir) / filename

    return get_logger(
        name="boneguard",
        level=level,
        log_file=log_path,
        json_format=json_format,
    )
