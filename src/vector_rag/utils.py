"""
utils.py — Shared helpers for the vector_rag package.

Responsibilities
----------------
* Logging setup (call ``get_logger`` once per module).
* File-I/O helpers used across modules.
* Retry decorator skeleton for future network calls.
"""

from __future__ import annotations

import functools
import logging
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

from vector_rag import config

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

logging.basicConfig(format=_LOG_FORMAT, datefmt=_DATE_FORMAT)


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger configured at the level set in config."""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))
    return logger


# ---------------------------------------------------------------------------
# File-I/O helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: Path) -> Path:
    """Create ``path`` (and all parents) if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_text_safe(path: Path, encoding: str = "utf-8") -> str | None:
    """Read a text file; return ``None`` on any error (never raises)."""
    try:
        return path.read_text(encoding=encoding, errors="replace")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Retry decorator (skeleton — ready for future network calls)
# ---------------------------------------------------------------------------

F = TypeVar("F", bound=Callable[..., Any])


def retry(
    max_attempts: int = 3,
    delay_seconds: float = 1.0,
    exceptions: tuple[type[Exception], ...] = (Exception,),
) -> Callable[[F], F]:
    """Decorator: retry *func* up to *max_attempts* times on *exceptions*."""

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exc: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc
                    if attempt < max_attempts:
                        time.sleep(delay_seconds)
            raise last_exc  # type: ignore[misc]

        return wrapper  # type: ignore[return-value]

    return decorator
