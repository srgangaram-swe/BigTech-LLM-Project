"""Centralized logging configured with ``rich`` for readable, colorized output.

Use :func:`get_logger` everywhere instead of ``print``. The first call to
:func:`setup_logging` configures the root handler; subsequent calls are no-ops
unless ``force=True``.
"""

from __future__ import annotations

import logging
import os

from rich.logging import RichHandler

_CONFIGURED = False


def setup_logging(level: str | int | None = None, force: bool = False) -> None:
    """Install a single rich handler on the root logger."""
    global _CONFIGURED
    if _CONFIGURED and not force:
        return
    if level is None:
        level = os.environ.get("NEURO_LLM_LOGLEVEL", "INFO")
    handler = RichHandler(
        rich_tracebacks=True,
        show_path=False,
        markup=False,
        omit_repeated_times=False,
    )
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[handler],
        force=True,
    )
    # Quiet noisy third-party libraries.
    for noisy in ("matplotlib", "PIL", "h5py", "numba", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module logger, configuring logging on first use."""
    setup_logging()
    return logging.getLogger(name)
