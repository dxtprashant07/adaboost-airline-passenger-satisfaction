"""
Centralized logging configuration for the project.

Use `configure_logging()` at program start to create file + console handlers,
then call `get_logger(__name__)` from modules to get a logger.
"""
import logging
import os
from typing import Optional


def configure_logging(
    log_dir: str = "reports",
    log_name: str = "run.log",
    file_level: int = logging.WARNING,
    console_level: int = logging.INFO,
    brief: bool = False,
) -> None:
    """Configure root logger to write to a file inside ``log_dir`` and to the console.

    Args:
        log_dir: directory to hold the log file
        log_name: filename for the log file
        file_level: logging level for the file handler
        console_level: logging level for the console handler
        brief: when True, use a shorter log format (less detail)

    This is idempotent: calling it multiple times won't add duplicate handlers.
    """
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_name)

    root = logging.getLogger()
    # If handlers already exist on the root logger, assume configuration done
    if root.handlers:
        return

    if brief:
        fmt = "%(levelname)s: %(message)s"
    else:
        fmt = "%(asctime)s %(levelname)s [%(name)s] %(message)s"

    formatter = logging.Formatter(fmt)

    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(file_level)
    fh.setFormatter(formatter)

    sh = logging.StreamHandler()
    sh.setLevel(console_level)
    sh.setFormatter(formatter)

    root.setLevel(min(file_level, console_level))
    root.addHandler(fh)
    root.addHandler(sh)

    # Create a dedicated 'special' logger that only writes explicit special messages
    # to a separate file. This keeps run.log minimal while allowing important
    # events to be saved persistently.
    special_logger = logging.getLogger("special")
    if not any(isinstance(h, logging.FileHandler) and getattr(h, 'baseFilename', None) == os.path.join(log_dir, "special.log") for h in special_logger.handlers):
        special_fh = logging.FileHandler(os.path.join(log_dir, "special.log"), mode="a", encoding="utf-8")
        special_fh.setLevel(logging.INFO)
        special_fh.setFormatter(formatter)
        special_logger.addHandler(special_fh)
        # Don't propagate so messages don't also get picked up by root handlers
        special_logger.propagate = False


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a logger with the given name (or root logger if name is None)."""
    return logging.getLogger(name)


def save_special(message: str, level: int = logging.INFO) -> None:
    """Write a one-off "special" message to `reports/special.log`.

    Use this for important events that you explicitly want persisted, e.g.
    'MODEL_SAVED: path', audit entries, or short run summaries. This keeps the
    main `run.log` clean while preserving the things you care about.
    """
    logger = logging.getLogger("special")
    # If configure_logging wasn't called, ensure the directory exists and write
    # a simple timestamped line as a fallback.
    if not logger.handlers:
        os.makedirs(os.path.dirname(os.path.abspath("reports/special.log")), exist_ok=True)
        with open(os.path.join("reports", "special.log"), "a", encoding="utf-8") as f:
            f.write(f"{logging.getLevelName(level)}: {message}\n")
        return

    logger.log(level, message)
