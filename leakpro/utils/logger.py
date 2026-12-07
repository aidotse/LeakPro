#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Module contains the function to setup the logger for the current run."""

import logging
import os


def setup_logger(name: str = "leakpro_log", level: int = logging.INFO) -> logging.Logger:
    """Sets up a common logger with a console handler initially.

    Args:
    ----
        name (str): The name of the logger.
        level (int): The logging level (e.g., logging.INFO).

    Returns:
    -------
        logging.Logger: Configured logger with a console handler.

    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    log_format = logging.Formatter("%(asctime)s %(levelname)-8s %(message)s")

    # Console handler for output to the console
    if not logger.hasHandlers():  # Ensure no duplicate handlers
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(log_format)
        logger.addHandler(console_handler)

    return logger

#: Marks the file handler ``add_file_handler`` attached, so a later call can replace it.
_AUDIT_LOG_HANDLER = "_leakpro_audit_log"


def add_file_handler(logger: logging.Logger, log_file_path: str) -> None:
    """Log to ``log_file_path``, replacing the file handler an earlier call attached.

    One audit runs at a time in a process, so only the current audit's log file receives log
    lines: earlier audits' logs do not collect later audits' messages (with their dataset and
    model paths), and their files are closed instead of staying open for the process's lifetime.

    Args:
    ----
        logger (logging.Logger): The logger instance to which the file handler will be added.
        log_file_path (str): The file path for the log file.

    """
    # Ensure the directory exists
    os.makedirs(os.path.dirname(log_file_path) or ".", exist_ok=True)
    path = os.path.abspath(log_file_path)

    kept = False
    for handler in list(logger.handlers):
        if not getattr(handler, _AUDIT_LOG_HANDLER, False):
            continue
        if not kept and handler.baseFilename == path:
            kept = True
            continue
        logger.removeHandler(handler)
        handler.close()
    if kept:
        return

    file_handler = logging.FileHandler(path)
    setattr(file_handler, _AUDIT_LOG_HANDLER, True)
    logger.addHandler(file_handler)

logger = setup_logger(name="leakpro")
