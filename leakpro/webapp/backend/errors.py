#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Client-safe error text for the webapp backend.

What a client is shown when something fails:

- ``client_error``: ``"<context>: <ExceptionType>: <message> (error id <id>)"``. The message is
  ``str(exc)`` with absolute paths inside the job directory made relative to it
  (``models/m1/arch.py``), every other absolute path (POSIX or Windows, including
  ``site-packages``) replaced by ``<server path>``, newlines collapsed and the text cut to
  :data:`MAX_MESSAGE_CHARS` characters. An empty message is left out.
- ``user_code_traceback``: for failures inside uploaded code (``arch.py``, ``handler.py``,
  ``dataset_handler.py``), only the traceback frames that lie inside the job directory, with
  relative paths, followed by the cleaned exception line. Without such a frame it falls back to
  the ``client_error`` form.

The full traceback is never returned. Both helpers log it server-side (logger
``leakpro.webapp``) together with the error id, so an operator can match what the UI shows to the
server log.

This module has no side effects on import: the ``/check`` subprocess imports
:func:`format_user_traceback` from it to clean the traceback before it leaves the subprocess.
"""

from __future__ import annotations

import contextlib
import logging
import re
import secrets
import traceback
from pathlib import Path
from typing import Callable, Iterable, Optional, Union

_logger = logging.getLogger("leakpro.webapp")

#: Longest exception message (after cleaning) included in a client-visible error.
MAX_MESSAGE_CHARS = 500

#: Replacement for an absolute path outside the job directory.
SERVER_PATH = "<server path>"

PathLike = Union[str, Path]

# An absolute POSIX path: a "/" that starts a token (start of text, after whitespace, a quote, a
# bracket, "=" or ","), followed by path characters. The lookbehind keeps URLs
# ("https://host/a/b"), relative paths ("a/b") and fractions ("1/2") intact; the lookahead (a name
# character right after the "/", or after "//") keeps the operators "/" and "//" in messages such
# as "unsupported operand type(s) for /: 'str' and 'int'" intact.
_POSIX_PATH = re.compile(r"(?<![\w.~:/\\-])/(?=/?[\w.~$@+-])[^\s'\"`<>|,;()\[\]{}]*")
# A Windows drive path ("C:\Users\x" or "C:/Users/x"), not preceded by a word character.
_WINDOWS_PATH = re.compile(r"(?<![\w])[A-Za-z]:[\\/][^\s'\"`<>|,;()\[\]{}]*")
_WHITESPACE = re.compile(r"\s+")


class NoTracebackFormatter(logging.Formatter):
    """A formatter that never includes exception or stack text, for client-visible log streams.

    ``logging.Formatter.format`` appends ``record.exc_text`` even when another handler (the server
    log) filled it in first, so the traceback fields are cleared for the duration of the call.
    """

    def format(self, record: logging.LogRecord) -> str:  # noqa: D102
        saved = record.exc_info, record.exc_text, record.stack_info
        record.exc_info = record.exc_text = record.stack_info = None
        try:
            return super().format(record)
        finally:
            record.exc_info, record.exc_text, record.stack_info = saved


def new_error_id() -> str:
    """Return a short random id that ties a client-visible error to its server log record."""
    return secrets.token_hex(3)


def _dir_prefixes(job_dir: Optional[PathLike]) -> list[str]:
    """Spellings of ``job_dir`` that may appear in messages (as given and resolved), longest first."""
    if job_dir is None:
        return []
    spellings = {str(Path(job_dir))}
    with contextlib.suppress(OSError):
        spellings.add(str(Path(job_dir).resolve()))
    return sorted((s.rstrip("/\\") for s in spellings if s not in ("", "/")), key=len, reverse=True)


def _redact(text: str, prefixes: Iterable[str]) -> str:
    for prefix in prefixes:
        # "<job_dir>/models/m1/arch.py" -> "models/m1/arch.py"; the bare job dir -> "."
        text = re.sub(re.escape(prefix) + r"[\\/]", "", text)
        text = re.sub(re.escape(prefix) + r"(?![\w.-])", ".", text)
    text = _WINDOWS_PATH.sub(SERVER_PATH, text)
    return _POSIX_PATH.sub(SERVER_PATH, text)


def redact_paths(text: str, job_dir: Optional[PathLike] = None) -> str:
    """Make paths in ``text`` safe to show a client.

    Paths inside ``job_dir`` become relative to it; any other absolute path becomes
    :data:`SERVER_PATH`. Nothing else is changed.
    """
    return _redact(text, _dir_prefixes(job_dir))


def path_redactor(job_dir: Optional[PathLike]) -> Callable[[str], str]:
    """:func:`redact_paths` for many texts about one job: the job directory is resolved only once."""
    prefixes = _dir_prefixes(job_dir)
    return lambda text: _redact(text, prefixes)


def clean_message(text: str, job_dir: Optional[PathLike] = None, limit: int = MAX_MESSAGE_CHARS) -> str:
    """Redact paths, collapse whitespace and newlines, and truncate to ``limit`` characters."""
    cleaned = _WHITESPACE.sub(" ", redact_paths(str(text), job_dir)).strip()
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 1].rstrip() + "…"
    return cleaned


def describe_exception(exc: BaseException, job_dir: Optional[PathLike] = None) -> str:
    """``"<ExceptionType>: <cleaned message>"`` (just the type for an empty message), without logging.

    For expected, routine failures whose message is the whole story; use :func:`client_error` when
    the traceback should be kept in the server log.
    """
    message = clean_message(str(exc), job_dir)
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


_exception_line = describe_exception


def _inside(filename: str, job_dir: Path, exclude: set[Path]) -> Optional[str]:
    """Return ``filename`` relative to ``job_dir`` if it lies inside it (and is not excluded)."""
    try:
        path = Path(filename).resolve()
        if path in exclude:
            return None
        return path.relative_to(job_dir).as_posix()
    except (OSError, ValueError):
        return None


def format_user_traceback(exc: BaseException, job_dir: PathLike,
                          exclude: Iterable[PathLike] = ()) -> Optional[str]:
    """Return the traceback of ``exc`` restricted to frames inside ``job_dir``, or None if there are none.

    Each kept frame is shown with its path relative to ``job_dir``, line number, function and source
    line, followed by the cleaned exception line. Files in ``exclude`` (e.g. a helper script the
    server itself wrote into the job directory) are never shown.
    """
    root = Path(job_dir).resolve()
    skip = {Path(p).resolve() for p in exclude}
    lines = []
    for frame in traceback.extract_tb(exc.__traceback__):
        rel = _inside(frame.filename, root, skip)
        if rel is None:
            continue
        lines.append(f'  File "{rel}", line {frame.lineno}, in {frame.name}')
        if frame.line:
            lines.append(f"    {redact_paths(frame.line.strip(), job_dir)}")
    if not lines:
        return None
    return "\n".join(["Traceback (your code only):", *lines, _exception_line(exc, job_dir)])


def client_error(exc: BaseException, context: str, job_dir: Optional[PathLike] = None,
                 error_id: Optional[str] = None) -> str:
    """Log ``exc`` with its full traceback server-side and return a client-safe one-line description.

    The result is ``"<context>: <ExceptionType>: <cleaned message> (error id <id>)"``; see the module
    docstring for what cleaning removes.
    """
    eid = error_id or new_error_id()
    _logger.error("%s (error id %s)", context, eid, exc_info=exc)
    return f"{context}: {_exception_line(exc, job_dir)} (error id {eid})"


def user_code_traceback(exc: BaseException, job_dir: PathLike, context: str,
                        exclude: Iterable[PathLike] = (), error_id: Optional[str] = None,
                        log: bool = True) -> str:
    """Client-safe report of a failure in uploaded code: only the frames inside ``job_dir``.

    Logs the full traceback server-side with an error id (``log=False`` when the caller already
    logged it under ``error_id``). Falls back to :func:`client_error`'s one-line form when no frame
    lies inside ``job_dir`` (the failure was in library code).
    """
    eid = error_id or new_error_id()
    if log:
        _logger.error("%s (error id %s)", context, eid, exc_info=exc)
    user_tb = format_user_traceback(exc, job_dir, exclude)
    if user_tb is None:
        return f"{context}: {_exception_line(exc, job_dir)} (error id {eid})"
    return f"{context} (error id {eid})\n{user_tb}"
