#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#
"""Per-job logs: a broadcast buffer per job, and routing of output to the job that produced it.

**Routing.** Training and audits run in worker threads of one process, so swapping the process-wide
``sys.stdout`` for one job (as the backend used to) also captured every other job's output, and a
handler on the shared ``leakpro`` logger saw every job's records. Instead, :func:`install` sets up,
once at startup, a :class:`ThreadRoutedStream` as ``sys.stdout`` and one :class:`JobLogHandler` on
the ``leakpro`` logger. A worker thread calls :func:`set_sink` with its job's log writer for the
duration of the job; whatever that thread prints or logs goes there, and output from any other
thread goes to the server console / server log as usual.

``sys.stderr`` is left alone: tqdm progress bars write there, and as before they go to the server
console, not the job log (the training path reports progress with ``__PROGRESS__`` lines instead).

Threads that a job starts itself do not inherit the sink; their output goes to the server console.

**Broadcast.** :class:`JobLog` keeps the last ``LEAKPRO_WEBAPP_LOG_LINES`` lines of a job, each with a
sequence number. Every reader (WebSocket) keeps its own cursor, so several tabs on one job all get
every line, and a late reader gets the buffered history first. Lines are client-visible, so a log
made with ``job_dir`` passes each one through :func:`errors.redact_paths` as it is written: paths in
the job directory become relative, every other absolute path becomes ``<server path>``.
"""

from __future__ import annotations

import asyncio
import collections
import io
import itertools
import logging
import sys
import threading
from pathlib import Path
from typing import Callable, Optional, Union

from .errors import NoTracebackFormatter, path_redactor

Sink = Callable[[str], None]

_local = threading.local()


#: A partial line longer than this is sent to the sink without waiting for its newline.
MAX_PARTIAL_CHARS = 64 * 1024


def set_sink(sink: Optional[Sink]) -> None:
    """Route this thread's stdout to ``sink`` (one call per non-empty line); ``None`` stops routing.

    A partial line still buffered for the previous sink (output without a trailing newline) is
    sent to that sink first.
    """
    previous = current_sink()
    rest = getattr(_local, "partial", "")
    _local.partial = ""
    if previous is not None and rest.strip():
        previous(rest.strip())
    _local.sink = sink


def current_sink() -> Optional[Sink]:
    """The sink set for the calling thread, if any."""
    return getattr(_local, "sink", None)


class ThreadRoutedStream(io.TextIOBase):
    r"""A ``sys.stdout`` replacement that sends each thread's writes to that thread's sink.

    ``print("a", 1)`` arrives as several ``write`` calls ("a", " ", "1", "\n"), so text is buffered
    per thread and only complete lines go to the sink. Attributes this class does not define
    (``buffer``, ``reconfigure``, ``line_buffering``, ...) are those of the original stream.
    """

    def __init__(self, original: io.TextIOBase) -> None:
        super().__init__()
        self.original = original

    def __getattr__(self, name: str) -> object:
        """Delegate attributes this object does not have to the original stream."""
        if name == "original":  # not set yet (before __init__ sets it): never recurse
            raise AttributeError(name)
        return getattr(self.original, name)

    def write(self, s: str) -> int:
        """Send complete non-empty lines to the thread's sink, or write through to the original stream."""
        sink = current_sink()
        if sink is None:
            return self.original.write(s)
        lines = (getattr(_local, "partial", "") + s).splitlines(keepends=True)
        partial = ""
        if lines and lines[-1].splitlines()[0] == lines[-1]:  # the last line has no line break yet
            partial = lines.pop()
            if len(partial) > MAX_PARTIAL_CHARS:  # never buffer without bound
                lines.append(partial)
                partial = ""
        _local.partial = partial
        for line in lines:
            line = line.strip()
            if line:
                sink(line)
        return len(s)

    def flush(self) -> None:
        """Flush the original stream (a sink receives whole lines and needs no flushing)."""
        if current_sink() is None:
            self.original.flush()

    def writable(self) -> bool:  # noqa: D102
        return True

    def isatty(self) -> bool:  # noqa: D102
        return current_sink() is None and self.original.isatty()

    def fileno(self) -> int:  # noqa: D102
        return self.original.fileno()

    @property
    def encoding(self) -> str:  # noqa: D102
        return getattr(self.original, "encoding", "utf-8")


class JobLogHandler(logging.Handler):
    """Copies ``leakpro`` log records to the log of the job whose thread emitted them.

    Records from threads without a job sink are left to the other handlers (the server log).
    Records from ``leakpro.webapp.*`` are server-side diagnostics (e.g. the full traceback behind a
    client_error id) and never reach a job log; exception and stack text is never formatted,
    because job logs are client-visible. Both stay in the server log.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setFormatter(NoTracebackFormatter("%(asctime)s  %(levelname)-8s  %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D102
        sink = current_sink()
        if sink is None or record.name == "leakpro.webapp" or record.name.startswith("leakpro.webapp."):
            return
        try:
            sink(self.format(record))
        except Exception:  # noqa: BLE001 - logging must never raise into the caller
            self.handleError(record)


_handler: Optional[JobLogHandler] = None


def install() -> None:
    """Install the stdout router and the job log handler (idempotent)."""
    global _handler  # noqa: PLW0603
    if not isinstance(sys.stdout, ThreadRoutedStream):
        sys.stdout = ThreadRoutedStream(sys.stdout)
    if _handler is None:
        # Import first: setup_logger() only adds its console handler if the logger has none yet.
        import leakpro.utils.logger  # noqa: F401, PLC0415

        _handler = JobLogHandler()
        logging.getLogger("leakpro").addHandler(_handler)


def uninstall() -> None:
    """Undo :func:`install`: restore ``sys.stdout`` (if still ours) and remove the handler."""
    global _handler  # noqa: PLW0603
    if isinstance(sys.stdout, ThreadRoutedStream):
        sys.stdout = sys.stdout.original
    if _handler is not None:
        logging.getLogger("leakpro").removeHandler(_handler)
        _handler = None


class JobLog:
    """The live log of one job: a bounded buffer of numbered lines that any number of readers follow.

    Writers are worker threads (``append``, alias ``put``); readers keep a cursor (the next sequence
    number they want) and call :meth:`read`, then :meth:`wait_async` (WebSockets) or :meth:`wait`
    (threads) for more.
    """

    def __init__(self, maxlen: int, job_dir: Optional[Union[str, Path]] = None) -> None:
        self._lines: collections.deque[str] = collections.deque(maxlen=maxlen)
        # Every line is shown to clients: redact server paths (e.g. in core log messages) on the way in.
        self._redact = path_redactor(job_dir) if job_dir is not None else None
        self._next = 0  # sequence number of the next line appended
        self._cond = threading.Condition()
        self._async_waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()

    @property
    def seq(self) -> int:
        """Sequence number the next line will get: a cursor for "only lines from now on"."""
        with self._cond:
            return self._next

    def append(self, line: str) -> int:
        """Add a line (path-redacted if the log has a job_dir) and wake every waiting reader; returns its sequence number."""
        if self._redact is not None:
            line = self._redact(line)
        with self._cond:
            seq = self._next
            self._lines.append(line)
            self._next += 1
            self._cond.notify_all()
            waiters = list(self._async_waiters)
        for loop, event in waiters:
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:  # the reader's event loop is closed
                pass
        return seq

    put = append

    def read(self, cursor: int) -> tuple[list[str], int, int]:
        """Return ``(lines, next_cursor, dropped)``: the lines from ``cursor`` on that are still buffered.

        ``dropped`` counts lines at or after ``cursor`` that already fell out of the buffer.
        """
        with self._cond:
            first = self._next - len(self._lines)
            start = max(cursor, first)
            lines = list(itertools.islice(self._lines, start - first, None)) if start < self._next else []
            return lines, self._next, max(0, first - max(cursor, 0))

    def wait(self, cursor: int, timeout: float) -> bool:
        """Block until a line at or after ``cursor`` exists (True) or ``timeout`` passes (False)."""
        with self._cond:
            return self._cond.wait_for(lambda: self._next > cursor, timeout)

    async def wait_async(self, cursor: int, timeout: float) -> bool:
        """Like :meth:`wait`, without blocking the event loop."""
        loop = asyncio.get_running_loop()
        event = asyncio.Event()
        key = (loop, event)
        with self._cond:
            if self._next > cursor:
                return True
            self._async_waiters.add(key)
        try:
            await asyncio.wait_for(event.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False
        finally:
            with self._cond:
                self._async_waiters.discard(key)
