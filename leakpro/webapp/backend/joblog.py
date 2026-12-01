"""Per-thread routing of job output to the job that produced it.

Training and audits run in worker threads of one process, so swapping the process-wide
``sys.stdout`` for one job (as the backend used to) also captured every other job's output. Instead,
:func:`install` replaces ``sys.stdout`` once, at startup, with a :class:`ThreadRoutedStream`. A worker
thread calls :func:`set_sink` with its job's log writer for the duration of the job; everything that
thread prints goes there, and output from any other thread goes to the original stdout.

``sys.stderr`` is left alone: tqdm progress bars write there, and as before they go to the server
console, not the job log (the training path reports progress with ``__PROGRESS__`` lines instead).

Threads that a job starts itself do not inherit the sink; their output goes to the server console.
"""

from __future__ import annotations

import io
import sys
import threading
from typing import Callable, Optional

Sink = Callable[[str], None]

_local = threading.local()


def set_sink(sink: Optional[Sink]) -> None:
    """Route this thread's stdout to ``sink`` (one call per non-empty line); ``None`` stops routing."""
    _local.sink = sink


def current_sink() -> Optional[Sink]:
    """The sink set for the calling thread, if any."""
    return getattr(_local, "sink", None)


class ThreadRoutedStream(io.TextIOBase):
    """A ``sys.stdout`` replacement that sends each thread's writes to that thread's sink."""

    def __init__(self, original: io.TextIOBase) -> None:
        super().__init__()
        self.original = original

    def write(self, s: str) -> int:
        """Send non-empty lines to the thread's sink, or write through to the original stream."""
        sink = current_sink()
        if sink is None:
            return self.original.write(s)
        for line in s.splitlines():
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


def install() -> None:
    """Replace ``sys.stdout`` with a :class:`ThreadRoutedStream` (idempotent)."""
    if not isinstance(sys.stdout, ThreadRoutedStream):
        sys.stdout = ThreadRoutedStream(sys.stdout)


def uninstall() -> None:
    """Restore the stream :func:`install` replaced, if it is still in place."""
    if isinstance(sys.stdout, ThreadRoutedStream):
        sys.stdout = sys.stdout.original
