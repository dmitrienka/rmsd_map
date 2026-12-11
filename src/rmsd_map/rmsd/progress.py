#!/usr/bin/env python3
"""Progress reports for streamed pair calculations.

The pipelines are generators that yield a chunk only once its results are on
the host, so the moment a chunk is yielded is the moment it is finished.
Progress is therefore counted outside them, by wrapping the stream:

    reporter = Reporter(total=M * (M - 1) // 2, interval=5)
    for batch in track(distance_matrix_stream(...), reporter, lambda b: len(b["i"])):
        ...

Times are completion times, the same for the dense and the kNN paths.
"""

import time
from datetime import datetime


def _duration(seconds):
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def _rate(per_second):
    for scale, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if per_second >= scale:
            return f"{per_second / scale:.1f}{suffix}"
    return f"{per_second:.0f}"


class Reporter:
    """Counts finished work and prints a line at most every `interval` seconds.

    A line is always printed when the count reaches `total`. interval=0
    prints on every update. Every update is also kept in `log_storage`
    (time, seconds since start, count), e.g. for benchmarks.
    """

    def __init__(self, total, interval=5.0, *, unit="pairs", out=print,
                 clock=time.monotonic):
        self.total = total
        self.interval = interval
        self.unit = unit
        self.out = out
        self.clock = clock
        self.start = clock()
        self.done = 0
        self.last_print = None
        self.log_storage = [{"Time": datetime.now(), "Time_relative": 0.0, "Done": 0}]

    def update(self, n):
        """Add n finished units; print a line if one is due."""
        self.done += n
        now = self.clock()
        elapsed = now - self.start
        self.log_storage.append({"Time": datetime.now(), "Time_relative": elapsed,
                                 "Done": self.done})
        finished = self.done >= self.total
        due = self.last_print is None or now - self.last_print >= self.interval
        if finished or due:
            self.last_print = now
            self.out(self.line(elapsed))

    def line(self, elapsed):
        width = len(f"{self.total:,}")
        text = f"{elapsed:9.1f}s  {self.done:>{width},}/{self.total:,}"
        if self.total > 0:
            text += f" ({100 * self.done / self.total:5.1f}%)"
        if elapsed > 0 and self.done > 0:
            rate = self.done / elapsed
            text += f"  {_rate(rate)} {self.unit}/s"
            if self.done < self.total:
                text += f"  ETA {_duration((self.total - self.done) / rate)}"
        return text


def track(stream, reporter, count):
    """Yield the chunks of `stream`, reporting count(chunk) units for each.

    reporter may be None, in which case the stream is passed through.
    """
    for chunk in stream:
        if reporter is not None:
            reporter.update(count(chunk))
        yield chunk
