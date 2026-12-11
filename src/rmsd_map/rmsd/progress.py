#!/usr/bin/env python3
"""Progress display for streamed pair calculations.

The pipelines are generators that yield a chunk only once its results are on
the host, so the moment a chunk is yielded is the moment it is finished.
Progress is therefore counted outside them, by wrapping the stream:

    with progress_bar(M * (M - 1) // 2) as bar:
        for batch in track(distance_matrix_stream(...), bar, lambda b: len(b["i"])):
            ...

The display is a plain tqdm bar. Lasting timings of a kNN run go to its
manifest (knn_io).
"""

from tqdm import tqdm


def progress_bar(total, interval=5.0, *, unit="pair", **kwargs):
    """A tqdm bar for `total` units, redrawn at most every `interval` seconds."""
    return tqdm(total=total, unit=unit, unit_scale=True, mininterval=interval, **kwargs)


def track(stream, bar, count):
    """Yield the chunks of `stream`, adding count(chunk) to `bar` for each.

    bar: anything with update(n), e.g. progress_bar(...); None passes the
    stream through.
    """
    for chunk in stream:
        if bar is not None:
            bar.update(count(chunk))
        yield chunk
