#!/usr/bin/env python3
"""On-disk kNN results: one directory per run and a manifest per prefix.

For output prefix DIR/NAME:

    DIR/NAME.knn.json             manifest: the live run's directory, parameters, timing
    DIR/NAME.knn.d/run-.../       one run: dist.npy, idx.npy, names.npy

Publishing is create, write, publish: a run makes a unique directory
(tempfile.mkdtemp), writes and flushes its arrays there, then writes the
manifest to a temporary sibling and atomically replaces NAME.knn.json.
That replace is the only publication step; until it succeeds, readers see
the previous result. A run that fails before it removes its directory.

Old run directories are kept; remove them when the space is needed. One
writer per prefix at a time: concurrent runs with the same output prefix
are not supported.
"""

import json
import os
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np


def manifest_path(prefix):
    return Path(f"{prefix}.knn.json")


def runs_dir(prefix):
    return Path(f"{prefix}.knn.d")


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_knn_run(prefix, names, blocks, k, dtype, meta):
    """Write one kNN run and publish it; return the manifest path.

    names: (M,) fragment IDs. blocks: iterable of (row_start, dist, idx) as
    knn_stream yields them: contiguous, in order, each dist and idx of shape
    (rows, k), covering all M rows. meta: dict of run parameters, stored in
    the manifest with the run directory ("generation") and timing (wall
    clock to the arrays being complete, and to the first block, which
    includes compilation). An exception before the manifest is replaced
    removes this run's directory and re-raises.
    """
    prefix = Path(prefix)
    M = len(names)
    started_at, t0 = _now(), time.perf_counter()
    first_block = None
    runs = runs_dir(prefix)
    runs.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=f"run-{datetime.now():%Y%m%dT%H%M%S}-", dir=runs))
    manifest = manifest_path(prefix)
    tmp_manifest = manifest.with_name(f"{manifest.name}.{folder.name}.tmp")
    try:
        dist = np.lib.format.open_memmap(folder / "dist.npy", mode="w+", dtype=dtype, shape=(M, k))
        idx = np.lib.format.open_memmap(folder / "idx.npy", mode="w+", dtype=np.int32, shape=(M, k))
        filled = 0
        for start, d, i in blocks:
            if first_block is None:
                first_block = time.perf_counter() - t0
            n = len(d)
            if start != filled or n < 1 or filled + n > M:
                raise RuntimeError(f"kNN block for rows {start}..{start + n - 1} does not "
                                   f"continue rows 0..{filled - 1} of {M}")
            if np.shape(d) != (n, k) or np.shape(i) != (n, k):
                raise RuntimeError(f"kNN block shapes {np.shape(d)}, {np.shape(i)}; "
                                   f"expected ({n}, {k})")
            dist[start:start + n] = d
            idx[start:start + n] = i
            filled += n
        if filled != M:
            raise RuntimeError(f"kNN stream ended after {filled} of {M} rows")
        dist.flush()
        idx.flush()
        del dist, idx
        np.save(folder / "names.npy", np.asarray(names))
        record = {
            **meta,
            "generation": f"{runs.name}/{folder.name}",
            "timing": {
                "started_at": started_at,
                "finished_at": _now(),
                "wall_seconds": round(time.perf_counter() - t0, 3),
                "first_block_seconds": None if first_block is None else round(first_block, 3),
            },
        }
        tmp_manifest.write_text(json.dumps(record, indent=2) + "\n")
    except BaseException:
        tmp_manifest.unlink(missing_ok=True)
        shutil.rmtree(folder, ignore_errors=True)
        raise
    # Publication. From here on the directory is left alone: if the replace
    # is interrupted, the manifest names either the previous run or this one,
    # both complete.
    os.replace(tmp_manifest, manifest)
    return manifest


def load_knn(prefix_or_manifest, mmap_mode="r"):
    """The run a manifest describes: dict with names, dist, idx and meta.

    Accepts the output prefix or the path of PREFIX.knn.json. dist and idx
    are memory-mapped with `mmap_mode` (None loads them into memory).
    """
    path = Path(prefix_or_manifest)
    if not path.name.endswith(".knn.json"):
        path = manifest_path(path)
    meta = json.loads(path.read_text())
    folder = path.parent / meta["generation"]
    return {
        "dist": np.load(folder / "dist.npy", mmap_mode=mmap_mode),
        "idx": np.load(folder / "idx.npy", mmap_mode=mmap_mode),
        "names": np.load(folder / "names.npy"),
        "meta": meta,
    }
