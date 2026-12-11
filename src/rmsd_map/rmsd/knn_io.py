#!/usr/bin/env python3
"""On-disk kNN results: per-run array files and an atomically replaced manifest.

A run writes PREFIX.knn-RUNID.{dist,idx,names}.npy, fresh files that no
earlier run uses, and only once they are complete and flushed replaces the
manifest PREFIX.knn.json (written to a temporary file, then os.replace).
So the manifest always describes one complete run: if a run fails, its
partial files are removed and the previous manifest and arrays are left as
they were. After a successful run the previous run's arrays are deleted.

Read results through the manifest, with load_knn.
"""

import json
import os
import secrets
from datetime import datetime
from pathlib import Path

import numpy as np


def manifest_path(prefix):
    return Path(f"{prefix}.knn.json")


def _fsync(path):
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


def _remove(paths):
    for p in paths:
        try:
            os.remove(p)
        except FileNotFoundError:
            pass


def _previous_files(manifest):
    """Array files named by an existing manifest (none if missing or unreadable)."""
    try:
        meta = json.loads(manifest.read_text())
        return [manifest.parent / name for name in meta["files"].values()]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def write_knn_run(prefix, names, blocks, k, dtype, meta):
    """Write one kNN run; return the manifest path.

    names: (M,) fragment IDs. blocks: iterable of (row_start, dist, idx) as
    knn_stream yields them. k: columns per row. meta: dict of run parameters,
    stored in the manifest together with the file names and run id.
    Any exception while consuming `blocks` removes this run's files and
    re-raises, leaving the previous run untouched.
    """
    prefix = Path(prefix)
    M = len(names)
    run_id = f"{datetime.now():%Y%m%dT%H%M%S}-{secrets.token_hex(3)}"
    stem = f"{prefix.name}.knn-{run_id}"
    files = {"dist": f"{stem}.dist.npy", "idx": f"{stem}.idx.npy",
             "names": f"{stem}.names.npy"}
    paths = {key: prefix.parent / name for key, name in files.items()}
    manifest = manifest_path(prefix)
    tmp_manifest = manifest.with_name(f"{manifest.name}.tmp-{run_id}")
    previous = _previous_files(manifest)
    try:
        dist = np.lib.format.open_memmap(paths["dist"], mode="w+", dtype=dtype, shape=(M, k))
        idx = np.lib.format.open_memmap(paths["idx"], mode="w+", dtype=np.int32, shape=(M, k))
        filled = 0
        for start, d, i in blocks:
            dist[start:start + len(d)] = d
            idx[start:start + len(i)] = i
            filled += len(d)
        if filled != M:
            raise RuntimeError(f"kNN stream ended after {filled} of {M} rows")
        dist.flush()
        idx.flush()
        del dist, idx
        np.save(paths["names"], np.asarray(names))
        for p in paths.values():
            _fsync(p)
        tmp_manifest.write_text(json.dumps({**meta, "run_id": run_id, "files": files},
                                           indent=2) + "\n")
        _fsync(tmp_manifest)
        os.replace(tmp_manifest, manifest)
    except BaseException:
        _remove([*paths.values(), tmp_manifest])
        raise
    _remove([p for p in previous if p not in paths.values()])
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
    files = {key: path.parent / name for key, name in meta["files"].items()}
    return {
        "names": np.load(files["names"]),
        "dist": np.load(files["dist"], mmap_mode=mmap_mode),
        "idx": np.load(files["idx"], mmap_mode=mmap_mode),
        "meta": meta,
    }
