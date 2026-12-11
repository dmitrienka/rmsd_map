#!/usr/bin/env python3
"""On-disk kNN results: per-run array files and an atomically replaced manifest.

A run with output prefix DIR/NAME writes DIR/NAME.knn-RUNID.{dist,idx,names}.npy,
fresh files that no earlier run uses, and only once they are complete and
flushed replaces the manifest DIR/NAME.knn.json (written to a temporary
file, then os.replace). So the manifest always describes one complete run.

* A run that fails before publishing removes its own files; the previous
  manifest and arrays stay as they were. If it is interrupted after the
  manifest was replaced, its files are kept, since the manifest names them.
* After publishing, the run deletes older generations of the same prefix,
  keeping the one the replaced manifest named, so a reader that read the
  old manifest a moment ago can still open its files. Only files named
  NAME.knn-RUNID.*.npy in DIR are ever deleted, never files a manifest
  merely points to.
* One writer per prefix at a time.

Read results through the manifest, with load_knn.
"""

import json
import os
import re
import secrets
from datetime import datetime
from pathlib import Path

import numpy as np

_RUN_ID = r"\d{8}T\d{12}-[0-9a-f]{6}"
_KINDS = ("dist", "idx", "names")


def manifest_path(prefix):
    return Path(f"{prefix}.knn.json")


def _run_files(prefix, run_id):
    prefix = Path(prefix)
    return {kind: prefix.parent / f"{prefix.name}.knn-{run_id}.{kind}.npy" for kind in _KINDS}


def _own_generations(prefix):
    """{run_id: [paths]} of this prefix's run files present on disk."""
    prefix = Path(prefix)
    pattern = re.compile(re.escape(prefix.name) + rf"\.knn-({_RUN_ID})\.(?:dist|idx|names)\.npy")
    runs = {}
    for entry in os.scandir(prefix.parent):
        m = pattern.fullmatch(entry.name)
        if m:
            runs.setdefault(m.group(1), []).append(prefix.parent / entry.name)
    return runs


def _manifest_run_id(manifest):
    try:
        return json.loads(Path(manifest).read_text())["run_id"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _fsync(path):
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


def _remove(paths):
    for p in paths:
        try:
            os.remove(p)
        except FileNotFoundError:
            pass
        except OSError:
            pass  # e.g. still open on Windows; left for a later run


def write_knn_run(prefix, names, blocks, k, dtype, meta):
    """Write one kNN run; return the manifest path.

    names: (M,) fragment IDs. blocks: iterable of (row_start, dist, idx) as
    knn_stream yields them: contiguous, in order, each dist and idx of shape
    (rows, k). k: columns per row. meta: dict of run parameters, stored in
    the manifest with the run id and file names. Any exception before the
    manifest is replaced removes this run's files and re-raises, leaving
    the previous run untouched.
    """
    prefix = Path(prefix)
    M = len(names)
    run_id = f"{datetime.now():%Y%m%dT%H%M%S%f}-{secrets.token_hex(3)}"
    paths = _run_files(prefix, run_id)
    manifest = manifest_path(prefix)
    tmp_manifest = manifest.with_name(f"{manifest.name}.tmp-{run_id}")
    previous = _manifest_run_id(manifest)
    try:
        dist = np.lib.format.open_memmap(paths["dist"], mode="w+", dtype=dtype, shape=(M, k))
        idx = np.lib.format.open_memmap(paths["idx"], mode="w+", dtype=np.int32, shape=(M, k))
        filled = 0
        for start, d, i in blocks:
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
        np.save(paths["names"], np.asarray(names))
        for p in paths.values():
            _fsync(p)
        files = {kind: p.name for kind, p in paths.items()}
        tmp_manifest.write_text(json.dumps({**meta, "run_id": run_id, "files": files},
                                           indent=2) + "\n")
        _fsync(tmp_manifest)
        os.replace(tmp_manifest, manifest)
    except BaseException:
        _remove([tmp_manifest])
        # An interrupt can land after os.replace succeeded: then the live
        # manifest names this run and its files must stay.
        if _manifest_run_id(manifest) != run_id:
            _remove(paths.values())
        raise
    keep = {run_id, previous}
    _remove([p for rid, ps in _own_generations(prefix).items()
             if rid not in keep and rid < run_id for p in ps])
    return manifest


def load_knn(prefix_or_manifest, mmap_mode="r", attempts=3):
    """The run a manifest describes: dict with names, dist, idx and meta.

    Accepts the output prefix or the path of PREFIX.knn.json. dist and idx
    are memory-mapped with `mmap_mode` (None loads them into memory). If a
    file is gone because a newer run replaced the manifest meanwhile, the
    load starts over from the new manifest.
    """
    path = Path(prefix_or_manifest)
    if not path.name.endswith(".knn.json"):
        path = manifest_path(path)
    for attempt in range(attempts):
        meta = json.loads(path.read_text())
        files = {key: path.parent / name for key, name in meta["files"].items()}
        try:
            return {
                "dist": np.load(files["dist"], mmap_mode=mmap_mode),
                "idx": np.load(files["idx"], mmap_mode=mmap_mode),
                "names": np.load(files["names"]),
                "meta": meta,
            }
        except FileNotFoundError:
            if attempt + 1 == attempts or _manifest_run_id(path) == meta.get("run_id"):
                raise
