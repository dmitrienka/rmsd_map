#!/usr/bin/env python3
"""On-disk kNN results: one folder per run and an atomically replaced manifest.

For output prefix DIR/NAME:

    DIR/NAME.knn.json                 manifest: the live run, its parameters and timing
    DIR/NAME.knn.d/gen-RUNID/         one finished run: dist.npy, idx.npy, names.npy
    DIR/NAME.knn.d/tmp-XXXXXXXX/      a run still being written (or one that crashed)

A run writes into a fresh tmp- folder (tempfile.mkdtemp), renames it to
gen-RUNID once its arrays are complete and flushed, and then replaces the
manifest (written to a temporary file, then os.replace). So:

* The manifest always names one complete run. A run that fails before
  replacing it removes its own folder; the previous run stays as it was.
  If it is interrupted after the manifest was replaced, its folder stays,
  since the manifest names it.
* After publishing, a run deletes the finished gen- folders of its own
  NAME.knn.d except its own and the one the replaced manifest named, so a
  reader that read the old manifest a moment ago can still open it.
  tmp- folders are never deleted, so a run still being written is never
  touched; a crashed run's tmp- folder is left for the user to remove.

Read results through the manifest, with load_knn.
"""

import json
import os
import secrets
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np

_KINDS = ("dist", "idx", "names")


def manifest_path(prefix):
    return Path(f"{prefix}.knn.json")


def generations_dir(prefix):
    return Path(f"{prefix}.knn.d")


def _manifest_generation(manifest):
    try:
        return json.loads(Path(manifest).read_text())["generation"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _fsync(path):
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_knn_run(prefix, names, blocks, k, dtype, meta):
    """Write one kNN run; return the manifest path.

    names: (M,) fragment IDs. blocks: iterable of (row_start, dist, idx) as
    knn_stream yields them: contiguous, in order, each dist and idx of shape
    (rows, k). k: columns per row. meta: dict of run parameters, stored in
    the manifest with the generation, file names and timing (wall clock
    from this call to the arrays being complete, and to the first block,
    which includes compilation). Any exception before the manifest is
    replaced removes this run's folder and re-raises.
    """
    prefix = Path(prefix)
    M = len(names)
    started_at, t0 = _now(), time.perf_counter()
    first_block = None
    gens = generations_dir(prefix)
    gens.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="tmp-", dir=gens))
    manifest = manifest_path(prefix)
    tmp_manifest = manifest.with_name(f"{manifest.name}.{folder.name}")
    generation = None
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
        for kind in _KINDS:
            _fsync(folder / f"{kind}.npy")
        wall = time.perf_counter() - t0
        run_id = f"{datetime.now():%Y%m%dT%H%M%S}-{secrets.token_hex(3)}"
        final = gens / f"gen-{run_id}"
        os.rename(folder, final)
        folder = final
        generation = f"{gens.name}/{final.name}"
        pairs = M * (M - 1) // 2
        record = {
            **meta,
            "run_id": run_id,
            "generation": generation,
            "files": {kind: f"{generation}/{kind}.npy" for kind in _KINDS},
            "timing": {
                "started_at": started_at,
                "finished_at": _now(),
                "wall_seconds": round(wall, 3),
                "first_block_seconds": None if first_block is None else round(first_block, 3),
                "pairs": pairs,
                "pairs_per_second": round(pairs / wall) if wall > 0 else None,
            },
        }
        tmp_manifest.write_text(json.dumps(record, indent=2) + "\n")
        _fsync(tmp_manifest)
        previous = _manifest_generation(manifest)
        os.replace(tmp_manifest, manifest)
    except BaseException:
        tmp_manifest.unlink(missing_ok=True)
        # An interrupt can land after os.replace succeeded: then the live
        # manifest names this run and its folder must stay.
        if generation is None or _manifest_generation(manifest) != generation:
            shutil.rmtree(folder, ignore_errors=True)
        raise
    keep = {final.name, Path(previous).name if previous else None}
    for entry in os.scandir(gens):
        if entry.is_dir() and entry.name.startswith("gen-") and entry.name not in keep:
            shutil.rmtree(entry.path, ignore_errors=True)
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
            if attempt + 1 == attempts or _manifest_generation(path) == meta.get("generation"):
                raise
