#!/usr/bin/env python3
"""Publication of kNN runs (rmsd_map.rmsd.knn_io): create, write, publish."""

import os

import numpy as np
import pytest

from rmsd_map.rmsd import knn_io

K = 3


def blocks_for(M, seed=0, rows=2):
    """A valid stream of (start, dist, idx) blocks for M rows."""
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, M, rows):
        n = min(rows, M - start)
        d = np.sort(rng.random((n, K)).astype(np.float32), axis=1)
        d[:, 0] = 0
        i = rng.integers(0, M, (n, K)).astype(np.int32)
        i[:, 0] = np.arange(start, start + n)
        out.append((start, d, i))
    return out


def write(prefix, M=5, seed=0, blocks=None):
    names = np.array([f"F{n}" for n in range(M)])
    blocks = blocks_for(M, seed) if blocks is None else blocks
    knn_io.write_knn_run(prefix, names, iter(blocks), K, np.float32, {"seed": seed})
    return blocks


def expected(blocks):
    return (np.concatenate([d for _, d, _ in blocks]),
            np.concatenate([i for _, _, i in blocks]))


def tree(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def assert_run(run, blocks, seed):
    d, i = expected(blocks)
    assert run["meta"]["seed"] == seed
    np.testing.assert_array_equal(run["dist"], d)
    np.testing.assert_array_equal(run["idx"], i)
    assert len(run["names"]) == len(d)


def test_round_trip_and_layout(tmp_path):
    blocks = write(tmp_path / "a")
    run = knn_io.load_knn(tmp_path / "a")
    assert_run(run, blocks, 0)
    assert list(run["names"]) == [f"F{n}" for n in range(5)]
    gen = run["meta"]["generation"]
    assert gen.startswith("a.knn.d/run-")
    assert tree(tmp_path) == sorted(["a.knn.json", "a.knn.d", gen,
                                     *(f"{gen}/{kind}.npy" for kind in ("dist", "idx", "names"))])
    assert knn_io.load_knn(tmp_path / "a.knn.json")["meta"] == run["meta"]
    timing = run["meta"]["timing"]
    assert set(timing) == {"started_at", "finished_at", "wall_seconds", "first_block_seconds"}
    assert timing["wall_seconds"] >= timing["first_block_seconds"] >= 0


def test_failed_rerun_leaves_previous_result_readable(tmp_path):
    first = write(tmp_path / "a", seed=1)
    manifest = (tmp_path / "a.knn.json").read_bytes()
    listing = tree(tmp_path)

    def failing():
        yield blocks_for(5, seed=2)[0]
        raise RuntimeError("device lost")

    with pytest.raises(RuntimeError, match="device lost"):
        knn_io.write_knn_run(tmp_path / "a", np.array(list("abcde")), failing(), K,
                             np.float32, {})
    assert (tmp_path / "a.knn.json").read_bytes() == manifest
    assert tree(tmp_path) == listing  # the failed run's directory is removed
    assert_run(knn_io.load_knn(tmp_path / "a"), first, 1)


def test_successful_rerun_switches_readers_to_new_result(tmp_path):
    first = write(tmp_path / "a", seed=1)
    old_gen = knn_io.load_knn(tmp_path / "a")["meta"]["generation"]
    second = write(tmp_path / "a", seed=2)
    run = knn_io.load_knn(tmp_path / "a")
    assert_run(run, second, 2)
    assert run["meta"]["generation"] != old_gen
    # Old runs are kept until the user removes them.
    old_manifest = tmp_path / "old.knn.json"
    old_manifest.write_text((tmp_path / "a.knn.json").read_text().replace(
        run["meta"]["generation"], old_gen))
    np.testing.assert_array_equal(knn_io.load_knn(old_manifest)["idx"], expected(first)[1])


@pytest.mark.parametrize("when", ["before", "after"])
def test_interrupted_publication_points_to_a_complete_run(tmp_path, monkeypatch, when):
    first = write(tmp_path / "a", seed=1)
    real_replace = os.replace

    def interrupted_replace(src, dst):
        if when == "after":
            real_replace(src, dst)
        raise KeyboardInterrupt

    monkeypatch.setattr(knn_io.os, "replace", interrupted_replace)
    with pytest.raises(KeyboardInterrupt):
        write(tmp_path / "a", seed=2)
    monkeypatch.undo()
    run = knn_io.load_knn(tmp_path / "a")
    if when == "after":
        assert_run(run, blocks_for(5, seed=2), 2)
    else:
        assert_run(run, first, 1)


@pytest.mark.parametrize("bad", ["duplicate", "gap", "short", "overrun", "shape"])
def test_writer_rejects_malformed_streams(tmp_path, bad):
    good = blocks_for(4, rows=2)  # rows 0-1, 2-3
    s1, d1, i1 = good[1]
    blocks = {
        "duplicate": [good[0], good[0]],
        "gap": [good[1]],
        "short": [good[0]],
        "overrun": [good[0], good[1], (4, d1, i1)],
        "shape": [good[0], (s1, d1[:, :2], i1[:, :2])],
    }[bad]
    with pytest.raises(RuntimeError):
        write(tmp_path / "a", M=4, blocks=blocks)
    assert not (tmp_path / "a.knn.json").exists()
    assert not list((tmp_path / "a.knn.d").iterdir())
