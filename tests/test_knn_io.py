#!/usr/bin/env python3
"""Safety of the kNN writer and reader (rmsd_map.rmsd.knn_io)."""

import os
import shutil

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


def test_round_trip(tmp_path):
    blocks = write(tmp_path / "a")
    run = knn_io.load_knn(tmp_path / "a")
    d, i = expected(blocks)
    np.testing.assert_array_equal(run["dist"], d)
    np.testing.assert_array_equal(run["idx"], i)
    assert list(run["names"]) == [f"F{n}" for n in range(5)]
    assert run["meta"]["seed"] == 0
    assert knn_io.load_knn(tmp_path / "a.knn.json")["meta"] == run["meta"]


def test_rerun_of_copied_manifest_leaves_other_prefix_alone(tmp_path):
    """b.knn.json copied from a's names a's files; rerunning b must not delete them."""
    blocks_a = write(tmp_path / "a", seed=1)
    shutil.copy(tmp_path / "a.knn.json", tmp_path / "b.knn.json")
    for seed in (2, 3, 4):
        write(tmp_path / "b", seed=seed)
    run_a = knn_io.load_knn(tmp_path / "a")
    np.testing.assert_array_equal(run_a["idx"], expected(blocks_a)[1])
    assert knn_io.load_knn(tmp_path / "b")["meta"]["seed"] == 4


def test_cleanup_ignores_files_that_only_look_related(tmp_path):
    write(tmp_path / "a")
    others = [tmp_path / "a.knn-notarun.dist.npy", tmp_path / "ab.knn-20260101T000000000000-abcdef.dist.npy",
              tmp_path / "a.knn_dist.npy"]
    for p in others:
        p.write_bytes(b"x")
    for seed in range(3):
        write(tmp_path / "a", seed=seed)
    assert all(p.exists() for p in others)


def test_reader_of_previous_manifest_survives_one_rerun(tmp_path):
    first = write(tmp_path / "a", seed=1)
    stale = (tmp_path / "a.knn.json").read_text()
    write(tmp_path / "a", seed=2)
    # A reader that read the old manifest just before the rerun can still open its files.
    stale_path = tmp_path / "stale.knn.json"
    stale_path.write_text(stale)
    np.testing.assert_array_equal(knn_io.load_knn(stale_path)["idx"], expected(first)[1])


def test_reader_restarts_when_manifest_changes(tmp_path, monkeypatch):
    write(tmp_path / "a", seed=1)
    stale = (tmp_path / "a.knn.json").read_text()
    write(tmp_path / "a", seed=2)
    latest = write(tmp_path / "a", seed=3)  # seed=1's files are deleted now
    real_read = knn_io.Path.read_text
    served = []

    def read_text(self, *args, **kwargs):
        if self.name == "a.knn.json" and not served:
            served.append(True)
            return stale  # the reader read the manifest before the reruns
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(knn_io.Path, "read_text", read_text)
    run = knn_io.load_knn(tmp_path / "a")
    assert served and run["meta"]["seed"] == 3
    np.testing.assert_array_equal(run["idx"], expected(latest)[1])


def test_missing_file_without_newer_manifest_raises(tmp_path):
    write(tmp_path / "a")
    meta = knn_io.load_knn(tmp_path / "a")["meta"]
    os.remove(tmp_path / meta["files"]["idx"])
    with pytest.raises(FileNotFoundError):
        knn_io.load_knn(tmp_path / "a")


def test_failure_before_publish_keeps_previous_run(tmp_path):
    first = write(tmp_path / "a", seed=1)
    manifest = (tmp_path / "a.knn.json").read_bytes()
    listing = sorted(os.listdir(tmp_path))

    def failing():
        yield blocks_for(5, seed=2)[0]
        raise RuntimeError("device lost")

    with pytest.raises(RuntimeError, match="device lost"):
        knn_io.write_knn_run(tmp_path / "a", np.array(list("abcde")), failing(), K,
                             np.float32, {})
    assert (tmp_path / "a.knn.json").read_bytes() == manifest
    assert sorted(os.listdir(tmp_path)) == listing
    np.testing.assert_array_equal(knn_io.load_knn(tmp_path / "a")["idx"], expected(first)[1])


@pytest.mark.parametrize("when", ["before", "after"])
def test_interrupt_around_publication(tmp_path, monkeypatch, when):
    first = write(tmp_path / "a", seed=1)
    real_replace = os.replace

    def interrupted_replace(src, dst):
        if when == "after":
            real_replace(src, dst)
        raise KeyboardInterrupt

    monkeypatch.setattr(knn_io.os, "replace", interrupted_replace)
    with pytest.raises(KeyboardInterrupt):
        write(tmp_path / "a", seed=2)
    monkeypatch.setattr(knn_io.os, "replace", real_replace)
    run = knn_io.load_knn(tmp_path / "a")
    assert run["meta"]["seed"] == (2 if when == "after" else 1)
    if when == "before":
        np.testing.assert_array_equal(run["idx"], expected(first)[1])
    assert not list(tmp_path.glob("*.tmp-*"))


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
    assert not list(tmp_path.iterdir())
