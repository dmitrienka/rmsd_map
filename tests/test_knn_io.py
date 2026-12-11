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


def tree(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def test_round_trip_and_layout(tmp_path):
    blocks = write(tmp_path / "a")
    run = knn_io.load_knn(tmp_path / "a")
    d, i = expected(blocks)
    np.testing.assert_array_equal(run["dist"], d)
    np.testing.assert_array_equal(run["idx"], i)
    assert list(run["names"]) == [f"F{n}" for n in range(5)]
    meta = run["meta"]
    assert meta["seed"] == 0
    gen = meta["generation"]
    assert gen.startswith("a.knn.d/gen-")
    assert tree(tmp_path) == sorted(["a.knn.json", "a.knn.d", gen,
                                     *(f"{gen}/{kind}.npy" for kind in ("dist", "idx", "names"))])
    assert knn_io.load_knn(tmp_path / "a.knn.json")["meta"] == meta


def test_timing_recorded(tmp_path):
    write(tmp_path / "a", M=5)
    timing = knn_io.load_knn(tmp_path / "a")["meta"]["timing"]
    assert set(timing) == {"started_at", "finished_at", "wall_seconds", "first_block_seconds"}
    assert timing["wall_seconds"] >= timing["first_block_seconds"] >= 0
    assert timing["started_at"] <= timing["finished_at"]


def test_rerun_of_copied_manifest_leaves_other_prefix_alone(tmp_path):
    """b.knn.json copied from a's names a's folder; rerunning b must not delete it."""
    blocks_a = write(tmp_path / "a", seed=1)
    shutil.copy(tmp_path / "a.knn.json", tmp_path / "b.knn.json")
    for seed in (2, 3, 4):
        write(tmp_path / "b", seed=seed)
    run_a = knn_io.load_knn(tmp_path / "a")
    np.testing.assert_array_equal(run_a["idx"], expected(blocks_a)[1])
    assert knn_io.load_knn(tmp_path / "b")["meta"]["seed"] == 4


def test_reruns_keep_current_and_previous_generation(tmp_path):
    gens = []
    for seed in range(4):
        write(tmp_path / "a", seed=seed)
        gens.append(knn_io.load_knn(tmp_path / "a")["meta"]["generation"].split("/")[1])
    assert sorted(os.listdir(tmp_path / "a.knn.d")) == sorted(gens[2:])


def test_running_writer_folder_is_never_cleaned_up(tmp_path):
    """A run still being written (tmp- folder) survives other runs' cleanup."""
    write(tmp_path / "a", seed=1)
    in_progress = tmp_path / "a.knn.d" / "tmp-stillwriting"
    in_progress.mkdir()
    (in_progress / "dist.npy").write_bytes(b"partial")
    for seed in (2, 3, 4):
        write(tmp_path / "a", seed=seed)
    assert (in_progress / "dist.npy").read_bytes() == b"partial"


def test_reader_of_previous_manifest_survives_one_rerun(tmp_path):
    first = write(tmp_path / "a", seed=1)
    stale = (tmp_path / "a.knn.json").read_text()
    write(tmp_path / "a", seed=2)
    stale_path = tmp_path / "stale.knn.json"
    stale_path.write_text(stale)
    np.testing.assert_array_equal(knn_io.load_knn(stale_path)["idx"], expected(first)[1])


def test_reader_restarts_when_manifest_changes(tmp_path, monkeypatch):
    write(tmp_path / "a", seed=1)
    stale = (tmp_path / "a.knn.json").read_text()
    write(tmp_path / "a", seed=2)
    latest = write(tmp_path / "a", seed=3)  # seed=1's folder is deleted now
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
    listing = tree(tmp_path)

    def failing():
        yield blocks_for(5, seed=2)[0]
        raise RuntimeError("device lost")

    with pytest.raises(RuntimeError, match="device lost"):
        knn_io.write_knn_run(tmp_path / "a", np.array(list("abcde")), failing(), K,
                             np.float32, {})
    assert (tmp_path / "a.knn.json").read_bytes() == manifest
    assert tree(tmp_path) == listing
    np.testing.assert_array_equal(knn_io.load_knn(tmp_path / "a")["idx"], expected(first)[1])


@pytest.mark.parametrize("when", ["rename", "before", "after"])
def test_interrupt_around_publication(tmp_path, monkeypatch, when):
    """Interrupted at the folder rename, just before or just after the manifest replace."""
    first = write(tmp_path / "a", seed=1)
    listing = tree(tmp_path)
    real_replace, real_rename = os.replace, os.rename

    def interrupted_rename(src, dst):
        real_rename(src, dst)
        raise KeyboardInterrupt

    def interrupted_replace(src, dst):
        if when == "after":
            real_replace(src, dst)
        raise KeyboardInterrupt

    if when == "rename":
        monkeypatch.setattr(knn_io.os, "rename", interrupted_rename)
    else:
        monkeypatch.setattr(knn_io.os, "replace", interrupted_replace)
    with pytest.raises(KeyboardInterrupt):
        write(tmp_path / "a", seed=2)
    monkeypatch.undo()
    run = knn_io.load_knn(tmp_path / "a")
    if when == "after":
        assert run["meta"]["seed"] == 2
    else:
        assert run["meta"]["seed"] == 1
        np.testing.assert_array_equal(run["idx"], expected(first)[1])
        if when == "before":
            assert tree(tmp_path) == listing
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
    assert not list((tmp_path / "a.knn.d").iterdir())
