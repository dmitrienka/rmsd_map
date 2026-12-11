#!/usr/bin/env python3
"""Progress reports (rmsd_map.rmsd.progress) and their use by both pipelines."""

import io

import numpy as np

from rmsd_map.rmsd import knn, pipelines
from rmsd_map.rmsd.progress import progress_bar, track


class Counter:
    def __init__(self):
        self.n = 0

    def update(self, n):
        self.n += n


def test_progress_bar_counts_and_closes():
    out = io.StringIO()
    with progress_bar(30, 0, file=out) as bar:
        for _ in range(3):
            bar.update(10)
    assert bar.n == 30
    assert "100%" in out.getvalue()


def test_track_passes_chunks_through():
    rep = Counter()
    chunks = [[1, 2], [3], [4, 5, 6]]
    assert list(track(iter(chunks), rep, len)) == chunks
    assert rep.n == 6


def test_disabled_bar_counts_silently(capsys):
    with progress_bar(30, None) as bar:
        assert list(track(iter([[1] * 10, [1] * 20]), bar, len)) == [[1] * 10, [1] * 20]
    captured = capsys.readouterr()
    assert captured.err == "" and captured.out == ""


def test_update_runs_after_the_chunk_is_produced():
    """Counted when the stream yields, i.e. when results are on the host."""
    events = []

    def stream():
        for n in (3, 4):
            events.append(("produced", n))
            yield n

    class Recorder:
        def update(self, n):
            events.append(("counted", n))

    for _ in track(stream(), Recorder(), lambda n: n):
        pass
    assert events == [("produced", 3), ("counted", 3), ("produced", 4), ("counted", 4)]


def _random(M, seed=0):
    return np.random.default_rng(seed).normal(size=(M, 5, 3)).astype(np.float32)


PERMS = np.arange(5, dtype=np.int32)[None]


def test_dense_pipeline_counts_every_pair():
    M = 23
    rep = Counter()
    stream = pipelines.distance_matrix_stream(_random(M), PERMS, batch_size=17)
    seen = 0
    for batch in track(stream, rep, lambda b: len(b["i"])):
        seen += len(batch["i"])
        assert rep.n == seen  # count matches what has been yielded
    assert rep.n == M * (M - 1) // 2


def test_knn_pipeline_counts_every_pair():
    M = 70
    rep = Counter()
    stream = knn.knn_stream(_random(M), PERMS, knn.plan_knn(M, 5, 1, 5, tile=16))
    done = [rep.n for _ in track(stream, rep, lambda c: knn.block_pairs(M, c[0], len(c[1])))]
    assert done == sorted(done) and len(done) == 5
    assert rep.n == M * (M - 1) // 2


def test_distance_matrix_fragments_reports(capsys, monkeypatch):
    from rmsd_map.mol_io.fragment import Fragment

    X = _random(6)
    frags = [Fragment(id=f"F{n}", elements=np.array(["C"] * 5, dtype="U2"), coords=x)
             for n, x in enumerate(X)]
    monkeypatch.setattr(Fragment, "perms", lambda self: PERMS)  # skip RDKit perception
    pipelines.distance_matrix_fragments(frags, 4, report_interval=0)
    assert "100%" in capsys.readouterr().err
    pipelines.distance_matrix_fragments(frags, 4)  # default: silent
    captured = capsys.readouterr()
    assert captured.err == "" and captured.out == ""
