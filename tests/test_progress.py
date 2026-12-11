#!/usr/bin/env python3
"""Progress reports (rmsd_map.rmsd.progress) and their use by both pipelines."""

import numpy as np

from rmsd_map.rmsd import knn, pipelines
from rmsd_map.rmsd.progress import Reporter, track


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make_reporter(total, interval):
    clock, lines = FakeClock(), []
    return Reporter(total, interval, out=lines.append, clock=clock), clock, lines


def test_throttled_by_time_and_final_line_always_printed():
    rep, clock, lines = make_reporter(100, interval=5)
    for t, n in [(1, 10), (2, 10), (6.5, 10), (7, 10), (8, 60)]:
        clock.t = t
        rep.update(n)
    # First update, then the one 5.5 s later, then the final one (only 1.5 s on).
    assert len(lines) == 3
    assert lines[0].split()[:2] == ["1.0s", "10/100"]
    assert "30/100" in lines[1] and "100/100" in lines[2]
    assert [e["Done"] for e in rep.log_storage] == [0, 10, 20, 30, 40, 100]


def test_interval_zero_prints_every_update():
    rep, clock, lines = make_reporter(30, interval=0)
    for _ in range(3):
        clock.t += 1
        rep.update(10)
    assert len(lines) == 3


def test_rate_and_eta():
    rep, clock, lines = make_reporter(4_000_000, interval=0)
    clock.t = 10
    rep.update(1_000_000)
    assert "( 25.0%)" in lines[-1]
    assert "100.0k pairs/s" in lines[-1]
    assert "ETA 30s" in lines[-1]
    clock.t = 40
    rep.update(3_000_000)
    assert "ETA" not in lines[-1] and "(100.0%)" in lines[-1]


def test_long_eta_format():
    rep, clock, lines = make_reporter(10_000, interval=0)
    clock.t = 1
    rep.update(1)
    assert "ETA 2h46m" in lines[-1]


def test_track_passes_chunks_through():
    rep, _, _ = make_reporter(6, interval=0)
    chunks = [[1, 2], [3], [4, 5, 6]]
    assert list(track(iter(chunks), rep, len)) == chunks
    assert rep.done == 6
    assert list(track(iter(chunks), None, len)) == chunks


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
    rep, _, lines = make_reporter(M * (M - 1) // 2, interval=0)
    stream = pipelines.distance_matrix_stream(_random(M), PERMS, batch_size=17)
    seen = 0
    for batch in track(stream, rep, lambda b: len(b["i"])):
        seen += len(batch["i"])
        assert rep.done == seen  # count matches what has been yielded
    assert rep.done == M * (M - 1) // 2
    assert "100.0%" in lines[-1]


def test_knn_pipeline_counts_every_pair():
    M = 70
    rep, _, lines = make_reporter(M * (M - 1) // 2, interval=0)
    stream = knn.knn_stream(_random(M), PERMS, 5, tile=16)
    done = [rep.done for _ in track(stream, rep, lambda c: knn.block_pairs(M, c[0], len(c[1])))]
    assert done == sorted(done) and len(done) == 5
    assert rep.done == M * (M - 1) // 2
    assert "100.0%" in lines[-1]


def test_distance_matrix_fragments_reports(capsys, monkeypatch):
    from rmsd_map.mol_io.fragment import Fragment

    X = _random(6)
    frags = [Fragment(id=f"F{n}", elements=np.array(["C"] * 5, dtype="U2"), coords=x)
             for n, x in enumerate(X)]
    monkeypatch.setattr(Fragment, "perms", lambda self: PERMS)  # skip RDKit perception
    pipelines.distance_matrix_fragments(frags, 4, report_interval=0)
    out = capsys.readouterr().out
    assert "15/15" in out
    capsys.readouterr()
    pipelines.distance_matrix_fragments(frags, 4)  # default: silent
    assert capsys.readouterr().out == ""
