#!/usr/bin/env python3
"""rmsd-map-distances: kernel and precision options."""

import sys

import jax
import numpy as np
import polars as pl
import pytest

from rmsd_map.cli import calc_distances
from rmsd_map.rmsd import knn, knn_io, pipelines

COR = """DAMWOH  **FRAG**        1
C21          0.65694   1.49897   7.03071     1555042
C1           0.10962   2.91199   7.10263     1555008
O1          -0.78510   3.32435   6.39515     1555002
O3           0.72956   3.64629   7.98917     1555004
ECAKIG  **FRAG**        1
C2          -0.89009   7.67558   4.90279     1555002
C1%         -1.04172   6.34101   5.46970     1555001
O2          -1.14015   6.25790   6.76068     1555010
O1          -1.08433   5.36047   4.75329     1555009
FOOBAR  **FRAG**        1
C2          -0.80009   7.60558   4.90279     1555002
C1%         -1.04172   6.30101   5.46970     1555001
O2          -1.14015   6.25790   6.86068     1555010
O1          -1.08433   5.30047   4.75329     1555009
"""


def run_cli(tmp_path, monkeypatch, *options):
    cor = tmp_path / "in.cor"
    cor.write_text(COR)
    out = tmp_path / ("out" + "".join(options).replace(" ", ""))
    monkeypatch.setattr(sys, "argv", ["rmsd-map-distances", str(cor), "-o", str(out), *options])
    calc_distances.main()
    return np.load(f"{out}.npz"), pl.read_csv(f"{out}.csv")


@pytest.mark.parametrize("proper", [False, True])
@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("kernel", list(pipelines.RMSD_KERNELS))
def test_options_agree_with_svd_f64(tmp_path, monkeypatch, kernel, precision, proper):
    flags = ["-p"] if proper else []
    ref, _ = run_cli(tmp_path, monkeypatch, *flags, "-k", "svd", "--precision", "f64")
    got, df = run_cli(tmp_path, monkeypatch, *flags, "-k", kernel, "--precision", precision)
    assert list(got["names"]) == list(ref["names"])
    assert df.height == 3
    # These carboxyl fragments are nearly planar, where eigen-simple is inaccurate:
    # ~3e-3 Å (6%) in float32, ~1e-6 Å in float64 (see benchmarks/kernels.py).
    if kernel == "eigen-simple":
        atol = 1e-2 if precision == "f32" else 1e-5
    else:
        atol = 1e-3 if precision == "f32" else 1e-9
    np.testing.assert_allclose(got["distances"], ref["distances"], atol=atol)


def test_f64_is_computed_in_f64_and_not_leaked(tmp_path, monkeypatch):
    seen = []
    original = pipelines.distance_matrix_fragments

    def recording(*args, **kwargs):
        mat, df = original(*args, **kwargs)
        seen.append(df["Dist"].dtype)
        return mat, df

    monkeypatch.setattr(pipelines, "distance_matrix_fragments", recording)
    run_cli(tmp_path, monkeypatch, "--precision", "f32")
    run_cli(tmp_path, monkeypatch, "--precision", "f64")
    assert seen == [pl.Float32, pl.Float64]
    assert jax.dtypes.canonicalize_dtype(np.float64) == np.float32  # x64 off again


def test_proper_only_never_below_improper(tmp_path, monkeypatch):
    improper, _ = run_cli(tmp_path, monkeypatch, "-k", "eigen", "--precision", "f64")
    proper, _ = run_cli(tmp_path, monkeypatch, "-p", "-k", "eigen", "--precision", "f64")
    assert np.all(proper["distances"] >= improper["distances"] - 1e-12)


def test_pipeline_refuses_f64_without_x64():
    coords = np.zeros((3, 4, 3))
    perms = np.arange(4, dtype=np.int32)[None]
    with pytest.raises(ValueError, match="x64"):
        next(pipelines.distance_matrix_stream(coords, perms, 10, dtype=np.float64))


def test_unknown_kernel_rejected(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        run_cli(tmp_path, monkeypatch, "-k", "nope")


@pytest.mark.parametrize("devices", ["1", "3", "4"])
def test_devices_give_same_result(tmp_path, monkeypatch, devices):
    assert len(jax.devices()) == 4  # set in conftest.py
    ref, _ = run_cli(tmp_path, monkeypatch, "-d", "1")
    got, _ = run_cli(tmp_path, monkeypatch, "-d", devices, "-b", "2")  # 3 pairs: padded batches
    np.testing.assert_allclose(got["distances"], ref["distances"], atol=1e-6)


@pytest.mark.parametrize("devices", ["0", "5"])
def test_devices_out_of_range_rejected(tmp_path, monkeypatch, devices):
    with pytest.raises(SystemExit, match="devices"):
        run_cli(tmp_path, monkeypatch, "-d", devices)


def run_knn(tmp_path, monkeypatch, out, *options):
    cor = tmp_path / "in.cor"
    if not cor.exists():
        cor.write_text(COR)
    monkeypatch.setattr(sys, "argv", ["rmsd-map-distances", str(cor), "-o", str(out),
                                      "--knn", "2", *options])
    calc_distances.main()
    return knn_io.load_knn(out)


@pytest.mark.parametrize("kernel", ["svd", "eigen"])
def test_knn_output_matches_dense(tmp_path, monkeypatch, kernel):
    ref, _ = run_cli(tmp_path, monkeypatch, "-k", kernel)
    run = run_knn(tmp_path, monkeypatch, tmp_path / "knn", "-k", kernel)
    dist, idx, meta = run["dist"], run["idx"], run["meta"]
    assert list(run["names"]) == list(ref["names"])
    assert dist.shape == idx.shape == (3, 3)
    np.testing.assert_array_equal(idx[:, 0], np.arange(3))
    mat = ref["distances"]
    np.testing.assert_allclose(dist, np.sort(mat, axis=1), atol=1e-5)
    np.testing.assert_allclose(mat[np.arange(3)[:, None], idx], dist, atol=1e-5)
    assert meta["plan"]["columns"] == 3 and meta["kernel"] == kernel
    assert meta["plan"]["n_fragments"] == 3
    timing = meta["timing"]
    assert meta["plan"]["n_pairs"] == 3 and timing["wall_seconds"] >= timing["first_block_seconds"] >= 0


def test_knn_manifest_records_effective_tiling(tmp_path, monkeypatch):
    # One symmetry-free fragment type: P is small, so a chunk of 8 becomes P.
    meta = run_knn(tmp_path, monkeypatch, tmp_path / "eff", "--perm-chunk", "8",
                   "--tile-size", "4096")["meta"]
    plan = meta["plan"]
    assert plan["perm_chunk_requested"] == 8 and plan["tile_requested"] == 4096
    assert plan["perm_chunk"] == min(8, plan["n_perms"])
    assert plan["tile"] == 8 and plan["padded_fragments"] == 8  # 3 fragments, one tile of 8
    assert 0 < plan["tile_bytes"] <= plan["tile_memory_budget"]


def test_knn_failed_rerun_keeps_previous_result(tmp_path, monkeypatch):
    out = tmp_path / "keep"
    first = run_knn(tmp_path, monkeypatch, out)
    manifest = (tmp_path / "keep.knn.json").read_bytes()
    files_before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))

    real_stream = knn.knn_stream

    def failing_stream(*args, **kwargs):
        yield next(real_stream(*args, **kwargs))
        raise RuntimeError("device lost")

    monkeypatch.setattr(knn, "knn_stream", failing_stream)
    with pytest.raises(RuntimeError, match="device lost"):
        run_knn(tmp_path, monkeypatch, out)
    assert (tmp_path / "keep.knn.json").read_bytes() == manifest
    # The failed run's folder is gone.
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == files_before
    again = knn_io.load_knn(out)
    np.testing.assert_array_equal(again["idx"], first["idx"])
    np.testing.assert_array_equal(again["dist"], first["dist"])


def test_knn_reruns_publish_new_runs_and_keep_old_ones(tmp_path, monkeypatch):
    out = tmp_path / "re"
    metas = [run_knn(tmp_path, monkeypatch, out)["meta"] for _ in range(3)]
    assert len({m["generation"] for m in metas}) == 3
    folders = sorted(p.name for p in (tmp_path / "re.knn.d").iterdir())
    assert folders == sorted(m["generation"].split("/")[1] for m in metas)  # all kept


@pytest.mark.parametrize("option", ["--tile-size", "--perm-chunk", "--knn", "--tile-memory"])
@pytest.mark.parametrize("value", ["0", "-4"])
def test_knn_rejects_nonpositive_sizes(tmp_path, monkeypatch, capsys, option, value):
    cor = tmp_path / "in.cor"
    cor.write_text(COR)
    argv = ["rmsd-map-distances", str(cor), "-o", str(tmp_path / "x")]
    argv += [option, value] if option == "--knn" else ["--knn", "2", option, value]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        calc_distances.main()
    assert option in capsys.readouterr().err
    assert not list(tmp_path.glob("x*"))


def test_knn_refuses_infeasible_tile_memory(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="at least"):
        run_knn(tmp_path, monkeypatch, tmp_path / "tiny", "--tile-memory", "1e-9")
    assert not list(tmp_path.glob("tiny*"))


def test_knn_refuses_several_devices(tmp_path, monkeypatch):
    cor = tmp_path / "in.cor"
    cor.write_text(COR)
    monkeypatch.setattr(sys, "argv", ["rmsd-map-distances", str(cor), "-o", str(tmp_path / "x"),
                                      "--knn", "2", "--devices", "2"])
    with pytest.raises(SystemExit):
        calc_distances.main()
