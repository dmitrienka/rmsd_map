#!/usr/bin/env python3
"""rmsd-map-distances: kernel and precision options."""

import sys

import jax
import numpy as np
import polars as pl
import pytest

from rmsd_map.cli import calc_distances
from rmsd_map.rmsd import pipelines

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
        next(pipelines.distance_matrix_stream(coords, perms, 10, 100, dtype=np.float64))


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
