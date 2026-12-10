#!/usr/bin/env python3
"""Consistency of the SVD (Kabsch) kernels and of their use in the pipelines."""

import numpy as np
import pytest

from rmsd_map.rmsd import pipelines
from rmsd_map.rmsd.kabsch_jax import (
    kabsch_full_improp,
    kabsch_full_proper,
    kabsch_rmsd_improp,
    kabsch_rmsd_proper,
)


@pytest.fixture
def pairs():
    rng = np.random.default_rng(0)
    n, N = 200, 6
    A = rng.normal(size=(n, N, 3)).astype(np.float32)
    B = rng.normal(size=(n, N, 3)).astype(np.float32)
    A -= A.mean(axis=1, keepdims=True)
    B -= B.mean(axis=1, keepdims=True)
    perms = np.stack([np.arange(N),
                      np.r_[1, 0, np.arange(2, N)],
                      np.r_[0, 2, 1, np.arange(3, N)]]).astype(np.int32)
    return A, B, perms


FULL_VS_RMSD = [(kabsch_full_improp, kabsch_rmsd_improp),
                (kabsch_full_proper, kabsch_rmsd_proper)]


@pytest.mark.parametrize("full, rmsd_only", FULL_VS_RMSD)
def test_rmsd_only_matches_full(pairs, full, rmsd_only):
    A, B, perms = pairs
    out = rmsd_only(A, B, perms)
    assert set(out) == {"RMSD"}
    np.testing.assert_allclose(np.asarray(out["RMSD"]),
                               np.asarray(full(A, B, perms)["RMSD"]), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("full", [kabsch_full_improp, kabsch_full_proper])
def test_full_outputs_are_consistent(pairs, full):
    A, B, perms = pairs
    n, N, _ = A.shape
    out = {k: np.asarray(v) for k, v in full(A, B, perms).items()}
    assert out["Permutation"].shape == (n, N)
    assert out["Rotation"].shape == (n, 3, 3)
    assert out["Transformed"].shape == (n, N, 3)
    # Transformed is the permuted A rotated onto B, and its RMSD is the one reported.
    A_perm = A[np.arange(n)[:, None], out["Permutation"]]
    np.testing.assert_allclose(out["Transformed"],
                               np.einsum("bnj,bji->bni", A_perm, out["Rotation"]), atol=1e-5)
    rmsd = np.sqrt(((out["Transformed"] - B) ** 2).sum((1, 2)) / N)
    np.testing.assert_allclose(rmsd, out["RMSD"], rtol=1e-4, atol=1e-5)
    # Rotations are orthogonal.
    RtR = np.einsum("bji,bjk->bik", out["Rotation"], out["Rotation"])
    np.testing.assert_allclose(RtR, np.broadcast_to(np.eye(3), RtR.shape), atol=1e-5)


def test_full_proper_rotations_have_positive_det(pairs):
    A, B, perms = pairs
    det = np.linalg.det(np.asarray(kabsch_full_proper(A, B, perms)["Rotation"]))
    np.testing.assert_allclose(det, 1, atol=1e-5)


def test_proper_never_below_improper(pairs):
    A, B, perms = pairs
    proper = np.asarray(kabsch_rmsd_proper(A, B, perms)["RMSD"])
    improper = np.asarray(kabsch_rmsd_improp(A, B, perms)["RMSD"])
    assert np.all(proper >= improper - 1e-5)


@pytest.mark.parametrize("allow_improper", [True, False])
def test_distance_matrix_uses_rmsd_only_kernels(pairs, allow_improper, capsys):
    A, _, perms = pairs
    coords = A[:20]
    M = len(coords)
    kernel = kabsch_rmsd_improp if allow_improper else kabsch_rmsd_proper
    D = np.zeros((M, M))
    for batch in pipelines.distance_matrix_stream(coords, perms, batch_size=37,
                                                  report_spacing=1000,
                                                  allow_improper=allow_improper):
        assert set(batch) == {"i", "j", "RMSD"}  # no rotations computed or copied
        D[batch["i"], batch["j"]] = batch["RMSD"]
    i, j = np.triu_indices(M, 1)
    expected = np.asarray(kernel(coords[i], coords[j], perms)["RMSD"])
    np.testing.assert_allclose(D[i, j], expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("n_dev", [1, 2, 3, 4])
@pytest.mark.parametrize("batch_size", [1, 7, 64])
def test_calculate_pairs_split_over_devices(pairs, n_dev, batch_size):
    """Same results for any device count and batch size, padding included."""
    import jax
    from rmsd_map.rmsd.kabsch_jax import calculate_pairs
    A, _, perms = pairs
    coords = A[:13]
    i, j = np.triu_indices(len(coords), 1)
    gen = ((i[s:s + batch_size], j[s:s + batch_size]) for s in range(0, len(i), batch_size))
    batches = list(calculate_pairs(coords, perms, gen, kabsch_full_proper,
                                   devices=jax.devices()[:n_dev]))
    got = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    np.testing.assert_array_equal(got["i"], i)
    np.testing.assert_array_equal(got["j"], j)
    ref = {k: np.asarray(v) for k, v in kabsch_full_proper(coords[i], coords[j], perms).items()}
    for k in ref:
        np.testing.assert_allclose(got[k], ref[k], rtol=1e-5, atol=1e-5)
