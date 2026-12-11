#!/usr/bin/env python3
"""Tests for the tiled on-device kNN (rmsd_map.rmsd.knn)."""

import jax
import numpy as np
import pytest

from rmsd_map.rmsd import knn
from rmsd_map.rmsd.pipelines import RMSD_KERNELS, distance_matrix_stream

# Cyclic permutations of atoms 0-2: a group of order 3, so P = 3 is padded to
# a multiple of perm_chunk = 2 in the tests below.
PERMS3 = np.array([[0, 1, 2, 3, 4, 5],
                   [1, 2, 0, 3, 4, 5],
                   [2, 0, 1, 3, 4, 5]], dtype=np.int32)


def random_fragments(rng, M, N=6, planar=False):
    X = rng.normal(size=(M, N, 3))
    if planar:
        X[..., 2] *= 1e-3
    return X.astype(np.float32)


def dense_matrix(X, perms, allow_improper=True, kernel="svd", dtype=np.float32):
    """Full M x M RMSD matrix from the existing pair pipeline."""
    M = len(X)
    mat = np.zeros((M, M), dtype=np.float64)
    for batch in distance_matrix_stream(X, perms, 50_000, 10**9, allow_improper,
                                        kernel, dtype):
        mat[batch["i"], batch["j"]] = batch["RMSD"]
        mat[batch["j"], batch["i"]] = batch["RMSD"]
    return mat


@pytest.fixture(scope="module")
def ragged():
    """M = 437 fragments: not a multiple of the 64-row tile."""
    rng = np.random.default_rng(0)
    return random_fragments(rng, 437)


@pytest.mark.parametrize("allow_improper", [True, False])
@pytest.mark.parametrize("kernel", list(knn.NORMS))
def test_matches_dense(ragged, kernel, allow_improper):
    X, k = ragged, 20
    M = len(X)
    dist, idx = knn.knn_arrays(X, PERMS3, k, tile=64, perm_chunk=2,
                               kernel=kernel, allow_improper=allow_improper)
    mat = dense_matrix(X, PERMS3, allow_improper, kernel)
    # eigen-simple is ill-conditioned (see eigen_jax); the tile computes the
    # covariance by a different summation order than the pair kernel.
    atol = 5e-3 if kernel == "eigen-simple" else 1e-5
    assert dist.shape == idx.shape == (M, k)
    np.testing.assert_array_equal(idx[:, 0], np.arange(M))  # self first
    assert np.all(dist[:, 0] == 0)
    assert idx.min() >= 0 and idx.max() < M  # no padding or empty slots
    assert np.all(np.diff(dist, axis=1) >= 0)  # ascending
    assert all(len(set(row)) == k for row in idx)  # no duplicates
    # Distances are the k smallest of each row, and the indices point to them.
    np.testing.assert_allclose(dist, np.sort(mat, axis=1)[:, :k], atol=atol)
    np.testing.assert_allclose(mat[np.arange(M)[:, None], idx], dist, atol=atol)


def test_rows_final_when_streamed(ragged):
    """Each block equals brute force at the moment it is yielded."""
    X, k = ragged, 12
    M = len(X)
    mat = dense_matrix(X, PERMS3, kernel="eigen")
    expected = np.sort(mat, axis=1)[:, :k]
    starts = []
    for start, dist, idx in knn.knn_stream(X, PERMS3, k, tile=64, perm_chunk=2):
        rows = slice(start, start + len(dist))
        np.testing.assert_allclose(dist, expected[rows], atol=1e-5)
        np.testing.assert_array_equal(idx[:, 0], np.arange(M)[rows])
        starts.append(start)
    assert starts == list(range(0, M, 64))


def test_one_compile_per_run():
    rng = np.random.default_rng(1)
    X = random_fragments(rng, 203)  # 4 blocks of 56 rows, ragged
    before = knn._tri_step._cache_size()
    knn.knn_arrays(X, PERMS3, 8, tile=56, perm_chunk=2)
    assert knn._tri_step._cache_size() == before + 1
    knn.knn_arrays(X, PERMS3, 8, tile=56, perm_chunk=2)  # same shapes: no compile
    assert knn._tri_step._cache_size() == before + 1


def test_fewer_fragments_than_k():
    rng = np.random.default_rng(2)
    X = random_fragments(rng, 5)
    dist, idx = knn.knn_arrays(X, PERMS3, 8)
    mat = dense_matrix(X, PERMS3, kernel="eigen")
    np.testing.assert_allclose(dist[:, :5], np.sort(mat, axis=1), atol=1e-5)
    assert np.all(np.isinf(dist[:, 5:])) and np.all(idx[:, 5:] == -1)


def test_single_tile_and_perm_chunk_larger_than_p():
    rng = np.random.default_rng(3)
    X = random_fragments(rng, 30)
    dist, idx = knn.knn_arrays(X, PERMS3[:1], 30, perm_chunk=8)
    mat = dense_matrix(X, PERMS3[:1], kernel="eigen")
    np.testing.assert_allclose(dist, np.sort(mat, axis=1), atol=1e-5)
    np.testing.assert_allclose(mat[np.arange(30)[:, None], idx], dist, atol=1e-5)


@pytest.mark.parametrize("planar", [False, True])
def test_f32_recall_against_f64(planar):
    """float32 neighbour lists against a float64 SVD reference.

    With a margin of extra columns, the float32 list contains every true
    neighbour up to n, and its distances are within the float32 RMSD floor.
    Near-planar fragments are where float32 closed-form eigenvalues used to fail.
    """
    rng = np.random.default_rng(4)
    X = random_fragments(rng, 300, N=8, planar=planar)
    perms = np.arange(8, dtype=np.int32)[None, :]
    n, margin = 15, 8
    with jax.enable_x64(True):
        ref = dense_matrix(X, perms, kernel="svd", dtype=np.float64)
    true_order = np.argsort(ref, axis=1, kind="stable")[:, :n + 1]
    dist, idx = knn.knn_arrays(X, perms, n + 1 + margin, tile=64, kernel="eigen")
    recall = np.mean([len(set(t) & set(g)) / len(t) for t, g in zip(true_order, idx)])
    assert recall == 1.0
    np.testing.assert_allclose(dist, ref[np.arange(len(X))[:, None], idx], atol=5e-3)


def test_f64_requires_x64(ragged):
    with pytest.raises(ValueError, match="x64"):
        knn.knn_arrays(ragged, PERMS3, 4, dtype=np.float64)


def test_f64(ragged):
    with jax.enable_x64(True):
        dist, _ = knn.knn_arrays(ragged, PERMS3, 10, tile=64, perm_chunk=2,
                                   dtype=np.float64)
        mat = dense_matrix(ragged, PERMS3, kernel="svd", dtype=np.float64)
    assert dist.dtype == np.float64
    np.testing.assert_allclose(dist, np.sort(mat, axis=1)[:, :10], atol=1e-9)


def test_norms_match_pipeline_kernels():
    assert set(knn.NORMS) == set(RMSD_KERNELS)


def test_progress_counts_pairs():
    class Log:
        def __init__(self):
            self.calls = []

        def log(self, batches, distances):
            self.calls.append((batches, distances))

    rng = np.random.default_rng(5)
    M, b = 203, 56
    X = random_fragments(rng, M)
    log = Log()
    starts = [s for s, _, _ in knn.knn_stream(X, PERMS3, 4, tile=b, logger=log)]
    rows_done = [min(s + b, M) for s in starts]
    pairs = [sum(M - 1 - r for r in range(n)) for n in rows_done]
    assert log.calls == list(zip(range(1, len(starts) + 1), pairs))
    assert log.calls[-1][1] == M * (M - 1) // 2
