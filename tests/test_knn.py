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
    for batch in distance_matrix_stream(X, perms, 50_000, allow_improper=allow_improper,
                                        kernel=kernel, dtype=dtype):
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
    atol = 1e-2 if kernel == "eigen-simple" else 1e-5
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
    plan = knn.plan_knn(M, 6, 3, k, tile=64, perm_chunk=2)
    for start, dist, idx in knn.knn_stream(X, PERMS3, plan):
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


def test_block_pairs_cover_all_pairs(ragged):
    M = len(ragged)
    counts = [knn.block_pairs(M, start, len(d))
              for start, d, _ in knn.knn_stream(ragged, PERMS3, knn.plan_knn(M, 6, 3, 4, tile=64))]
    starts = range(0, M, 64)
    assert counts == [sum(M - 1 - r for r in range(s, min(s + 64, M))) for s in starts]
    assert sum(counts) == M * (M - 1) // 2


def test_plan_tiles_fits_budget():
    GiB = 2**30
    # The defaults that used to need ~3.9 GiB (f32) / 7.7 GiB (f64) per tile.
    for itemsize in (4, 8):
        b, pc = knn.plan_tiles(100_000, 8, 577, 40, itemsize)
        assert knn.tile_memory(b, pc, 577, 40, itemsize) <= knn.DEFAULT_TILE_MEMORY
        assert b == knn.DEFAULT_TILE and pc >= 1
    assert knn.plan_tiles(100_000, 8, 577, 40, 4, memory=16 * GiB) == (2048, 8)
    # Too small for the largest tile: b halves until pc = 1 fits, then pc grows.
    b, pc = knn.plan_tiles(100_000, 8, 64, 12, 4, memory=GiB // 4)
    assert knn.tile_memory(b, pc, 64, 12, 4) <= GiB // 4
    assert knn.tile_memory(2 * b, 1, 64, 12, 4) > GiB // 4
    assert pc == 8 or knn.tile_memory(b, pc + 1, 64, 12, 4) > GiB // 4
    assert knn.plan_tiles(10, 3, 5, 6, 4) == (16, 3)  # small M: one small tile
    for bad in ({"tile": 0}, {"perm_chunk": 0}, {"memory": 0}):
        with pytest.raises(ValueError):
            knn.plan_tiles(100, 2, 5, 6, 4, **bad)


def test_plan_tiles_respects_small_tiles_and_budgets():
    # Explicit bounds below 8 are honoured, and the plan never exceeds the budget.
    assert knn.plan_tiles(1000, 4, 31, 8, 4, tile=1) == (1, 4)
    assert knn.plan_tiles(1000, 4, 31, 8, 4, tile=3)[0] == 3
    need = knn.tile_memory(1, 1, 31, 8, 4)
    assert knn.plan_tiles(1000, 4, 31, 8, 4, memory=need) == (1, 1)
    with pytest.raises(ValueError, match="at least"):
        knn.plan_tiles(1000, 4, 31, 8, 4, memory=need - 1)
    # Many atoms: the atom-sized buffers shrink the tile.
    few = knn.plan_tiles(10_000, 4, 64, 8, 4, memory=3 * 2**20)
    many = knn.plan_tiles(10_000, 4, 64, 4000, 4, memory=3 * 2**20)
    assert many[0] * many[1] < few[0] * few[1]
    assert knn.tile_memory(*many, 64, 4000, 4) <= 3 * 2**20


def test_tile_one_matches_dense(ragged):
    X = ragged[:40]
    dist, idx = knn.knn_arrays(X, PERMS3, 6, tile=1, perm_chunk=2)
    mat = dense_matrix(X, PERMS3, kernel="eigen")
    np.testing.assert_allclose(dist, np.sort(mat, axis=1)[:, :6], atol=1e-5)
    np.testing.assert_array_equal(idx[:, 0], np.arange(40))


def test_plan_describes_what_runs():
    """The state is allocated for the padded fragment count the plan reports."""
    plan = knn.plan_knn(2049, 8, 2, 201, tile=2048)
    assert (plan.tile, plan.n_blocks, plan.padded_fragments) == (2048, 2, 4096)
    assert plan.state_bytes == 4096 * 201 * 8
    assert plan.n_tiles == 3 and plan.n_pairs == 2049 * 2048 // 2
    assert plan.tile_bytes == knn.tile_memory(2048, plan.perm_chunk, 201, 8, 4)
    assert plan.as_dict()["padded_fragments"] == 4096
    with jax.enable_x64(True):
        assert knn.plan_knn(10, 4, 1, 3, np.float64).state_bytes == 16 * 3 * 12
    assert knn.plan_knn(10, 4, 3, 3, perm_chunk=2).padded_perms == 4


def test_stream_runs_the_given_plan(ragged, monkeypatch):
    plan = knn.plan_knn(len(ragged), 6, 3, 5, tile=64, perm_chunk=2)
    seen = []
    real = knn._tri_step

    def spy(sd, si, X, *args, b, **kwargs):
        seen.append((sd.shape, X.shape, args[2].shape, b))
        return real(sd, si, X, *args, b=b, **kwargs)

    monkeypatch.setattr(knn, "_tri_step", spy)
    list(knn.knn_stream(ragged, PERMS3, plan))
    assert len(seen) == plan.n_tiles
    assert set(seen) == {((plan.padded_fragments, 5), (plan.padded_fragments, 6, 3),
                          (2, 2, 6), plan.tile)}
    with pytest.raises(ValueError, match="plan is for"):
        next(knn.knn_stream(ragged[:10], PERMS3, plan))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kernel", list(knn.NORMS))
@pytest.mark.parametrize("b, pc, k, n_atoms", [
    (256, 1, 577, 40), (512, 4, 64, 8), (128, 8, 2000, 12),
    (64, 4, 64, 4000), (32, 8, 10, 10_000), (1, 1, 31, 8), (8, 1, 31, 8)])
def test_tile_memory_estimate_covers_xla(kernel, dtype, b, pc, k, n_atoms):
    """The estimate is at least what XLA's CPU memory analysis reports."""
    M = 2 * b
    sds = jax.ShapeDtypeStruct
    with jax.enable_x64(dtype == np.float64):
        compiled = knn._tri_step.lower(
            sds((M, k), dtype), sds((M, k), np.int32), sds((M, n_atoms, 3), dtype),
            sds((M,), dtype), sds((M,), bool), sds((1, pc, n_atoms), np.int32),
            sds((), np.int32), sds((), np.int32), b=b, kernel=kernel, proper=False).compile()
    analysis = compiled.memory_analysis()
    if analysis is None:
        pytest.skip("no memory analysis on this backend")
    itemsize = np.dtype(dtype).itemsize
    assert analysis.temp_size_in_bytes <= knn.tile_memory(b, pc, k, n_atoms, itemsize)


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1e39])
def test_rejects_non_finite_coordinates(ragged, bad):
    X = ragged[:20].astype(np.float64)
    X[7, 2, 1] = bad  # 1e39 overflows float32
    plan = knn.plan_knn(20, 6, 3, 4)
    with pytest.raises(ValueError, match=r"non-finite coordinates.*\[7\]"):
        next(knn.knn_stream(X, PERMS3, plan))
