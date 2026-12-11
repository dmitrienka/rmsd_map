#!/usr/bin/env python3
"""Tests for the closed-form eigenvalue RMSD kernels (rmsd_map.rmsd.eigen_jax)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rmsd_map.rmsd.eigen_jax import (
    eigen_rmsd_improp,
    eigen_rmsd_improp_simple,
    eigen_rmsd_proper,
    eigen_rmsd_proper_simple,
    nuclear_norm3,
    nuclear_norm3_simple,
    sym3_eigvals,
)
from rmsd_map.rmsd.kabsch_jax import kabsch_rmsd_improp, kabsch_rmsd_proper

# Absolute RMSD tolerance (Å) against a float64 ground truth. In float32 even the
# SVD kernels only reach ~2.5e-3 Å near RMSD = 0, because MSD = A² + B² − 2Σσ/N
# cancels; the SVD kernels are run through the same tests as a control.
RMSD_ATOL_F32 = 5e-3
RMSD_ATOL_F64 = 1e-6


# ---------------------------------------------------------------- helpers

@pytest.fixture
def rng():
    return np.random.default_rng(42)


def random_rotations(rng, n):
    Q, _ = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    Q[np.linalg.det(Q) < 0, :, 0] *= -1
    return Q


def centered(X, dtype=np.float32):
    return (X - X.mean(axis=1, keepdims=True)).astype(dtype)


def rotate(R, X):
    return np.einsum("bij,bnj->bni", R, X)


def identity_perms(n_atoms):
    return np.arange(n_atoms, dtype=np.int32)[None, :]


def swap01_perms(n_atoms):
    return np.stack([np.arange(n_atoms),
                     np.r_[1, 0, np.arange(2, n_atoms)]]).astype(np.int32)


def make_pairs(rng, kind, n=500, n_atoms=12, scale=1.5):
    """Pairs (A, B) of centred structures, float32."""
    A = rng.normal(size=(n, n_atoms, 3)) * scale
    Rot = random_rotations(rng, n)
    if kind == "random":
        B = rng.normal(size=A.shape) * scale
    elif kind.startswith("near"):  # e.g. "near-1e-2": rotated copy + noise
        noise = float(kind.split("-", 1)[1])
        B = rotate(Rot, A + noise * rng.normal(size=A.shape))
    elif kind == "planar":
        A = A * [1, 1, 0]
        B = rotate(Rot, A + 1e-2 * rng.normal(size=A.shape))
    elif kind == "mirror":
        B = rotate(Rot, A * [1, 1, -1])
    elif kind == "collinear":
        # Exactly collinear atoms (rank-1 R), different lengths in A and B.
        x = np.linspace(-3, 3, n_atoms)
        line = np.c_[x, 0 * x, 0 * x]
        A = rotate(random_rotations(rng, n), np.repeat(line[None], n, 0))
        B = rotate(Rot, np.repeat(line[None] * [1.05, 1, 1], n, 0))
    elif kind == "carboxyl":
        # C–C(=O)O: 4 nearly coplanar atoms, as in the .cor test data.
        shape = np.array([[-1.5, 0, 0], [0, 0, 0], [0.62, 1.08, 0], [0.62, -1.08, 0]])
        A = shape + 1e-2 * rng.normal(size=(n,) + shape.shape)
        B = rotate(Rot, shape + 1e-2 * rng.normal(size=A.shape))
    elif kind in ("benzene", "linear"):
        # Symmetric shapes: repeated singular values of R (λ₁ ≈ λ₂, or λ₂ ≈ λ₃ ≈ 0).
        if kind == "benzene":
            a = np.linspace(0, 2 * np.pi, 7)[:-1]
            ring = np.c_[1.4 * np.cos(a), 1.4 * np.sin(a), 0 * a]
            shape = np.r_[ring, 1.78 * ring][:n_atoms]
        else:
            x = np.linspace(-3, 3, n_atoms)
            shape = np.c_[x, 0 * x, 0 * x]
        A = shape + 1e-3 * rng.normal(size=A.shape)
        B = rotate(Rot, shape + 1e-3 * rng.normal(size=A.shape))
    else:
        raise ValueError(kind)
    return centered(A), centered(B)


def reference_rmsd(A, B, perms, proper):
    """Ground-truth RMSD in float64 via numpy's SVD."""
    A, B = A.astype(np.float64), B.astype(np.float64)
    N = A.shape[1]
    R = np.einsum("bpij,bik->bpjk", A[:, perms], B)
    S = np.linalg.svd(R, compute_uv=False)
    if proper:
        S[..., 2] *= np.sign(np.linalg.det(R))
    msd = (A**2).sum((1, 2)) / N + (B**2).sum((1, 2)) / N - 2 * S.sum(-1).max(1) / N
    return np.sqrt(np.maximum(msd, 0))


# ------------------------------------------------- sym3_eigvals (cubic step)

class TestSym3Eigvals:
    def test_matches_numpy_random(self, rng):
        M = rng.normal(size=(1000, 3, 3))
        C = np.einsum("bji,bjk->bik", M, M)
        got = np.asarray(sym3_eigvals(jnp.asarray(C, jnp.float32)))
        ref = np.linalg.eigvalsh(C)[:, ::-1]
        np.testing.assert_allclose(got, ref, atol=1e-4 * np.abs(ref).max())

    def test_descending_order(self, rng):
        M = rng.normal(size=(1000, 3, 3))
        C = np.einsum("bji,bjk->bik", M, M).astype(np.float32)
        lam = np.asarray(sym3_eigvals(C))
        assert np.all(lam[:, 0] >= lam[:, 1]) and np.all(lam[:, 1] >= lam[:, 2])

    def test_scalar_multiple_of_identity(self):
        C = 2.5 * np.eye(3, dtype=np.float32)[None]
        lam = np.asarray(sym3_eigvals(C))
        assert np.all(np.isfinite(lam))
        np.testing.assert_allclose(lam, [[2.5, 2.5, 2.5]], atol=1e-6)

    def test_zero_matrix(self):
        lam = np.asarray(sym3_eigvals(np.zeros((1, 3, 3), np.float32)))
        np.testing.assert_array_equal(lam, [[0, 0, 0]])

    @pytest.mark.parametrize("eigs", [[3.0, 3.0, 1.0], [3.0, 1.0, 1.0], [4.0, 0.0, 0.0]])
    def test_repeated_eigenvalues(self, rng, eigs):
        Q = random_rotations(rng, 1)[0]
        C = (Q @ np.diag(eigs) @ Q.T).astype(np.float32)[None]
        lam = np.asarray(sym3_eigvals(C))
        assert np.all(np.isfinite(lam))
        # The acos step is ill-conditioned at repeated roots (error ~ √eps·λ),
        # so this only checks the eigenvalues themselves to 1e-3 · λ₁.
        np.testing.assert_allclose(lam[0], eigs, atol=1e-3 * max(eigs))

    def test_diagonal_unsorted(self):
        C = np.diag([1.0, 5.0, 3.0]).astype(np.float32)[None]
        np.testing.assert_allclose(np.asarray(sym3_eigvals(C))[0], [5, 3, 1], atol=1e-5)


# ------------------------------------------------------------ nuclear_norm3

class TestNuclearNorm3:
    def test_matches_svd_sum(self, rng):
        R = rng.normal(size=(1000, 3, 3))
        S = np.linalg.svd(R, compute_uv=False)
        got = np.asarray(nuclear_norm3(jnp.asarray(R, jnp.float32)))
        np.testing.assert_array_less(np.abs(got - S.sum(-1)), 1e-5 * S[:, 0])

    def test_proper_signs_smallest_singular_value(self, rng):
        R = rng.normal(size=(1000, 3, 3))
        S = np.linalg.svd(R, compute_uv=False)
        ref = S[:, 0] + S[:, 1] + np.sign(np.linalg.det(R)) * S[:, 2]
        got = np.asarray(nuclear_norm3(jnp.asarray(R, jnp.float32), proper=True))
        np.testing.assert_array_less(np.abs(got - ref), 1e-5 * S[:, 0])

    def test_proper_equals_improper_for_positive_det(self, rng):
        R = rng.normal(size=(1000, 3, 3))
        R[np.linalg.det(R) < 0, 0] *= -1
        R = jnp.asarray(R, jnp.float32)
        np.testing.assert_allclose(np.asarray(nuclear_norm3(R, proper=True)),
                                   np.asarray(nuclear_norm3(R)), rtol=1e-6)

    def test_rank_deficient(self, rng):
        # Planar / linear fragments give singular R.
        for rank in (1, 2):
            R = rng.normal(size=(200, 3, rank)) @ rng.normal(size=(200, rank, 3))
            S = np.linalg.svd(R, compute_uv=False)
            got = np.asarray(nuclear_norm3(jnp.asarray(R, jnp.float32)))
            assert np.all(np.isfinite(got))
            np.testing.assert_array_less(np.abs(got - S.sum(-1)), 1e-5 * S[:, 0])


class TestNuclearNorm3Simple:
    """The simple form is only expected to be accurate for well-conditioned R."""

    def test_matches_svd_sum(self, rng):
        R = rng.normal(size=(1000, 3, 3))
        S = np.linalg.svd(R, compute_uv=False)
        got = np.asarray(nuclear_norm3_simple(jnp.asarray(R, jnp.float32)))
        np.testing.assert_array_less(np.abs(got - S.sum(-1)), 1e-3 * S[:, 0])

    def test_proper_signs_smallest_singular_value(self, rng):
        R = rng.normal(size=(1000, 3, 3))
        S = np.linalg.svd(R, compute_uv=False)
        ref = S[:, 0] + S[:, 1] + np.sign(np.linalg.det(R)) * S[:, 2]
        got = np.asarray(nuclear_norm3_simple(jnp.asarray(R, jnp.float32), proper=True))
        np.testing.assert_array_less(np.abs(got - ref), 1e-3 * S[:, 0])

    def test_agrees_with_enhanced_in_f64(self, rng):
        with jax.enable_x64(True):
            R = jnp.asarray(rng.normal(size=(1000, 3, 3)))
            for proper in (False, True):
                np.testing.assert_allclose(np.asarray(nuclear_norm3_simple(R, proper)),
                                           np.asarray(nuclear_norm3(R, proper)), rtol=1e-6)


# ------------------------------------------------------ RMSD kernels: exact

class TestKernelKnownAnswers:
    def test_rotated_copy_is_zero(self, rng):
        A, B = make_pairs(rng, "near-0")
        perms = identity_perms(A.shape[1])
        for kernel in (eigen_rmsd_improp, eigen_rmsd_proper):
            rmsd = np.asarray(kernel(A, B, perms)["RMSD"])
            np.testing.assert_allclose(rmsd, 0, atol=RMSD_ATOL_F32)

    def test_mirror_image(self, rng):
        A, B = make_pairs(rng, "mirror")
        perms = identity_perms(A.shape[1])
        improp = np.asarray(eigen_rmsd_improp(A, B, perms)["RMSD"])
        proper = np.asarray(eigen_rmsd_proper(A, B, perms)["RMSD"])
        np.testing.assert_allclose(improp, 0, atol=RMSD_ATOL_F32)
        assert np.all(proper > 0.1)

    def test_permutation_is_used(self, rng):
        # B is A with atoms 0 and 1 swapped: zero only if the swap is allowed.
        A, _ = make_pairs(rng, "random", n=50)
        B = A[:, np.r_[1, 0, np.arange(2, A.shape[1])]]
        no_swap = np.asarray(eigen_rmsd_improp(A, B, identity_perms(A.shape[1]))["RMSD"])
        swap = np.asarray(eigen_rmsd_improp(A, B, swap01_perms(A.shape[1]))["RMSD"])
        assert np.all(no_swap > 0.1)
        np.testing.assert_allclose(swap, 0, atol=RMSD_ATOL_F32)

    def test_precomputed_square_sums(self, rng):
        A, B = make_pairs(rng, "random", n=50)
        perms = swap01_perms(A.shape[1])
        N = A.shape[1]
        a2 = (A**2).sum((1, 2)) / N
        b2 = (B**2).sum((1, 2)) / N
        for kernel in (eigen_rmsd_improp, eigen_rmsd_proper):
            np.testing.assert_allclose(np.asarray(kernel(A, B, perms, a2, b2)["RMSD"]),
                                       np.asarray(kernel(A, B, perms)["RMSD"]), rtol=1e-6)

    def test_output_shape_and_dtype(self, rng):
        A, B = make_pairs(rng, "random", n=7)
        out = eigen_rmsd_proper(A, B, swap01_perms(A.shape[1]))
        assert set(out) == {"RMSD"}
        assert out["RMSD"].shape == (7,)
        assert out["RMSD"].dtype == jnp.float32


# ------------------------------------- RMSD kernels vs float64 ground truth
# The Kabsch (SVD) kernels go through the same checks as a control: they show
# that each tolerance is reachable in that precision.

KINDS = ["random", "near-1e-2", "near-1e-4", "near-0", "planar", "mirror",
         "benzene", "linear", "collinear", "carboxyl"]
KERNELS = {
    "eigen_improp": (eigen_rmsd_improp, False),
    "eigen_proper": (eigen_rmsd_proper, True),
    "simple_improp": (eigen_rmsd_improp_simple, False),
    "simple_proper": (eigen_rmsd_proper_simple, True),
    "kabsch_improp": (kabsch_rmsd_improp, False),
    "kabsch_proper": (kabsch_rmsd_proper, True),
}


# Cases where the simple Σ√λᵢ kernels are known to miss the tolerance.
SIMPLE_INACCURATE = {
    "f32": {"planar", "benzene", "collinear", "carboxyl"},
    "f64": {"planar", "benzene", "linear", "collinear"},
}


# Only on older JAX: mirror reaches 5.7e-3 Å in f32 on jax 0.10 (the newest
# release for Python 3.11) and stays within tolerance on jax >= 0.11.
if tuple(int(v) for v in jax.__version__.split(".")[:2]) < (0, 11):
    SIMPLE_INACCURATE["f32"] = SIMPLE_INACCURATE["f32"] | {"mirror"}


def mark_known_inaccurate(request, precision, kind, kernel):
    if kernel.startswith("simple") and kind in SIMPLE_INACCURATE[precision]:
        request.applymarker(pytest.mark.xfail(
            reason="simple kernel: √λ and acos lose accuracy for this shape",
            strict=False))


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("kind", KINDS)
def test_rmsd_accuracy_f32(request, rng, kind, kernel):
    mark_known_inaccurate(request, "f32", kind, kernel)
    fn, proper = KERNELS[kernel]
    A, B = make_pairs(rng, kind)
    perms = swap01_perms(A.shape[1])
    got = np.asarray(fn(A, B, perms)["RMSD"])
    np.testing.assert_allclose(got, reference_rmsd(A, B, perms, proper),
                               atol=RMSD_ATOL_F32)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("kind", KINDS)
def test_rmsd_accuracy_f64(request, rng, kind, kernel):
    mark_known_inaccurate(request, "f64", kind, kernel)
    fn, proper = KERNELS[kernel]
    with jax.enable_x64(True):
        A, B = make_pairs(rng, kind)
        A, B = A.astype(np.float64), B.astype(np.float64)
        perms = swap01_perms(A.shape[1])
        got = np.asarray(fn(A, B, perms)["RMSD"])
    np.testing.assert_allclose(got, reference_rmsd(A, B, perms, proper),
                               atol=RMSD_ATOL_F64)
