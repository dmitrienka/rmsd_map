#!/usr/bin/env python3
"""RMSD kernels using closed-form eigenvalues instead of an SVD.

For a cross-covariance matrix R = AᵀB (3x3), the optimal superposition term is
the nuclear norm ‖R‖_* = Σ σᵢ, where σᵢ² are the eigenvalues of the symmetric
PSD matrix C = RᵀR. Its eigenvalues have a closed form (the trigonometric
solution of the characteristic cubic), so no iterative SVD is needed.

For proper rotations only, the smallest singular value is taken with the sign
of det R: σ₁ + σ₂ + sign(det R)·σ₃.

Two variants:
  * simple   (nuclear_norm3_simple, eigen_rmsd_*_simple): Σ√λᵢ with all three
    eigenvalues from the cubic. Fewest operations, but loses accuracy for
    planar, highly symmetric and linear fragments.
  * enhanced (nuclear_norm3, eigen_rmsd_improp/proper): only λ₁ from the
    cubic, σ₂ ± σ₃ from invariants of R. As accurate as the SVD kernels.
See benchmarks/kernels.py for measured accuracy and speed.
"""

import jax
import jax.numpy as jnp


def _det3(M):
    """Determinant of (..., 3, 3) matrices by cofactor expansion."""
    return (M[..., 0, 0] * (M[..., 1, 1] * M[..., 2, 2] - M[..., 1, 2] * M[..., 2, 1])
            - M[..., 0, 1] * (M[..., 1, 0] * M[..., 2, 2] - M[..., 1, 2] * M[..., 2, 0])
            + M[..., 0, 2] * (M[..., 1, 0] * M[..., 2, 1] - M[..., 1, 1] * M[..., 2, 0]))


def sym3_eigvals(C):
    """Eigenvalues λ₁ ≥ λ₂ ≥ λ₃ of symmetric (..., 3, 3) matrices.

    Trigonometric solution of the characteristic cubic:
      q = tr C / 3,  p = ‖C − qI‖_F / √6,  B = (C − qI) / p,
      φ = acos(det B / 2) / 3,
      λ₁ = q + 2p cos φ,  λ₃ = q + 2p cos(φ + 2π/3),  λ₂ = 3q − λ₁ − λ₃.
    Returns an array of shape (..., 3).
    """
    q = jnp.trace(C, axis1=-2, axis2=-1) / 3
    D = C - q[..., None, None] * jnp.eye(3, dtype=C.dtype)
    p = jnp.sqrt(jnp.sum(D * D, axis=(-2, -1)) / 6)
    # p == 0 means C = qI: every eigenvalue is q and the angle term drops out.
    p_safe = jnp.where(p > 0, p, 1)
    r = jnp.clip(_det3(D / p_safe[..., None, None]) / 2, -1, 1)
    phi = jnp.arccos(r) / 3
    l1 = q + 2 * p * jnp.cos(phi)
    l3 = q + 2 * p * jnp.cos(phi + 2 * jnp.pi / 3)
    l2 = 3 * q - l1 - l3
    return jnp.stack([l1, l2, l3], axis=-1)


def nuclear_norm3_simple(R, proper=False):
    """‖R‖_* = Σ√λᵢ(RᵀR) with all eigenvalues from the cubic; σ₃ signed by det R
    when proper=True.

    Taking σ = √λ loses half the digits of small singular values (planar
    fragments), and the acos step loses accuracy at repeated eigenvalues
    (symmetric and linear fragments); see nuclear_norm3 for the accurate form.
    """
    C = jnp.einsum("...ji,...jk->...ik", R, R)  # RᵀR
    sigma = jnp.sqrt(jnp.maximum(sym3_eigvals(C), 0))
    if proper:
        sign = jnp.where(_det3(R) < 0, -1, 1).astype(sigma.dtype)
        return sigma[..., 0] + sigma[..., 1] + sign * sigma[..., 2]
    return jnp.sum(sigma, axis=-1)


def _cofactor_sq_norm(R):
    """Σ of squared 2x2 minors of R = λ₁λ₂ + λ₁λ₃ + λ₂λ₃ of RᵀR (Cauchy–Binet)."""
    total = 0
    for i0, i1 in ((0, 1), (0, 2), (1, 2)):
        for j0, j1 in ((0, 1), (0, 2), (1, 2)):
            m = R[..., i0, j0] * R[..., i1, j1] - R[..., i0, j1] * R[..., i1, j0]
            total = total + m * m
    return total


def nuclear_norm3(R, proper=False):
    """‖R‖_* for (..., 3, 3) matrices; with proper=True, σ₃ is signed by det R.

    Only the largest eigenvalue λ₁ of C = RᵀR is taken from the trigonometric
    cubic. σ₂ and σ₃ are not taken as √λ₂, √λ₃, which loses half the digits
    when they are small (planar fragments) and fails when λ₂ ≈ λ₃ ≈ 0 (linear
    fragments). Their sum is built from invariants of R instead:
      c₁ = λ₁λ₂ + λ₁λ₃ + λ₂λ₃ = Σ (2x2 minors of R)²   (Cauchy–Binet),
      λ₂ + λ₃ = (c₁ − (det R)² / λ₁) / λ₁,
      σ₂σ₃ = det R / σ₁   (signed for proper rotations, |det R| otherwise),
      σ₂ ± σ₃ = √(λ₂ + λ₃ ± 2 σ₂σ₃),   with |σ₂σ₃| ≤ (λ₂ + λ₃)/2 enforced,
    and λ₁ is refined once as tr C − (λ₂ + λ₃).
    """
    C = jnp.einsum("...ji,...jk->...ik", R, R)  # RᵀR
    trC = jnp.trace(C, axis1=-2, axis2=-1)
    c1 = _cofactor_sq_norm(R)
    detR = _det3(R)
    detC = detR * detR

    def small_sum(l1):  # λ₂ + λ₃ given λ₁ (l1 > 0)
        return (c1 - detC / l1) / l1

    l1 = sym3_eigvals(C)[..., 0]
    positive = l1 > 0  # l1 == 0 only for R == 0, where the norm is 0
    l1 = jnp.where(positive, l1, 1)
    # At an exact double root λ₂ = λ₃ the acos step loses half the digits of
    # λ₁ itself; one step of λ₁ = tr C − (λ₂ + λ₃) restores them.
    l1 = jnp.maximum(trC - small_sum(l1), jnp.finfo(R.dtype).tiny)
    s1 = jnp.sqrt(l1)
    l23 = jnp.maximum(small_sum(l1), 0)
    # |σ₂σ₃| ≤ (λ₂ + λ₃)/2. When R is (nearly) rank 1, det R is rounding noise of
    # size ~eps·σ₁³ while λ₂ + λ₃ is still accurate; the bound removes the noise.
    s2s3 = jnp.clip((detR if proper else jnp.abs(detR)) / s1, -l23 / 2, l23 / 2)
    rest = jnp.sqrt(jnp.maximum(l23 + 2 * s2s3, 0))  # σ₂ ± σ₃
    return jnp.where(positive, s1 + rest, 0)


def _eigen_rmsd(A, B, perms, A_sq_sum, B_sq_sum, proper, norm=nuclear_norm3):
    N = A.shape[1]
    if A_sq_sum is None:
        A_sq_sum = jnp.sum(A**2, axis=[1, 2]) / N
    if B_sq_sum is None:
        B_sq_sum = jnp.sum(B**2, axis=[1, 2]) / N
    Ap = jnp.take(A, perms, axis=1)  # (B, P, N, 3)
    Rp = jnp.einsum("bpij,bik->bpjk", Ap, B)  # (B, P, 3, 3)
    S_term = jnp.max(norm(Rp, proper), axis=1) * 2 / N  # (B,)
    MSD = jnp.maximum(A_sq_sum + B_sq_sum - S_term, 0.0)
    return {"RMSD": jnp.sqrt(MSD)}


@jax.jit
def eigen_rmsd_improp(A,  # (B, N, 3), B - batch size, N - number of atoms
                      B,  # (B, N, 3)
                      perms,  # (P, N)
                      A_sq_sum=None,  # (B,)
                      B_sq_sum=None):  # (B,)
    """RMSD allowing improper rotations; drop-in for kabsch_rmsd_improp."""
    return _eigen_rmsd(A, B, perms, A_sq_sum, B_sq_sum, proper=False)


@jax.jit
def eigen_rmsd_proper(A,  # (B, N, 3)
                      B,  # (B, N, 3)
                      perms,  # (P, N)
                      A_sq_sum=None,  # (B,)
                      B_sq_sum=None):  # (B,)
    """RMSD over proper rotations only; RMSD-only counterpart of kabsch_full_proper."""
    return _eigen_rmsd(A, B, perms, A_sq_sum, B_sq_sum, proper=True)


@jax.jit
def eigen_rmsd_improp_simple(A, B, perms, A_sq_sum=None, B_sq_sum=None):
    """eigen_rmsd_improp with the simple Σ√λᵢ norm (less accurate, see module doc)."""
    return _eigen_rmsd(A, B, perms, A_sq_sum, B_sq_sum, proper=False,
                       norm=nuclear_norm3_simple)


@jax.jit
def eigen_rmsd_proper_simple(A, B, perms, A_sq_sum=None, B_sq_sum=None):
    """eigen_rmsd_proper with the simple Σ√λᵢ norm (less accurate, see module doc)."""
    return _eigen_rmsd(A, B, perms, A_sq_sum, B_sq_sum, proper=True,
                       norm=nuclear_norm3_simple)
