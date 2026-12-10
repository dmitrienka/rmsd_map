#!/usr/bin/env python3
"""RMSD kernels using closed-form eigenvalues instead of an SVD.

For a cross-covariance matrix R = AᵀB (3x3), the optimal superposition term is
the nuclear norm ‖R‖_* = Σ σᵢ, where σᵢ² are the eigenvalues of the symmetric
PSD matrix C = RᵀR. A 3x3 symmetric eigenproblem has a closed-form solution
(trigonometric solution of the characteristic cubic), which avoids the
iterative SVD entirely.

For proper rotations only, the smallest singular value is taken with the sign
of det R: σ₁ + σ₂ + sign(det R)·σ₃.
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


def nuclear_norm3(R, proper=False):
    """‖R‖_* for (..., 3, 3) matrices; with proper=True, σ₃ is signed by det R."""
    C = jnp.einsum("...ji,...jk->...ik", R, R)  # RᵀR
    sigma = jnp.sqrt(jnp.maximum(sym3_eigvals(C), 0))
    if proper:
        sign = jnp.where(_det3(R) < 0, -1, 1).astype(sigma.dtype)
        return sigma[..., 0] + sigma[..., 1] + sign * sigma[..., 2]
    return jnp.sum(sigma, axis=-1)


def _eigen_rmsd(A, B, perms, A_sq_sum, B_sq_sum, proper):
    N = A.shape[1]
    if A_sq_sum is None:
        A_sq_sum = jnp.sum(A**2, axis=[1, 2]) / N
    if B_sq_sum is None:
        B_sq_sum = jnp.sum(B**2, axis=[1, 2]) / N
    Ap = jnp.take(A, perms, axis=1)  # (B, P, N, 3)
    Rp = jnp.einsum("bpij,bik->bpjk", Ap, B)  # (B, P, 3, 3)
    S_term = jnp.max(nuclear_norm3(Rp, proper), axis=1) * 2 / N  # (B,)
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
