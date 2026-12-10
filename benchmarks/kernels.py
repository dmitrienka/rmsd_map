#!/usr/bin/env python3
"""Accuracy and speed of the RMSD kernels, in float32 and float64.

Kernels compared (all RMSD-only, same signature as kabsch_rmsd_improp):

  svd       kabsch_jax.kabsch_rmsd_improp, and for proper rotations
            svd_rmsd_proper below: an RMSD-only version of
            kabsch_jax.kabsch_full_proper. The library kernel also returns the
            rotation and transformed coordinates, which would make the speed
            comparison unfair; it is listed separately as `svd_full`.
  simple    eigen_jax.eigen_rmsd_*_simple: ‖R‖_* = Σ√λᵢ, all eigenvalues of
            RᵀR from the trigonometric cubic.
  enhanced  eigen_jax.eigen_rmsd_improp / eigen_rmsd_proper: λ₁ from the cubic,
            σ₂ ± σ₃ from invariants of R.

Run:
    python benchmarks/kernels.py                    # everything, both precisions
    python benchmarks/kernels.py --only accuracy --precision f64
    python benchmarks/kernels.py --quick            # smaller, for a smoke run
Output is Markdown, so results can be pasted below.

Method
------
Accuracy: for each fragment shape, `n` random pairs (A, B) are generated with
a fixed seed, B in a random orientation; RMSD from each kernel is compared to
a float64 NumPy SVD ground truth. Reported: max |error| in Å over all pairs;
"median RMSD" is the improper-rotation ground truth (hence ~0 for mirror).
Near RMSD = 0, no kernel can beat ~sqrt(eps·(A² + B²)) because
MSD = A² + B² − 2Σσ/N cancels: ~1e-3 Å in float32, ~1e-7 Å in float64.

Speed: median wall time of one jitted call on a batch of 4096 pairs, for a few
(atoms N, permutations P) shapes, after a warm-up call. Reported in million
pair-permutations per second (B·P / time), so different P compare directly.

Recorded results
----------------
JAX 0.12.1, CPU backend, 4 cores (cloud container), `python benchmarks/kernels.py`.
GPU not measured. Speed varies by about ±30% between runs on this machine;
compare ratios, not absolutes. Three runs agreed on the ordering below.

Accuracy, max |RMSD error| (Å) vs float64 ground truth (n = 2000 pairs)

float32
| shape      | median RMSD | svd improper | simple improper | enhanced improper | svd proper | simple proper | enhanced proper |
|------------|---------|---------|---------|---------|---------|---------|---------|
| random     | 2.6e+00 | 6.5e-07 | 4.0e-04 | 5.7e-07 | 6.9e-07 | 4.0e-04 | 6.4e-07 |
| near 1e-2  | 1.6e-02 | 1.8e-04 | 1.2e-03 | 1.3e-04 | 1.8e-04 | 1.2e-03 | 1.3e-04 |
| near 1e-4  | 1.6e-04 | 2.2e-03 | 4.0e-03 | 1.7e-03 | 2.0e-03 | 4.0e-03 | 1.7e-03 |
| planar     | 1.6e-02 | 1.0e-04 | 2.3e-02 | 1.0e-04 | 1.0e-04 | 2.3e-02 | 1.0e-04 |
| mirror     | 8.4e-08 | 2.1e-03 | 5.8e-03 | 1.8e-03 | 2.2e-06 | 1.4e-04 | 1.2e-06 |
| benzene    | 2.1e-03 | 1.5e-03 | 3.1e-03 | 6.3e-04 | 7.1e-04 | 3.8e-02 | 4.6e-04 |
| linear     | 2.0e-03 | 8.0e-04 | 3.0e-03 | 6.4e-04 | 7.3e-04 | 3.0e-03 | 4.7e-04 |
| collinear  | 9.4e-02 | 2.1e-05 | 9.4e-02 | 8.8e-06 | 2.1e-05 | 9.4e-02 | 8.8e-06 |
| carboxyl   | 1.5e-02 | 1.1e-04 | 2.0e-02 | 3.6e-05 | 4.2e-05 | 2.0e-02 | 3.6e-05 |

float64
| shape      | median RMSD | svd improper | simple improper | enhanced improper | svd proper | simple proper | enhanced proper |
|------------|---------|---------|---------|---------|---------|---------|---------|
| random     | 2.6e+00 | 1.3e-15 | 1.3e-10 | 1.3e-15 | 1.3e-15 | 1.3e-10 | 1.3e-15 |
| near 1e-2  | 1.6e-02 | 4.9e-13 | 9.8e-12 | 3.3e-13 | 3.7e-13 | 9.8e-12 | 3.3e-13 |
| near 1e-4  | 1.6e-04 | 3.9e-11 | 2.0e-10 | 3.2e-11 | 4.1e-11 | 2.0e-10 | 3.2e-11 |
| planar     | 1.6e-02 | 2.8e-13 | 1.9e-05 | 2.8e-13 | 2.8e-13 | 1.9e-05 | 2.8e-13 |
| mirror     | 0.0e+00 | 1.0e-07 | 2.7e-07 | 8.4e-08 | 2.9e-15 | 4.7e-13 | 4.7e-15 |
| benzene    | 2.1e-03 | 1.8e-12 | 1.5e-05 | 1.8e-12 | 1.6e-12 | 1.5e-05 | 1.8e-12 |
| linear     | 2.0e-03 | 1.5e-12 | 2.9e-03 | 1.6e-12 | 1.5e-12 | 3.0e-03 | 1.6e-12 |
| collinear  | 9.4e-02 | 3.1e-14 | 3.5e-03 | 3.4e-14 | 3.1e-14 | 3.5e-03 | 3.4e-14 |
| carboxyl   | 1.5e-02 | 1.5e-13 | 6.1e-07 | 1.1e-13 | 1.2e-13 | 6.1e-07 | 1.1e-13 |

Speed, million pair-permutations / s (batch 4096; higher is better)

float32
| N  | P  | svd improper | simple improper | enhanced improper | svd proper | svd_full proper | simple proper | enhanced proper |
|----|----|------|------|------|------|------|------|------|
|  4 |  2 | 0.6 | 2.2 | 3.1 | 0.7 | 0.4 | 2.3 | 2.6 |
| 12 | 12 | 0.7 | 6.4 | 10.8 | 0.6 | 0.4 | 7.0 | 10.5 |
| 30 |  4 | 0.6 | 5.9 | 6.7 | 0.6 | 0.4 | 6.8 | 8.1 |

float64
| N  | P  | svd improper | simple improper | enhanced improper | svd proper | svd_full proper | simple proper | enhanced proper |
|----|----|------|------|------|------|------|------|------|
|  4 |  2 | 0.8 | 4.0 | 3.5 | 0.8 | 0.3 | 3.6 | 3.3 |
| 12 | 12 | 0.8 | 5.7 | 8.2 | 0.7 | 0.3 | 5.8 | 8.5 |
| 30 |  4 | 0.5 | 4.6 | 5.5 | 0.6 | 0.3 | 3.7 | 4.5 |

Conclusions
-----------
* enhanced is as accurate as the SVD kernels for every shape, in both
  precisions (equal or slightly better), and about 4-18x faster than SVD.
* simple is not faster than enhanced here (equal at N=4, P=2, slower at
  N=12, P=12), and it is inaccurate for planar, symmetric (benzene), linear
  and collinear fragments: up to 3.5e-3 Å error in float64 and 9e-2 Å in
  float32, comparable to the RMSDs being measured. Keep it for reference.
* float64 costs little on this CPU. Near-zero RMSDs in float32 are limited to
  ~2e-3 Å for every kernel, because MSD = A² + B² − 2Σσ/N cancels.
"""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

from rmsd_map.rmsd.eigen_jax import (
    eigen_rmsd_improp,
    eigen_rmsd_improp_simple,
    eigen_rmsd_proper,
    eigen_rmsd_proper_simple,
)
from rmsd_map.rmsd.kabsch_jax import kabsch_full_proper, kabsch_rmsd_improp


@jax.jit
def svd_rmsd_proper(A, B, perms, A_sq_sum=None, B_sq_sum=None):
    """RMSD-only Kabsch with proper rotations: σ₁ + σ₂ + sign(det R)·σ₃."""
    N = A.shape[1]
    if A_sq_sum is None:
        A_sq_sum = jnp.sum(A**2, axis=[1, 2]) / N
    if B_sq_sum is None:
        B_sq_sum = jnp.sum(B**2, axis=[1, 2]) / N
    Rp = jnp.einsum("bpij,bik->bpjk", jnp.take(A, perms, axis=1), B)
    S = jnp.linalg.svd(Rp, compute_uv=False)
    sign = jnp.where(jnp.linalg.det(Rp) < 0, -1, 1).astype(S.dtype)
    norm = S[..., 0] + S[..., 1] + sign * S[..., 2]
    MSD = jnp.maximum(A_sq_sum + B_sq_sum - jnp.max(norm, axis=1) * 2 / N, 0.0)
    return {"RMSD": jnp.sqrt(MSD)}


# name -> (kernel, proper)
KERNELS = {
    "svd improper": (kabsch_rmsd_improp, False),
    "simple improper": (eigen_rmsd_improp_simple, False),
    "enhanced improper": (eigen_rmsd_improp, False),
    "svd proper": (svd_rmsd_proper, True),
    "svd_full proper": (kabsch_full_proper, True),
    "simple proper": (eigen_rmsd_proper_simple, True),
    "enhanced proper": (eigen_rmsd_proper, True),
}
ACCURACY_KERNELS = [k for k in KERNELS if k != "svd_full proper"]  # same numbers as svd proper

SHAPES = ["random", "near 1e-2", "near 1e-4", "planar", "mirror", "benzene",
          "linear", "collinear", "carboxyl"]
SPEED_SIZES = [(4, 2), (12, 12), (30, 4)]  # (atoms N, permutations P)


# ------------------------------------------------------------------ data

def random_rotations(rng, n):
    Q, _ = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    Q[np.linalg.det(Q) < 0, :, 0] *= -1
    return Q


def rotate(R, X):
    return np.einsum("bij,bnj->bni", R, X)


def make_pairs(rng, shape, n):
    """n pairs of centred structures (float64) of the given shape."""
    Rot = random_rotations(rng, n)
    N = 12
    if shape == "random":
        A = rng.normal(size=(n, N, 3)) * 1.5
        B = rng.normal(size=(n, N, 3)) * 1.5
    elif shape.startswith("near"):  # rotated copy plus noise
        A = rng.normal(size=(n, N, 3)) * 1.5
        B = rotate(Rot, A + float(shape.split()[1]) * rng.normal(size=A.shape))
    elif shape == "planar":
        A = rng.normal(size=(n, N, 3)) * 1.5 * [1, 1, 0]
        B = rotate(Rot, A + 1e-2 * rng.normal(size=A.shape))
    elif shape == "mirror":
        A = rng.normal(size=(n, N, 3)) * 1.5
        B = rotate(Rot, A * [1, 1, -1])
    elif shape in ("benzene", "linear"):
        if shape == "benzene":
            a = np.linspace(0, 2 * np.pi, 7)[:-1]
            ring = np.c_[1.4 * np.cos(a), 1.4 * np.sin(a), 0 * a]
            base = np.r_[ring, 1.78 * ring]
        else:
            x = np.linspace(-3, 3, N)
            base = np.c_[x, 0 * x, 0 * x]
        A = base + 1e-3 * rng.normal(size=(n, N, 3))
        B = rotate(Rot, base + 1e-3 * rng.normal(size=(n, N, 3)))
    elif shape == "collinear":  # exact lines, B 5% longer
        x = np.linspace(-3, 3, N)
        line = np.repeat(np.c_[x, 0 * x, 0 * x][None], n, 0)
        A = rotate(random_rotations(rng, n), line)
        B = rotate(Rot, line * [1.05, 1, 1])
    elif shape == "carboxyl":  # C–C(=O)O, 4 nearly coplanar atoms
        base = np.array([[-1.5, 0, 0], [0, 0, 0], [0.62, 1.08, 0], [0.62, -1.08, 0]])
        A = base + 1e-2 * rng.normal(size=(n, 4, 3))
        B = rotate(Rot, base + 1e-2 * rng.normal(size=(n, 4, 3)))
    else:
        raise ValueError(shape)
    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)
    return A, B


def swap01_perms(N):
    return np.stack([np.arange(N), np.r_[1, 0, np.arange(2, N)]]).astype(np.int32)


def reference_rmsd(A, B, perms, proper):
    """Ground truth: float64 NumPy SVD."""
    N = A.shape[1]
    R = np.einsum("bpij,bik->bpjk", A[:, perms], B)
    S = np.linalg.svd(R, compute_uv=False)
    if proper:
        S[..., 2] *= np.sign(np.linalg.det(R))
    msd = (A**2).sum((1, 2)) / N + (B**2).sum((1, 2)) / N - 2 * S.sum(-1).max(1) / N
    return np.sqrt(np.maximum(msd, 0))


# ------------------------------------------------------------ benchmarks

def accuracy(precision, n):
    """{shape: (median RMSD, {kernel: max |error|})}"""
    dtype = np.float32 if precision == "f32" else np.float64
    results = {}
    for i, shape in enumerate(SHAPES):
        A, B = make_pairs(np.random.default_rng(i), shape, n)
        A, B = A.astype(dtype), B.astype(dtype)  # ground truth uses the rounded input
        perms = swap01_perms(A.shape[1])
        A64, B64 = A.astype(np.float64), B.astype(np.float64)
        truth = {p: reference_rmsd(A64, B64, perms, p) for p in (False, True)}
        errors = {}
        for name in ACCURACY_KERNELS:
            fn, proper = KERNELS[name]
            got = np.asarray(fn(A, B, perms)["RMSD"], dtype=np.float64)
            errors[name] = np.abs(got - truth[proper]).max()
        results[shape] = (np.median(truth[False]), errors)
    return results


def speed(precision, batch, repeats):
    """{(N, P): {kernel: million pair-permutations per second}}"""
    dtype = np.float32 if precision == "f32" else np.float64
    rng = np.random.default_rng(0)
    results = {}
    for N, P in SPEED_SIZES:
        A = jax.device_put(rng.normal(size=(batch, N, 3)).astype(dtype))
        B = jax.device_put(rng.normal(size=(batch, N, 3)).astype(dtype))
        perms = jax.device_put(np.stack([rng.permutation(N) for _ in range(P)]).astype(np.int32))
        rates = {}
        for name, (fn, _) in KERNELS.items():
            fn(A, B, perms)["RMSD"].block_until_ready()  # compile + warm up
            times = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                fn(A, B, perms)["RMSD"].block_until_ready()
                times.append(time.perf_counter() - t0)
            rates[name] = batch * P / np.median(times) / 1e6
        results[(N, P)] = rates
    return results


# ---------------------------------------------------------------- output

def accuracy_table(results):
    names = ACCURACY_KERNELS
    lines = ["| shape      | median RMSD | " + " | ".join(names) + " |",
             "|------------|---------|" + "---------|" * len(names)]
    for shape, (median, errors) in results.items():
        lines.append(f"| {shape:<10s} | {median:.1e} | "
                     + " | ".join(f"{errors[k]:.1e}" for k in names) + " |")
    return "\n".join(lines)


def speed_table(results):
    names = list(KERNELS)
    lines = ["| N  | P  | " + " | ".join(names) + " |",
             "|----|----|" + "------|" * len(names)]
    for (N, P), rates in results.items():
        lines.append(f"| {N:2d} | {P:2d} | " + " | ".join(f"{rates[k]:.1f}" for k in names) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--precision", choices=["f32", "f64", "both"], default="both")
    parser.add_argument("--only", choices=["accuracy", "speed"])
    parser.add_argument("--quick", action="store_true", help="fewer pairs and repeats")
    args = parser.parse_args()
    precisions = ["f32", "f64"] if args.precision == "both" else [args.precision]
    n_pairs, batch, repeats = (200, 1024, 3) if args.quick else (2000, 4096, 20)

    print(f"JAX {jax.__version__}, devices: {jax.devices()}\n")
    if args.only != "speed":
        print(f"Accuracy, max |RMSD error| (Å) vs float64 ground truth (n = {n_pairs} pairs)\n")
        for precision in precisions:
            with jax.enable_x64(precision == "f64"):
                print(f"{'float32' if precision == 'f32' else 'float64'}")
                print(accuracy_table(accuracy(precision, n_pairs)) + "\n")
    if args.only != "accuracy":
        print(f"Speed, million pair-permutations / s (batch {batch}; higher is better)\n")
        for precision in precisions:
            with jax.enable_x64(precision == "f64"):
                print(f"{'float32' if precision == 'f32' else 'float64'}")
                print(speed_table(speed(precision, batch, repeats)) + "\n")


if __name__ == "__main__":
    main()
