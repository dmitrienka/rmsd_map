#!/usr/bin/env python3
"""Exact k-nearest-neighbour lists by RMSD, built on the device in tiles.

Instead of a dense M x M distance matrix, this keeps, for every fragment, its
k' nearest neighbours (self included, in column 0 at distance 0), updated on
the device while the pairwise RMSDs are computed.

Scheme (triangular tiles in block-row order):

* The M fragments are padded to Mp = nb * b and cut into nb blocks of b rows.
  Tiles (I, J) with I <= J are visited row by row: I = 0..nb-1, J = I..nb-1.
* A tile computes the dense (b, b) RMSD block D between blocks I and J. The
  covariance matrices come from one matrix product per permutation chunk, and
  a `lax.scan` over the chunks keeps the running best superposition term, so
  the (b, b, P, 3, 3) tensor is never materialised.
* The running state is `sd (Mp, k')` distances and `si (Mp, k')` indices,
  ascending. A tile merges D into the rows of block I and D^T into the rows of
  block J (not on the diagonal tile, where D already holds both orders).
  Every unordered pair is computed once.
* After block row I, the rows of block I are final: they got J < I candidates
  earlier through D^T and J >= I now. They are copied to the host then.

The step is jitted once per (Mp, N, P) shape with the state donated, so it is
updated in place and the whole run compiles one step.

The triangular scheme assumes d(i, j) = d(j, i), which holds when the
permutations form a group (e.g. all automorphisms of the fragment).
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from rmsd_map.rmsd.eigen_jax import _det3, nuclear_norm3, nuclear_norm3_simple
from rmsd_map.rmsd.pipelines import _check_dtype

DEFAULT_TILE = 2048
DEFAULT_PERM_CHUNK = 8
DEFAULT_TILE_MEMORY = 2 * 2**30  # bytes of temporaries per tile step


def _svd_norm(R, proper=False):
    """‖R‖_* from an SVD; σ₃ signed by det R when proper=True."""
    S = jnp.linalg.svd(R, compute_uv=False)
    if proper:
        sign = jnp.where(_det3(R) < 0, -1, 1).astype(S.dtype)
        return S[..., 0] + S[..., 1] + sign * S[..., 2]
    return jnp.sum(S, axis=-1)


# Nuclear norms of (..., 3, 3) covariance matrices, by --kernel name. The same
# names as pipelines.RMSD_KERNELS, which wrap the same norms.
NORMS = {
    "svd": _svd_norm,
    "eigen": nuclear_norm3,
    "eigen-simple": nuclear_norm3_simple,
}


def _tile_msd(A, Bt, Asq, Bsq, perms, norm, proper):
    """MSD between every row of A (R, N, 3) and every row of Bt (C, N, 3).

    perms: (n_chunks, PC, N); A is permuted, Bt is not. Returns (R, C).
    """
    R, N, _ = A.shape
    C = Bt.shape[0]
    PC = perms.shape[1]
    Bm = Bt.transpose(1, 0, 2).reshape(N, C * 3)  # [i, (c, k)] = Bt[c, i, k]

    def body(best, pidx):  # pidx: (PC, N)
        Ap = jnp.take(A, pidx, axis=1)  # (R, PC, N, 3)
        Am = Ap.transpose(0, 1, 3, 2).reshape(R * PC * 3, N)  # [(r, p, j), i]
        H = jnp.dot(Am, Bm, precision=lax.Precision.HIGHEST)  # [(r, p, j), (c, k)]
        H = H.reshape(R, PC, 3, C, 3).transpose(0, 3, 1, 2, 4)  # (R, C, PC, 3, 3) = ApᵀB
        return jnp.maximum(best, norm(H, proper).max(axis=2)), None

    best, _ = lax.scan(body, jnp.full((R, C), -jnp.inf, A.dtype), perms)
    return Asq[:, None] + Bsq[None, :] - (2.0 / N) * best


def _merge(sd, si, cd, ci, off, b, kp):
    """Merge candidates (cd, ci) of shape (b, c) into state rows off..off+b."""
    od = lax.dynamic_slice_in_dim(sd, off, b)
    oi = lax.dynamic_slice_in_dim(si, off, b)
    alld = jnp.concatenate([od, cd], axis=1)
    alli = jnp.concatenate([oi, ci], axis=1)
    neg, pos = lax.top_k(-alld, kp)
    sd = lax.dynamic_update_slice_in_dim(sd, -neg, off, 0)
    si = lax.dynamic_update_slice_in_dim(si, jnp.take_along_axis(alli, pos, axis=1), off, 0)
    return sd, si


@functools.partial(jax.jit, donate_argnums=(0, 1),
                   static_argnames=("b", "kernel", "proper"))
def _tri_step(sd, si, X, Xsq, valid, perms, I, J, *, b, kernel, proper):
    """Compute tile (I, J) and merge it into the state (sd, si)."""
    kp = sd.shape[1]
    r0, c0 = I * b, J * b
    sl = lambda a, o: lax.dynamic_slice_in_dim(a, o, b)
    msd = _tile_msd(sl(X, r0), sl(X, c0), sl(Xsq, r0), sl(Xsq, c0), perms,
                    NORMS[kernel], proper)
    d = jnp.sqrt(jnp.maximum(msd, 0.0))
    rows = r0 + jnp.arange(b, dtype=jnp.int32)
    cols = c0 + jnp.arange(b, dtype=jnp.int32)
    d = jnp.where(sl(valid, r0)[:, None] & sl(valid, c0)[None, :], d, jnp.inf)
    # Self sorts first, ahead of real duplicates; rewritten to 0 on the host.
    d = jnp.where(rows[:, None] == cols[None, :], -1.0, d)
    sd, si = _merge(sd, si, d, jnp.broadcast_to(cols, (b, b)), r0, b, kp)
    return lax.cond(I == J,
                    lambda s: s,
                    lambda s: _merge(*s, d.T, jnp.broadcast_to(rows, (b, b)), c0, b, kp),
                    (sd, si))


@functools.partial(jax.jit, static_argnames=("b",))
def _block(sd, si, I, *, b):
    """Rows I*b..(I+1)*b of the state, as a fresh copy."""
    return (lax.dynamic_slice_in_dim(sd, I * b, b),
            lax.dynamic_slice_in_dim(si, I * b, b))


def tile_size(M, tile=DEFAULT_TILE):
    """Tile edge for M fragments: `tile`, or less when M is smaller (a multiple of 8)."""
    return max(1, min(tile, -(-M // 8) * 8))


def tile_memory(b, pc, k, n_atoms, itemsize):
    """Estimated bytes of temporaries for one tile step (state not included).

    * The (b, b, pc, 3, 3) covariance block and the norm kernel's
      temporaries: 3.1-3.6x the block in XLA's CPU memory analysis for the
      three kernels; 3.7x here.
    * Atom-sized buffers: the permuted rows (b, pc, n_atoms, 3), their
      transposed copy, and the column block (n_atoms, 3b); 1.5x here.
    * The merge buffers (b, k + b) of distances and indices.
    Measured on CPU (see tests/test_knn.py); GPU kernels may need more.
    """
    covariance = 3.7 * 9 * itemsize * b * b * pc
    atoms = 1.5 * 3 * itemsize * n_atoms * (b * pc + 2 * b)
    merge = 4 * b * (k + b) * (itemsize + 4)
    return int(covariance + atoms + merge) + 4096


def plan_tiles(M, P, k, n_atoms, itemsize, tile=DEFAULT_TILE,
               perm_chunk=DEFAULT_PERM_CHUNK, memory=DEFAULT_TILE_MEMORY):
    """Effective (tile edge b, permutation chunk pc) for a run; see plan_knn.

    b is at most `tile` (and no larger than M needs), pc at most
    `perm_chunk` and P. b is halved until a chunk of one permutation fits
    in `memory` bytes by tile_memory, then pc is the largest that fits.
    Raises ValueError if not even b = pc = 1 fits.
    """
    if tile < 1 or perm_chunk < 1:
        raise ValueError("tile and perm_chunk must be positive")
    if memory <= 0:
        raise ValueError("memory must be positive")
    need = tile_memory(1, 1, k, n_atoms, itemsize)
    if need > memory:
        raise ValueError(f"a tile needs at least {need} bytes of temporaries "
                         f"({k} columns, {n_atoms} atoms); the budget is {memory}")
    b = tile_size(M, tile)
    while b > 1 and tile_memory(b, 1, k, n_atoms, itemsize) > memory:
        b = max(1, b // 2)
    pc = max(1, min(perm_chunk, P, max_perm_chunk(b)))
    while pc > 1 and tile_memory(b, pc, k, n_atoms, itemsize) > memory:
        pc -= 1
    return b, pc


@dataclasses.dataclass(frozen=True)
class KnnPlan:
    """Everything a kNN run's shape and memory depend on, computed once.

    knn_stream executes exactly this plan; callers print it and record it.
    """
    n_fragments: int
    n_atoms: int
    n_perms: int
    columns: int  # k, self included
    dtype: str
    tile: int  # effective tile edge b
    perm_chunk: int  # effective permutations per matrix product
    n_blocks: int  # nb = ceil(M / b)
    padded_fragments: int  # Mp = nb * b, rows of the device state
    padded_perms: int  # P rounded up to a multiple of perm_chunk
    tile_bytes: int  # estimated temporaries of one tile step
    state_bytes: int  # (Mp, k) distances + indices on the device
    tile_requested: int
    perm_chunk_requested: int
    tile_memory_budget: int

    @property
    def n_tiles(self):
        return self.n_blocks * (self.n_blocks + 1) // 2

    @property
    def n_pairs(self):
        return self.n_fragments * (self.n_fragments - 1) // 2

    def as_dict(self):
        return {**dataclasses.asdict(self), "n_tiles": self.n_tiles, "n_pairs": self.n_pairs}

    def describe(self):
        GiB = 2**30
        return (f"{self.n_blocks} block(s) of {self.tile} fragments ({self.n_tiles} tiles), "
                f"{self.perm_chunk} of {self.n_perms} permutation(s) per product; "
                f"~{self.tile_bytes / GiB:.2f} GiB temporaries per tile "
                f"(budget {self.tile_memory_budget / GiB:.2f}) "
                f"+ {self.state_bytes / GiB:.2f} GiB neighbour state")


def plan_knn(n_fragments, n_atoms, n_perms, k, dtype=np.float32, *, tile=DEFAULT_TILE,
             perm_chunk=DEFAULT_PERM_CHUNK, tile_memory_budget=DEFAULT_TILE_MEMORY):
    """The KnnPlan for a run; see plan_tiles for how tile and chunk are chosen.

    tile, perm_chunk: upper bounds for the tile edge and the permutations
    per matrix product. tile_memory_budget: bytes of temporaries one tile
    step may use (tile_memory estimates them); the state comes on top.
    dtype float64 needs JAX x64 enabled.
    """
    dtype = _check_dtype(dtype)
    if n_fragments < 1:
        raise ValueError("need at least one fragment")
    if k < 1:
        raise ValueError("k must be positive")
    b, pc = plan_tiles(n_fragments, n_perms, k, n_atoms, dtype.itemsize,
                       tile, perm_chunk, tile_memory_budget)
    nb = -(-n_fragments // b)
    return KnnPlan(
        n_fragments=n_fragments, n_atoms=n_atoms, n_perms=n_perms, columns=k,
        dtype=dtype.name, tile=b, perm_chunk=pc, n_blocks=nb, padded_fragments=nb * b,
        padded_perms=-(-n_perms // pc) * pc,
        tile_bytes=tile_memory(b, pc, k, n_atoms, dtype.itemsize),
        state_bytes=nb * b * k * (dtype.itemsize + 4),
        tile_requested=tile, perm_chunk_requested=perm_chunk,
        tile_memory_budget=int(tile_memory_budget))


def knn_stream(coords, perms, plan, *,
               allow_improper=True,
               kernel="eigen",
               device=None):
    """Yield (row_start, dist, idx) for each finished block of rows.

    coords: (M, N, 3). perms: (P, N) atom permutations applied to the first
    fragment of each pair; should form a group. plan: plan_knn(M, N, P, k,
    dtype, ...); the run uses exactly its tile, chunk, padding and dtype.

    dist (rows, k) float and idx (rows, k) int32 are ascending NumPy arrays
    for rows row_start..row_start+rows-1, in order, self in column 0 at
    distance 0. If M < k, the tail of each row is (inf, -1). device: the
    device to run on (default: the first of jax.devices()). Raises
    ValueError if any coordinate is not finite.

    To report progress, wrap the stream with rmsd_map.rmsd.progress.track
    and count each block with block_pairs.
    """
    if kernel not in NORMS:
        raise ValueError(f"kernel must be one of {list(NORMS)}, not {kernel!r}")
    dtype = _check_dtype(plan.dtype)
    with np.errstate(over="ignore"):  # overflow to inf is reported just below
        coords = np.asarray(coords, dtype=dtype)
    bad = np.flatnonzero(~np.isfinite(coords).all(axis=(1, 2)))
    if bad.size:
        # NaN distances would sort unpredictably in top_k and silently
        # corrupt neighbour lists (also catches f64 overflowing f32).
        raise ValueError(f"{bad.size} fragment(s) have non-finite coordinates in {dtype.name}, "
                         f"e.g. rows {bad[:5].tolist()}")
    perms = np.asarray(perms, dtype=np.int32)
    M, N, _ = coords.shape
    P = perms.shape[0]
    if (M, N, P) != (plan.n_fragments, plan.n_atoms, plan.n_perms):
        raise ValueError(f"plan is for {plan.n_fragments} fragments, {plan.n_atoms} atoms, "
                         f"{plan.n_perms} permutations; got {M}, {N}, {P}")
    k, b, PC = plan.columns, plan.tile, plan.perm_chunk
    nb, Mp, Pp = plan.n_blocks, plan.padded_fragments, plan.padded_perms
    # Pad P to a multiple of PC by repeating permutation 0 (max is idempotent).
    perms = np.concatenate([perms, np.repeat(perms[:1], Pp - P, axis=0)])
    perms = perms.reshape(Pp // PC, PC, N)

    device = device if device is not None else jax.devices()[0]
    put = lambda a: jax.device_put(a, device)
    X = coords - coords.mean(axis=1, keepdims=True)
    X = np.concatenate([X, np.zeros((Mp - M, N, 3), dtype)])
    X = put(X)
    Xsq = jnp.sum(X ** 2, axis=(1, 2)) / N
    valid = put(np.arange(Mp) < M)
    perms = put(perms)
    sd = put(np.full((Mp, k), np.inf, dtype))
    si = put(np.full((Mp, k), -1, np.int32))
    step = functools.partial(_tri_step, b=b, kernel=kernel, proper=not allow_improper)

    def finish(pending):
        I, fd, fi = pending
        start = I * b
        n = min(b, M - start)
        fd = np.array(fd[:n])  # writable copies
        fi = np.array(fi[:n])
        fd[:, 0] = 0  # self sentinel (-1) -> 0
        return start, fd, fi

    pending = None
    for I in range(nb):
        for J in range(I, nb):
            sd, si = step(sd, si, X, Xsq, valid, perms, np.int32(I), np.int32(J))
        if pending is not None:
            yield finish(pending)  # previous block row, while this one computes
        fd, fi = _block(sd, si, np.int32(I), b=b)
        fd.copy_to_host_async()
        fi.copy_to_host_async()
        pending = (I, fd, fi)
    if pending is not None:
        yield finish(pending)


def block_pairs(M, start, n):
    """Pairs (i, j), i < j, of M fragments whose i is in rows start..start+n-1.

    The work a block of knn_stream stands for: sum of M - 1 - i over its rows.
    """
    return n * (M - 1 - start) - n * (n - 1) // 2


def knn_arrays(coords, perms, k, *, dtype=np.float32, tile=DEFAULT_TILE,
               perm_chunk=DEFAULT_PERM_CHUNK, tile_memory_budget=DEFAULT_TILE_MEMORY,
               **kwargs):
    """The whole kNN lists as NumPy arrays (dist (M, k), idx (M, k)).

    Plans the run with plan_knn and runs knn_stream (kwargs: allow_improper,
    kernel, device).
    """
    M, N, _ = np.shape(coords)
    plan = plan_knn(M, N, len(perms), k, dtype, tile=tile, perm_chunk=perm_chunk,
                    tile_memory_budget=tile_memory_budget)
    dist = np.empty((M, k), plan.dtype)
    idx = np.empty((M, k), np.int32)
    for start, d, i in knn_stream(coords, perms, plan, **kwargs):
        dist[start:start + len(d)] = d
        idx[start:start + len(i)] = i
    return dist, idx


def max_perm_chunk(b, budget=2**31 - 1):
    """Largest permutation chunk keeping b*b*PC*9 elements below `budget`."""
    return max(1, budget // (9 * b * b))
