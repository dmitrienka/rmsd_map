#!/usr/bin/env python3
import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
from rmsd_map.mol_io.fragment import Fragment
from rmsd_map.rmsd.kabsch_jax import calculate_pairs, kabsch_full_proper, kabsch_full_improp, kabsch_rmsd_improp, kabsch_rmsd_proper
from rmsd_map.rmsd.progress import progress_bar, track
from rmsd_map.rmsd.eigen_jax import eigen_rmsd_improp, eigen_rmsd_proper, eigen_rmsd_improp_simple, eigen_rmsd_proper_simple

# RMSD-only kernels for distance matrices: name -> {allow_improper: kernel}.
# See benchmarks/kernels.py for their accuracy and speed.
RMSD_KERNELS = {
    "svd": {True: kabsch_rmsd_improp, False: kabsch_rmsd_proper},
    "eigen": {True: eigen_rmsd_improp, False: eigen_rmsd_proper},
    "eigen-simple": {True: eigen_rmsd_improp_simple, False: eigen_rmsd_proper_simple},
}


def _check_dtype(dtype):
    """Return dtype as np.dtype; refuse float64 when JAX would silently use float32."""
    dtype = np.dtype(dtype)
    if dtype not in (np.float32, np.float64):
        raise ValueError(f"dtype must be float32 or float64, not {dtype}")
    if jax.dtypes.canonicalize_dtype(dtype) != dtype:
        raise ValueError("float64 requested but JAX x64 is disabled: "
                         "wrap the call in `with jax.enable_x64(True):`")
    return dtype

def distance_matrix_stream(coords,
                           perm,
                           batch_size,
                           *,
                           allow_improper = True,
                           kernel = "svd",
                           dtype = np.float32,
                           devices = None):
    """Yield {"i", "j", "RMSD"} batches over all pairs i < j.

    Each batch is yielded once its results are on the host; wrap the stream
    with rmsd_map.rmsd.progress.track to report progress.

    kernel: a key of RMSD_KERNELS. dtype: float32 or float64; float64 needs
    JAX x64 enabled, e.g. `with jax.enable_x64(True):` around the iteration.
    devices: devices to split each batch over (default: all jax.devices()).
    """
    core = RMSD_KERNELS[kernel][allow_improper]
    dtype = _check_dtype(dtype)
    AB = jax.device_put(np.asarray(coords, dtype=dtype)) # AB: (M, N, 3)
    perm_d  = jax.device_put(perm)
    AB = AB - AB.mean(axis=1, keepdims=True)
    M = AB.shape[0]
    pairs = triu_gen_batched_fast(M, 1, batch_size)
    for jax_dict in calculate_pairs(AB, perm_d, pairs, core, devices=devices):
        np_dict = {k:np.asarray(v) for k,v in jax_dict.items()}
        yield np_dict

def distance_matrix_fragments(fragments, batch_size, report_interval = None, allow_improper = True,
                              kernel = "svd", dtype = np.float32, devices = None):
    """Dense M x M RMSD matrix and a DataFrame of all pairs.

    report_interval: show progress (tqdm, on stderr) redrawn at most every
    this many seconds (None: no progress output).
    """
    NFrags = len(fragments)
    names = np.array([a.id for a in fragments])
    coords_np = np.stack([f.coords for f in fragments], axis=0)
    perms = fragments[0].perms()
    dfs = []
    mat = np.zeros((NFrags, NFrags), dtype=float)
    stream = distance_matrix_stream(coords_np, perms, batch_size,
                                    allow_improper=allow_improper, kernel=kernel,
                                    dtype=dtype, devices=devices)
    bar = (None if report_interval is None
           else progress_bar(NFrags * (NFrags - 1) // 2, report_interval))
    try:
        for batch in track(stream, bar, lambda b: len(b["i"])):
            i = batch["i"]
            j = batch["j"]
            rmsd = batch["RMSD"]
            mat[i, j] = rmsd
            mat[j, i] = rmsd
            dfs.append(pl.DataFrame({'ID_A': names[i], 'ID_B': names[j], 'Dist': rmsd}))
    finally:
        if bar is not None:
            bar.close()
    df = pl.concat(dfs, how="vertical")
    return (mat, df)

def align_stream(coords,
                 perm,
                 center = 0,
                 batch_size = 4096,
                 rmsd_kernel = kabsch_full_improp,
                 devices = None):
    AB = jax.device_put(coords) # AB: (M, N, 3)
    perm_d  = jax.device_put(perm)
    AB = AB - AB.mean(axis=1, keepdims=True)
    M , _, _ = AB.shape
    pairs = align_gen_batched(M, center, batch_size)
    for jax_dict in calculate_pairs(AB, perm_d, pairs, rmsd_kernel, devices = devices):
        np_dict = {k:np.asarray(v) for k,v in jax_dict.items()}
        yield np_dict

def align_fragments(fragments, n_center=0, batch_size=4096):
    perms = fragments[n_center].perms()
    coords_np = np.stack([f.coords for f in fragments], axis=0)
    fragments_aligned = []
    for batch in align_stream(coords_np, perms, center=n_center, batch_size=batch_size):
        for i in batch["i"]:
            fragment = fragments[i].replace(coords = batch["Transformed"][i])
            fragments_aligned.append(fragment)
    return np.asarray(fragments_aligned, dtype=object)


def partial_align_fragments(fragments, subset_idx, n_center=0, batch_size=4096):
    perms = np.expand_dims(np.arange(len(subset_idx)), axis=0)
    coords_np = np.stack([f.coords[subset_idx] for f in fragments], axis=0)
    mean_reduced = coords_np.mean(axis = 1)
    fragments_aligned = np.zeros_like(fragments)
    for batch in align_stream(coords_np, perms, center=n_center,
                              batch_size=batch_size, rmsd_kernel=kabsch_full_proper):
        for i in batch["i"]:
            rot = np.asarray(batch['Rotation'][i])
            coords_new = fragments[i].coords - mean_reduced[i]
            coords_new =  np.einsum("ji,nj->ni", rot, coords_new)
            fragment = fragments[i].replace(coords = coords_new)
            fragments_aligned[i] = fragment
    return fragments_aligned

def triu_gen_batched_fast(M, k, batch_size):
    """Index pairs (i, j) of the upper triangle j >= i + k of an M x M matrix,
    row-major, in batches of `batch_size` (the last one may be shorter).

    Same output as `triu_gen_batched`, but each batch is built with vectorized
    NumPy: a batch is a contiguous range of flat triangle indices, mapped back
    to (i, j) through the row start offsets. Memory is O(M + batch_size); the
    full triangle is never materialized. Arithmetic is int64, so it is exact
    for any M whose triangle fits in int64.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if k < 0:
        raise ValueError("k must be non-negative")
    n_rows = max(M - k, 0)  # rows that have at least one element
    row_len = np.arange(M - k, M - k - n_rows, -1, dtype=np.int64)
    row_start = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(row_len, out=row_start[1:])
    T = int(row_start[-1])
    for start in range(0, T, batch_size):
        t = np.arange(start, min(start + batch_size, T), dtype=np.int64)
        i = np.searchsorted(row_start, t, side="right") - 1
        j = t - row_start[i] + i + k
        yield (jnp.asarray(i, dtype=jnp.int32), jnp.asarray(j, dtype=jnp.int32))

def triu_gen_batched(M, k, batch_size):
    rows = []
    cols = []
    for i in range(M):
        for j in range(i + k, M):
            rows.append(i)
            cols.append(j)

            if len(rows) == batch_size:
                yield (jnp.array(rows, dtype=jnp.int32), jnp.array(cols, dtype = jnp.int32))
                rows.clear()
                cols.clear()
    if rows:
        yield (jnp.array(rows, dtype=jnp.int32), jnp.array(cols, dtype=jnp.int32))

def align_gen_batched(M, center, batch_size):
    split_by = jnp.maximum(1, M // batch_size)
    ii = jnp.array_split(
        jnp.arange(M, dtype=jnp.int32),
        split_by)
    for i in ii:
        j = jnp.repeat(center, i.shape[0]).astype(jnp.int32)
        yield (i, j)


def chain_fragments_naive(fragments):
    M = len(fragments)
    coords_np = np.stack([f.coords for f in fragments], axis=0)
    AB_old = jax.device_put(coords_np)
    AB_new = jnp.zeros(AB_old.shape, dtype = AB_old.dtype)
    AB_new = AB_new.at[0].set(AB_old[0])
    perms = jax.device_put(fragments[0].perms())
    new_fragments = np.empty(len(fragments), dtype = "object")
    new_fragments[0] = fragments[0]
    for i in jnp.arange(1, M):
        A = AB_new[i - 1:i]  # Add batch dimension: (1, N, 3)
        B = AB_old[i:i+1]    # Add batch dimension: (1, N, 3)
        r = kabsch_full_improp(A, B, perms)['Transformed']
        AB_new = AB_new.at[i].set(r[0])     # Remove batch dimension: (N, 3)
        new_fragments[i] = fragments[i].replace(coords = np.asarray(r[0]))
    return new_fragments


def chain_fragments(fragments):
    M = len(fragments)
    coords_np = np.stack([f.coords for f in fragments], axis=0)
    AB_old = jax.device_put(coords_np)
    perms = jax.device_put(fragments[0].perms())
    def next(carry, x):
        A = jnp.expand_dims(x, 0)
        B = jnp.expand_dims(carry, 0)
        r = kabsch_full_improp(A, B, perms)['Transformed'][0]
        return (r, r)
    _, AB_new = jax.lax.scan(next, AB_old[0], AB_old)
    new_fragments = np.empty(len(fragments), dtype = "object")
    for i in jnp.arange(M):
        new_fragments[i] = fragments[i].replace(coords = np.asarray(AB_new[i]))
    return new_fragments
