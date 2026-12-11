#!/usr/bin/env python3

from datetime import datetime
import numpy as np
import argparse
import hashlib
import json
import os
import jax
from pathlib import Path

from rmsd_map.mol_io.cor_reader import read_cor_file
from rmsd_map.rmsd import pipelines as ppl
from rmsd_map.rmsd import knn
from rmsd_map.rmsd.kabsch_jax import Reporter

def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def select_devices(n):
    """The first n JAX devices (all if n is None).

    On CPU, JAX exposes one device unless told otherwise, so this first asks
    for one CPU device per available core (or n, if larger). That only works
    before JAX's first computation; afterwards the existing devices are used.
    GPUs are used as they are.
    """
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    try:
        jax.config.update("jax_num_cpu_devices", max(n or 0, cores or 1))
    except RuntimeError:
        pass  # backends already initialized (main() called from Python)
    devices = jax.devices()
    if n is None:
        return devices
    if not 1 <= n <= len(devices):
        raise SystemExit(f"--devices {n}: only {len(devices)} {devices[0].platform} device(s) available")
    return devices[:n]


def package_version():
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("rmsd_map")
    except PackageNotFoundError:
        return None


def write_knn(args, fragments, perms, device, dtype):
    """Stream the kNN lists into {output}.knn_dist.npy / .knn_idx.npy.

    Rows are ascending, self in column 0 at distance 0; names go to
    {output}.names.npy and the run parameters to {output}.knn.json.
    """
    M = len(fragments)
    k = args.knn + 1  # self included
    coords = np.stack([f.coords for f in fragments], axis=0)
    out = args.output
    dist = np.lib.format.open_memmap(f"{out}.knn_dist.npy", mode="w+", dtype=dtype, shape=(M, k))
    idx = np.lib.format.open_memmap(f"{out}.knn_idx.npy", mode="w+", dtype=np.int32, shape=(M, k))
    np.save(f"{out}.names.npy", np.array([f.id for f in fragments]))
    b = knn.tile_size(M, args.tile_size)
    # One report per finished block row: there are only ceil(M / tile) of them.
    logger = Reporter(M * (M - 1) // 2, 1)
    for start, d, i in knn.knn_stream(coords, perms, k,
                                      allow_improper=not args.proper_only,
                                      kernel=args.kernel, dtype=dtype, tile=args.tile_size,
                                      perm_chunk=args.perm_chunk, device=device,
                                      logger=logger):
        dist[start:start + len(d)] = d
        idx[start:start + len(i)] = i
    dist.flush()
    idx.flush()
    meta = {
        "rmsd_map_version": package_version(),
        "n_fragments": M,
        "n_atoms": int(perms.shape[1]),
        "n_perms": int(perms.shape[0]),
        "perms_sha256": hashlib.sha256(np.ascontiguousarray(perms, dtype=np.int32).tobytes()).hexdigest(),
        "allow_improper": not args.proper_only,
        "kernel": args.kernel,
        "precision": args.precision,
        "columns": k,
        "self_in_column_0": True,
        "tile_size": b,
        "perm_chunk": args.perm_chunk,
        "matmul_precision": "highest",
        "jax_version": jax.__version__,
        "platform": device.platform,
        "device": str(device),
        "files": {"dist": f"{Path(out).name}.knn_dist.npy",
                  "idx": f"{Path(out).name}.knn_idx.npy",
                  "names": f"{Path(out).name}.names.npy"},
    }
    Path(f"{out}.knn.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description='Calculate RMSD distance matrix')
    parser.add_argument('input_file', type=Path, help='Input COR file')
    parser.add_argument('-o', '--output', type=str, default='distance_matrix',
                        help='Output file prefix (default: distance_matrix)')
    parser.add_argument('-p', '--proper_only', action='store_true',
                        help='Don\'t allow improper rotations in overlap'),
    parser.add_argument('-b', '--batch-size', type=int, default=200000,
                        help='Batch size for calculations (default: 200000)')
    parser.add_argument('-r', '--report-interval', type=int, default=5,
                        help='Progress reporting interval in batches (default: 5); '
                             'with --knn, every block row is reported')
    parser.add_argument('-k', '--kernel', choices=list(ppl.RMSD_KERNELS), default='svd',
                        help='RMSD kernel: svd (Kabsch), eigen (closed-form eigenvalues, '
                             'as accurate as svd and faster) or eigen-simple (sum of sqrt eigenvalues; '
                             'no faster than eigen and inaccurate for planar, symmetric '
                             'and linear fragments) '
                             '(default: svd)')
    parser.add_argument('--precision', choices=['f32', 'f64'], default='f32',
                        help='Floating-point precision of the calculation (default: f32)')
    parser.add_argument('-d', '--devices', type=int, default=None,
                        help='Number of devices to split each batch over: CPU cores, or GPUs '
                             'when JAX runs on GPU (default: all)')
    parser.add_argument('--knn', type=int, default=None, metavar='K',
                        help='Keep only the K nearest neighbours of each fragment instead of the '
                             'dense matrix; writes OUTPUT.knn_dist.npy and OUTPUT.knn_idx.npy '
                             '(K+1 columns, self first), OUTPUT.names.npy and OUTPUT.knn.json. '
                             'Ask for a margin above the largest UMAP n_neighbors you will use. '
                             'Runs on one device.')
    parser.add_argument('--tile-size', type=int, default=knn.DEFAULT_TILE,
                        help=f'With --knn: fragments per tile edge (default: {knn.DEFAULT_TILE})')
    parser.add_argument('--perm-chunk', type=int, default=knn.DEFAULT_PERM_CHUNK,
                        help=f'With --knn: permutations per matrix product '
                             f'(default: {knn.DEFAULT_PERM_CHUNK})')
    args = parser.parse_args()
    if args.knn is not None:
        if args.knn < 1:
            parser.error("--knn must be positive")
        if args.devices not in (None, 1):
            parser.error("--knn runs on one device; drop --devices or use --devices 1")
    devices = select_devices(args.devices)

    print(f"{now()}: Reading and preparing data")
    fragments = read_cor_file(str(args.input_file))
    NFrags = len(fragments)

    names = np.array([a.id for a in fragments])
    perms = fragments[0].perms()

    print(f"Set up a calculation with {NFrags} fragments, {perms.shape[1]} atoms and {perms.shape[0]} symmetries")
    rotations = "proper rotations only" if args.proper_only else "proper and improper rotations"
    print(f"Kernel: {args.kernel}, precision: {args.precision}, {rotations}, "
          f"{1 if args.knn is not None else len(devices)} {devices[0].platform} device(s)")
    print(f"{now()}: Starting distance calculations")

    f64 = args.precision == 'f64'
    if args.knn is not None:
        with jax.enable_x64(f64):
            write_knn(args, fragments, perms, devices[0], np.float64 if f64 else np.float32)
        print(f"{now()}: Finished!")
        return

    with jax.enable_x64(f64):
        mat, df = ppl.distance_matrix_fragments(fragments, args.batch_size, args.report_interval,
                                                allow_improper = not(args.proper_only),
                                                kernel = args.kernel,
                                                dtype = np.float64 if f64 else np.float32,
                                                devices = devices)

    print(f"Saving data")
    print(f"{now()}: Saving DataFrame")

    df.write_csv(f"{args.output}.csv")

    print(f"{now()}: Saving matrix")

    np.savez(f"{args.output}.npz", names = names, distances = mat)

    print(f"{now()}: Finished!")

if __name__ == '__main__':
    main()
