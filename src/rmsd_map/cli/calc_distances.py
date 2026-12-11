#!/usr/bin/env python3

from datetime import datetime
import numpy as np
import argparse
import hashlib
import os
import jax
from pathlib import Path

from rmsd_map.mol_io.cor_reader import read_cor_file
from rmsd_map.rmsd import pipelines as ppl
from rmsd_map.rmsd import knn, knn_io
from rmsd_map.rmsd.progress import progress_bar, track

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


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, not {text}")
    return value


def positive_float(text):
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be positive, not {text}")
    return value


def write_knn(args, fragments, perms, device, dtype):
    """Run the kNN calculation and write it with knn_io.write_knn_run.

    Rows are ascending, self in column 0 at distance 0. The run goes to a
    fresh folder under OUTPUT.knn.d/; OUTPUT.knn.json names it and is
    replaced only when it is complete. The plan printed here and recorded
    in the manifest is the one knn_stream executes.
    """
    M = len(fragments)
    try:
        plan = knn.plan_knn(M, int(perms.shape[1]), int(perms.shape[0]), args.knn + 1, dtype,
                            tile=args.tile_size, perm_chunk=args.perm_chunk,
                            tile_memory_budget=int(args.tile_memory * 2**30))
    except ValueError as e:
        raise SystemExit(f"--tile-memory {args.tile_memory}: {e}") from None
    print(f"Plan: {plan.describe()}")
    coords = np.stack([f.coords for f in fragments], axis=0)
    stream = knn.knn_stream(coords, perms, plan, allow_improper=not args.proper_only,
                            kernel=args.kernel, device=device)
    meta = {
        "rmsd_map_version": package_version(),
        "perms_sha256": hashlib.sha256(np.ascontiguousarray(perms, dtype=np.int32).tobytes()).hexdigest(),
        "allow_improper": not args.proper_only,
        "kernel": args.kernel,
        "precision": args.precision,
        "self_in_column_0": True,
        "plan": plan.as_dict(),
        "matmul_precision": "highest",
        "jax_version": jax.__version__,
        "platform": device.platform,
        "device": str(device),
    }
    names = np.array([f.id for f in fragments])
    with progress_bar(plan.n_pairs, args.report_interval) as bar:
        blocks = track(stream, bar, lambda c: knn.block_pairs(M, c[0], len(c[1])))
        manifest = knn_io.write_knn_run(args.output, names, blocks, plan.columns, dtype, meta)
    print(f"{now()}: Wrote {manifest}")


def main():
    parser = argparse.ArgumentParser(description='Calculate RMSD distance matrix')
    parser.add_argument('input_file', type=Path, help='Input COR file')
    parser.add_argument('-o', '--output', type=str, default='distance_matrix',
                        help='Output file prefix (default: distance_matrix)')
    parser.add_argument('-p', '--proper_only', action='store_true',
                        help='Don\'t allow improper rotations in overlap'),
    parser.add_argument('-b', '--batch-size', type=int, default=200000,
                        help='Batch size for calculations (default: 200000)')
    parser.add_argument('-r', '--report-interval', type=float, default=5,
                        help='Redraw the progress bar at most every this many seconds (default: 5)')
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
    parser.add_argument('--knn', type=positive_int, default=None, metavar='K',
                        help='Keep only the K nearest neighbours of each fragment instead of the '
                             'dense matrix. Writes the distance, index (K+1 columns, self first) and '
                             'name arrays to a new folder under OUTPUT.knn.d/ and points '
                             'OUTPUT.knn.json (plan, timing) at it; read with '
                             'rmsd_map.rmsd.knn_io.load_knn. A failed run leaves the previous one in '
                             'place; old runs are kept until you delete them. Do not run two '
                             'calculations with the same OUTPUT at once. Runs on one device. rmsd-map-umaps still needs the '
                             'dense output.')
    parser.add_argument('--tile-size', type=positive_int, default=knn.DEFAULT_TILE,
                        help=f'With --knn: largest tile edge in fragments (default: {knn.DEFAULT_TILE}); '
                             'reduced to fit --tile-memory')
    parser.add_argument('--perm-chunk', type=positive_int, default=knn.DEFAULT_PERM_CHUNK,
                        help=f'With --knn: most permutations per matrix product '
                             f'(default: {knn.DEFAULT_PERM_CHUNK}); reduced to fit --tile-memory')
    parser.add_argument('--tile-memory', type=positive_float, default=knn.DEFAULT_TILE_MEMORY / 2**30,
                        metavar='GIB',
                        help=f'With --knn: GiB of temporaries one tile may use '
                             f'(default: {knn.DEFAULT_TILE_MEMORY / 2**30:g}). About '
                             '130 x tile² x perm-chunk + 18 x atoms x tile x (perm-chunk + 2) bytes '
                             'in f32, twice that in f64. The neighbour state of fragments x (K+1) x '
                             '8 (f32) or 12 (f64) bytes comes on top. Raise it on large GPUs for '
                             'bigger tiles; a budget too small for a 1-fragment tile is an error.')
    args = parser.parse_args()
    if args.knn is not None and args.devices not in (None, 1):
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
