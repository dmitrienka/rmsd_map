#!/usr/bin/env python3

from datetime import datetime
import numpy as np
import argparse
import os
import jax
from pathlib import Path

from rmsd_map.mol_io.cor_reader import read_cor_file
from rmsd_map.rmsd import pipelines as ppl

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
                        help='Progress reporting interval (default: 5)')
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
    args = parser.parse_args()
    devices = select_devices(args.devices)

    print(f"{now()}: Reading and preparing data")
    fragments = read_cor_file(str(args.input_file))
    NFrags = len(fragments)

    names = np.array([a.id for a in fragments])
    perms = fragments[0].perms()

    print(f"Set up a calculation with {NFrags} fragments, {perms.shape[1]} atoms and {perms.shape[0]} symmetries")
    rotations = "proper rotations only" if args.proper_only else "proper and improper rotations"
    print(f"Kernel: {args.kernel}, precision: {args.precision}, {rotations}, "
          f"{len(devices)} {devices[0].platform} device(s)")
    print(f"{now()}: Starting distance calculations")

    f64 = args.precision == 'f64'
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
