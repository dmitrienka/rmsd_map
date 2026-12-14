#!/usr/bin/env python3
"""Throughput and bottlenecks of the dense RMSD matrix path, on any device.

Runs the same workload through a ladder of stages, each adding one cost to the
one before, so the gap between two stages is the cost of that step:

  kernel      index batches already on the device, jitted calls back to back,
              nothing copied to the host: what the device alone can do.
  indices     + index batches built on the host as distance_matrix_stream does
              (triu_gen_batched_fast, which returns jnp arrays, so every batch
              makes a host -> device -> host round trip) and sent to the device.
  indices-np  variant of `indices`: the same indices built with NumPy only.
  fetch       + results copied to the host, overlapping one batch, as
              calculate_pairs does.
  fill        + results written into an M x M float32 matrix at [i, j] and
              [j, i], as distance_matrix_fragments does (without the DataFrame).
  fill-upper  variant of `fill`: NumPy indices, only [i, j] written in the loop
              (row-contiguous), the lower triangle mirrored once at the end
              (reported separately as finalize, a one-off for the whole run).
  stream      the shipped generator, pipelines.distance_matrix_stream, consumed
              like `fill`: checks that the ladder adds up.
  knn         the tiled kNN path (knn.knn_stream, one device) on all pairs of
              --knn-fragments fragments, for comparison.

Per stage it reports pairs/s, pair-permutations/s, host milliseconds per batch
split into steps (indices, h2d, dispatch, wait_d2h, consume), and, on NVIDIA
GPUs, the utilization nvidia-smi sees while the stage runs (sampled every
100 ms; the same number `nvidia-smi` shows interactively). Per configuration
it reports the first-call time (compile + one batch) and the latency of one
batch on its own.

Each stage processes the first --max-pairs pairs of the upper triangle, so a
sweep finishes in minutes whatever the number of fragments; the matrix is
still M x M, so the fill stages pay the real cache and page-fault costs.

Run:
    python benchmarks/dense.py --preset quick                # CPU smoke test
    python benchmarks/dense.py --preset laptop --out results # e.g. RTX 5060
    python benchmarks/dense.py --preset l40s --out results   # cluster node
    python benchmarks/dense.py --cor data.cor --fragments 30000 --kernel eigen \\
        --batch-size 200000,1000000 --devices 1 --stages kernel,fill
Options given on the command line override the preset.

Output: Markdown on stdout (paste it back), and with --out DIR one JSON line
per stage in DIR/dense-<host>-<time>.jsonl, with the environment (GPU, driver,
JAX, CPU) in every line, so runs on different machines can be compared.

Profiling:
    --trace DIR   runs --trace-stage (default fill) once more for the first
                  configuration under jax.profiler.trace; open DIR in
                  Perfetto (ui.perfetto.dev) or TensorBoard. Host steps are
                  named (indices, h2d, dispatch, wait_d2h, consume), so idle
                  gaps between device kernels show which step caused them.
    Nsight Systems: the script runs as is under
        nsys profile -t cuda,nvtx,osrt -o dense python benchmarks/dense.py \\
            --preset quick --stages fill
"""

import argparse
import contextlib
import itertools
import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from rmsd_map.cli.calc_distances import select_devices
from rmsd_map.rmsd import knn
from rmsd_map.rmsd import pipelines as ppl
from rmsd_map.rmsd.kabsch_jax import _gather_and_run

STAGES = ["kernel", "indices", "indices-np", "fetch", "fill", "fill-upper", "stream", "knn"]

PRESETS = {
    # CPU-sized: a smoke test that every stage runs.
    "quick": dict(fragments=3000, atoms=12, perms=12, batch_size="50000", max_pairs=1_000_000,
                  kernel="eigen", precision="f32", devices="1", knn_fragments=1500),
    # A laptop GPU with ~8 GB (e.g. RTX 5060): 1.6 GB host matrix.
    "laptop": dict(fragments=20000, atoms=20, perms=8, batch_size="100000,400000,1000000",
                   max_pairs=20_000_000, kernel="svd,eigen", precision="f32", devices="1",
                   knn_fragments=10000),
    # A node with one or more 48 GB L40S: 6.4 GB host matrix.
    "l40s": dict(fragments=40000, atoms=20, perms=8, batch_size="200000,1000000,4000000",
                 max_pairs=40_000_000, kernel="svd,eigen", precision="f32", devices="1,all",
                 knn_fragments=20000),
}

TIMED_STEPS = ["indices", "h2d", "dispatch", "wait_d2h", "consume"]


# --------------------------------------------------------------------------
# Environment

def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment():
    """What ran the benchmark: enough to tell two machines' results apart."""
    import jaxlib
    cpu = None
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    devices = jax.devices()
    gpus = _run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,pcie.link.gen.current,pcie.link.width.current",
                 "--format=csv,noheader"])
    return {
        "host": socket.gethostname(),
        "time": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "backend": jax.default_backend(),
        "devices": [f"{d.platform}:{d.id} {d.device_kind}" for d in devices],
        "nvidia_smi": gpus.splitlines() if gpus else None,
        "cpu": cpu or platform.processor(),
        "cpu_cores": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "env": {k: v for k, v in os.environ.items()
                if k.startswith(("XLA_", "JAX_", "TF_", "CUDA_VISIBLE", "NVIDIA_TF32"))},
    }


class GpuSampler:
    """nvidia-smi utilization and memory, sampled every 100 ms in the background.

    Does nothing where nvidia-smi is missing (CPU runs, other vendors).
    """

    def __init__(self, interval_ms=100):
        self.samples = []  # (time, gpu index, util %, memory MiB)
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits", f"-lms={interval_ms}"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self.proc = None
            return
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.proc.stdout:
            with contextlib.suppress(ValueError):
                idx, util, mem = (int(float(x)) for x in line.split(","))
                self.samples.append((time.time(), idx, util, mem))

    def summary(self, t0, t1):
        """Per GPU: mean and max utilization (%) and max memory (MiB) in [t0, t1]."""
        if self.proc is None:
            return None
        per = defaultdict(list)
        for t, idx, util, mem in list(self.samples):
            if t0 <= t <= t1:
                per[idx].append((util, mem))
        return {str(i): {"util_mean": round(float(np.mean([u for u, _ in s])), 1),
                         "util_max": max(u for u, _ in s),
                         "mem_max_mib": max(m for _, m in s),
                         "samples": len(s)}
                for i, s in sorted(per.items())} or None

    def close(self):
        if self.proc is not None:
            self.proc.terminate()


# --------------------------------------------------------------------------
# Timing

class Steps:
    """Wall time per named host step, also named in jax.profiler traces."""

    def __init__(self):
        self.total = defaultdict(float)

    @contextlib.contextmanager
    def __call__(self, name):
        with jax.profiler.TraceAnnotation(name):
            t = time.perf_counter()
            try:
                yield
            finally:
                self.total[name] += time.perf_counter() - t


# --------------------------------------------------------------------------
# Workload

def synthetic(M, N, P, seed=0):
    """M random fragments of N atoms and P atom permutations (identity first)."""
    rng = np.random.default_rng(seed)
    coords = rng.normal(scale=1.5, size=(M, N, 3))
    perms = [np.arange(N)] + [rng.permutation(N) for _ in range(P - 1)]
    return coords, np.array(perms, dtype=np.int32)


def from_cor(path, M):
    from rmsd_map.mol_io.cor_reader import read_cor_file
    fragments = read_cor_file(str(path))
    if M:
        fragments = fragments[:M]
    return np.stack([f.coords for f in fragments]), np.asarray(fragments[0].perms(), dtype=np.int32)


def triu_numpy(M, batch_size):
    """triu_gen_batched_fast(M, 1, batch_size) with NumPy only (no jnp round trip)."""
    row_len = np.arange(M - 1, 0, -1, dtype=np.int64)
    row_start = np.zeros(M, dtype=np.int64)
    np.cumsum(row_len, out=row_start[1:])
    T = int(row_start[-1])
    for start in range(0, T, batch_size):
        t = np.arange(start, min(start + batch_size, T), dtype=np.int64)
        i = np.searchsorted(row_start, t, side="right") - 1
        j = t - row_start[i] + i + 1
        yield i.astype(np.int32), j.astype(np.int32)


def triu_shipped(M, batch_size):
    """The indices as calculate_pairs gets them from distance_matrix_stream."""
    for i, j in ppl.triu_gen_batched_fast(M, 1, batch_size):
        yield np.asarray(i, dtype=np.int32), np.asarray(j, dtype=np.int32)


class Config:
    """One point of the sweep, with its inputs already on the devices."""

    def __init__(self, coords, perms, kernel, precision, devices, batch_size, max_pairs):
        self.kernel, self.precision, self.batch_size = kernel, precision, batch_size
        self.devices = devices
        self.dtype = np.float64 if precision == "f64" else np.float32
        self.coords = np.asarray(coords, dtype=self.dtype)
        self.perms = perms
        self.M, self.N, _ = self.coords.shape
        self.P = len(perms)
        self.total_pairs = self.M * (self.M - 1) // 2
        self.n_pairs = min(max_pairs, self.total_pairs)
        self.n_batches = -(-self.n_pairs // batch_size)
        self.core = ppl.RMSD_KERNELS[kernel][True]
        mesh = Mesh(np.array(devices), ("pairs",))
        rep = NamedSharding(mesh, PartitionSpec())
        self.by_pair = NamedSharding(mesh, PartitionSpec("pairs"))
        X = self.coords - self.coords.mean(axis=1, keepdims=True)
        self.AB = jax.device_put(X, rep)
        self.perms_d = jax.device_put(perms, rep)
        self.AB_terms = jnp.sum(self.AB ** 2, axis=(1, 2)) / self.N
        self.n_dev = len(devices)

    def put(self, i, j):
        pad = -len(i) % self.n_dev
        return (jax.device_put(np.pad(i, (0, pad)), self.by_pair),
                jax.device_put(np.pad(j, (0, pad)), self.by_pair))

    def call(self, i_dev, j_dev):
        return _gather_and_run(self.core, self.AB, self.AB_terms, self.perms_d, i_dev, j_dev)["RMSD"]

    def describe(self):
        return dict(kernel=self.kernel, precision=self.precision, devices=self.n_dev,
                    batch_size=self.batch_size, fragments=self.M, atoms=self.N, perms=self.P)


# --------------------------------------------------------------------------
# Stages; each returns (pairs done, wall seconds, Steps, extra dict)

def warm_up(cfg):
    """First call (compile + one batch) and the latency of one batch alone."""
    i, j = next(triu_numpy(cfg.M, cfg.batch_size))
    i, j = np.resize(i, cfg.batch_size), np.resize(j, cfg.batch_size)
    i_dev, j_dev = cfg.put(i, j)
    t = time.perf_counter()
    cfg.call(i_dev, j_dev).block_until_ready()
    first = time.perf_counter() - t
    lat = []
    for _ in range(3):
        t = time.perf_counter()
        cfg.call(i_dev, j_dev).block_until_ready()
        lat.append(time.perf_counter() - t)
    return {"first_call_s": first, "batch_latency_ms": 1e3 * float(np.median(lat))}


def stage_kernel(cfg):
    steps = Steps()
    gen = triu_numpy(cfg.M, cfg.batch_size)
    on_dev = [cfg.put(*b) for b in itertools.islice(gen, min(cfg.n_batches, 4))]
    on_dev = [b for b in on_dev if len(b[0]) == len(on_dev[0][0])] # full batches only
    jax.block_until_ready(on_dev)
    t = time.perf_counter()
    out = None
    for k in range(cfg.n_batches):
        with steps("dispatch"):
            out = cfg.call(*on_dev[k % len(on_dev)])
    with steps("wait_d2h"):
        out.block_until_ready()
    return cfg.n_batches * len(on_dev[0][0]), time.perf_counter() - t, steps, {}


def stage_loop(cfg, index_gen, fetch, consume=None):
    """The calculate_pairs loop, instrumented; consume(i, j, rmsd) on the host."""
    steps = Steps()
    gen = index_gen(cfg.M, cfg.batch_size)
    done = 0
    pending = last = None

    def finish(p):
        n, i, j, res = p
        with steps("wait_d2h"):
            r = np.asarray(jax.device_get(res))[:n]
        if consume is not None:
            with steps("consume"):
                consume(i, j, r)

    t = time.perf_counter()
    for _ in range(cfg.n_batches):
        with steps("indices"):
            i, j = next(gen)
        done += len(i)
        with steps("h2d"):
            i_dev, j_dev = cfg.put(i, j)
        with steps("dispatch"):
            res = cfg.call(i_dev, j_dev)
        if fetch:
            if pending is not None:
                finish(pending)  # previous batch, while this one computes
            res.copy_to_host_async()
            pending = (len(i), i, j, res)
        else:
            last = res
    if pending is not None:
        finish(pending)
    if last is not None:
        with steps("wait_d2h"):
            last.block_until_ready()
    return done, time.perf_counter() - t, steps, {}


def fill_both(mat):
    def consume(i, j, r):
        mat[i, j] = r
        mat[j, i] = r
    return consume


def fill_upper(mat):
    def consume(i, j, r):
        mat[i, j] = r
    return consume


def mirror_upper(mat, block=2048):
    """Copy the upper triangle into the lower one, one row block at a time."""
    M = mat.shape[0]
    for r0 in range(0, M, block):
        r1 = min(r0 + block, M)
        mat[r0:r1, :r0] = mat[:r0, r0:r1].T
        sub = mat[r0:r1, r0:r1]
        lower = np.tril_indices(r1 - r0, -1)
        sub[lower] = sub.T[lower]


def stage_stream(cfg):
    steps = Steps()
    mat = np.zeros((cfg.M, cfg.M), dtype=np.float32)
    consume = fill_both(mat)
    stream = ppl.distance_matrix_stream(cfg.coords, cfg.perms, cfg.batch_size, kernel=cfg.kernel,
                                        dtype=cfg.dtype, devices=cfg.devices)
    done = 0
    t = time.perf_counter()
    for b in itertools.islice(stream, cfg.n_batches):
        with steps("consume"):
            consume(b["i"], b["j"], b["RMSD"])
        done += len(b["i"])
    return done, time.perf_counter() - t, steps, {}


def stage_knn(cfg, M_knn, k=15):
    coords = cfg.coords[:M_knn]
    plan = knn.plan_knn(len(coords), cfg.N, cfg.P, k + 1, cfg.dtype)
    steps = Steps()
    t = time.perf_counter()
    for _ in knn.knn_stream(coords, cfg.perms, plan, kernel=cfg.kernel, device=cfg.devices[0]):
        pass
    return plan.n_pairs, time.perf_counter() - t, steps, {"knn_plan": plan.describe(), "knn_fragments": len(coords)}


def run_stage(cfg, name, args):
    """Run one stage; matrices are allocated fresh so page faults are counted."""
    if name == "kernel":
        return stage_kernel(cfg)
    if name == "indices":
        return stage_loop(cfg, triu_shipped, fetch=False)
    if name == "indices-np":
        return stage_loop(cfg, triu_numpy, fetch=False)
    if name == "fetch":
        return stage_loop(cfg, triu_shipped, fetch=True)
    if name == "fill":
        mat = np.zeros((cfg.M, cfg.M), dtype=np.float32)
        return stage_loop(cfg, triu_shipped, fetch=True, consume=fill_both(mat))
    if name == "fill-upper":
        mat = np.zeros((cfg.M, cfg.M), dtype=np.float32)
        out = stage_loop(cfg, triu_numpy, fetch=True, consume=fill_upper(mat))
        t = time.perf_counter()
        mirror_upper(mat)
        out[3]["finalize_s"] = time.perf_counter() - t
        return out
    if name == "stream":
        return stage_stream(cfg)
    if name == "knn":
        key = (cfg.kernel, cfg.precision)  # once per kernel and precision
        if cfg.n_dev != 1 or key in args.knn_done or (cfg.kernel == "svd" and args.skip_knn_svd):
            return None
        args.knn_done.add(key)
        return stage_knn(cfg, min(args.knn_fragments, cfg.M))
    raise ValueError(name)


# --------------------------------------------------------------------------
# Report

def row(cfg, stage, warm, done, wall, steps, extra, gpu, env):
    n_batches = -(-done // cfg.batch_size) if stage != "knn" else None
    per_batch = {f"{k}_ms": 1e3 * steps.total[k] / n_batches
                 for k in TIMED_STEPS if n_batches and k in steps.total}
    return {
        **cfg.describe(), "stage": stage, "pairs": done, "wall_s": wall,
        "pairs_per_s": done / wall, "pair_perms_per_s": done * cfg.P / wall,
        "batches": n_batches, **per_batch, **warm, **extra, "gpu": gpu, "env": env,
    }


def fmt_gpu(gpu, devices):
    if not gpu:
        return "n/a"
    used = [gpu[k] for k in sorted(gpu) if int(k) < len(devices)] or list(gpu.values())
    return " ".join(f"{g['util_mean']:.0f}/{g['util_max']}" for g in used)


def markdown(rows, env):
    out = ["## Environment", "",
           f"- host {env['host']}, {env['time']}; Python {env['python']}, "
           f"JAX {env['jax']} / jaxlib {env['jaxlib']}, backend {env['backend']}",
           f"- devices: {', '.join(env['devices'])}",
           f"- CPU: {env['cpu']} ({env['cpu_cores']} cores)"]
    for g in env["nvidia_smi"] or []:
        out.append(f"- GPU: {g}")
    if env["env"]:
        out.append(f"- env: {env['env']}")
    out += ["", "## Results", "",
            "Mpairs/s: pairs per second, in millions. GPU %: mean/max nvidia-smi utilization "
            "per used GPU. Host columns: milliseconds per batch.", "",
            "| kernel | prec | dev | batch | stage | Mpairs/s | Mpair-perms/s | GPU % | "
            "indices | h2d | dispatch | wait_d2h | consume | notes |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ms = [f"{r[k + '_ms']:.1f}" if k + "_ms" in r else "" for k in TIMED_STEPS]
        notes = []
        if r["stage"] == "kernel":
            notes.append(f"first call {r['first_call_s']:.2f} s, 1 batch {r['batch_latency_ms']:.1f} ms")
        if "finalize_s" in r:
            notes.append(f"mirror {r['finalize_s']:.2f} s")
        if "knn_fragments" in r:
            notes.append(f"{r['knn_fragments']} fragments, all pairs")
        out.append(f"| {r['kernel']} | {r['precision']} | {r['devices']} | {r['batch_size']} | "
                   f"{r['stage']} | {r['pairs_per_s'] / 1e6:.2f} | {r['pair_perms_per_s'] / 1e6:.1f} | "
                   f"{fmt_gpu(r['gpu'], range(r['devices']))} | " + " | ".join(ms) + f" | {'; '.join(notes)} |")
    return "\n".join(out)


# --------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n".join(__doc__.split("\n")[2:]))
    p.add_argument("--preset", choices=list(PRESETS), default="quick")
    p.add_argument("--cor", type=Path, help="use the fragments of this COR file instead of random ones")
    p.add_argument("--fragments", type=int, help="number of fragments M (with --cor: the first M)")
    p.add_argument("--atoms", type=int, help="atoms per synthetic fragment")
    p.add_argument("--perms", type=int, help="permutations of a synthetic fragment")
    p.add_argument("--batch-size", help="comma-separated batch sizes")
    p.add_argument("--max-pairs", type=int, help="pairs per stage (first pairs of the triangle)")
    p.add_argument("--kernel", help=f"comma-separated, of {list(ppl.RMSD_KERNELS)}")
    p.add_argument("--precision", help="comma-separated, of f32, f64")
    p.add_argument("--backend", choices=["cpu", "gpu"],
                   help="run on this backend (default: JAX's default, i.e. the GPU if there is one)")
    p.add_argument("--devices", help="comma-separated device counts; 'all' for every device")
    p.add_argument("--stages", default=",".join(STAGES), help=f"comma-separated, of {STAGES}")
    p.add_argument("--knn-fragments", type=int, help="fragments for the knn stage")
    p.add_argument("--skip-knn-svd", action="store_true", help="skip the knn stage for the svd kernel")
    p.add_argument("--out", type=Path, help="directory for the JSON lines file")
    p.add_argument("--trace", type=Path, help="write a jax.profiler trace of --trace-stage here")
    p.add_argument("--trace-stage", default="fill", choices=STAGES)
    args = p.parse_args()
    for k, v in PRESETS[args.preset].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    args.knn_done = set()
    return args


def main():
    args = parse_args()
    select_devices(None)  # on CPU: one JAX device per core, as the CLI does
    all_devices = jax.devices(args.backend)
    env = environment()
    print(f"# Dense-path benchmark ({args.preset} preset)\n", flush=True)
    if args.cor:
        coords, perms = from_cor(args.cor, args.fragments)
    else:
        coords, perms = synthetic(args.fragments, args.atoms, args.perms)
    stages = [s.strip() for s in args.stages.split(",")]
    for s in stages:
        if s not in STAGES:
            raise SystemExit(f"unknown stage {s!r}; choose from {STAGES}")
    counts = sorted({len(all_devices) if d.strip() == "all" else min(int(d), len(all_devices))
                     for d in args.devices.split(",")})
    grid = list(itertools.product(args.kernel.split(","), args.precision.split(","), counts,
                                  [int(b) for b in args.batch_size.split(",")]))
    print(f"{len(coords)} fragments, {coords.shape[1]} atoms, {len(perms)} permutations; "
          f"{len(grid)} configuration(s) x {len(stages)} stage(s)", file=sys.stderr, flush=True)

    sampler = GpuSampler()
    out_file = None
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        out_file = args.out / f"dense-{env['host']}-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    rows = []
    try:
        for n, (kernel, precision, n_dev, batch) in enumerate(grid):
            with jax.enable_x64(precision == "f64"):
                cfg = Config(coords, perms, kernel, precision, all_devices[:n_dev], batch, args.max_pairs)
                print(f"[{n + 1}/{len(grid)}] {cfg.describe()}, {cfg.n_pairs} pairs per stage",
                      file=sys.stderr, flush=True)
                warm = warm_up(cfg)
                for stage in stages:
                    t0 = time.time()
                    result = run_stage(cfg, stage, args)
                    if result is None:
                        continue
                    done, wall, steps, extra = result
                    time.sleep(0.25)  # let the sampler catch the tail
                    r = row(cfg, stage, warm, done, wall, steps, extra,
                            sampler.summary(t0, time.time()), env)
                    rows.append(r)
                    print(f"  {stage:<11} {r['pairs_per_s'] / 1e6:8.2f} Mpairs/s  "
                          f"GPU % {fmt_gpu(r['gpu'], cfg.devices)}", file=sys.stderr, flush=True)
                    if out_file:
                        with open(out_file, "a") as f:
                            f.write(json.dumps(r) + "\n")
                if args.trace and n == 0:
                    with jax.profiler.trace(str(args.trace)):
                        run_stage(cfg, args.trace_stage, args)
                    print(f"  trace of {args.trace_stage} written to {args.trace}", file=sys.stderr)
    finally:
        sampler.close()
    print(markdown(rows, env))
    if out_file:
        print(f"\nJSON lines: {out_file}", file=sys.stderr)


if __name__ == "__main__":
    main()
