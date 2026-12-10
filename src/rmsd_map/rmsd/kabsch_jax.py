#!/usr/bin/env python3

import jax
import jax.numpy as jnp
import numpy as np
from datetime import datetime
from functools import partial
from jax.sharding import Mesh, NamedSharding, PartitionSpec

class Reporter:
    def __init__(self, expected_total, report_spacing):
        self.start_time = datetime.now()
        self.spacing = report_spacing
        self.total = expected_total
        self.log_storage = [{"Time": self.start_time, "Time_relative": 0.0, "Batches": 0, "Distances": 0 }]

    def log(self, batches, distances):
        now = datetime.now()
        time = now  - self.start_time
        log_item = {"Time": now, "Time_relative": time.total_seconds(), "Batches": batches, "Distances": distances}
        self.log_storage.append(log_item)
        self.report()

    def report(self):
        log_item = self.log_storage[-1]
        if log_item["Batches"] % self.spacing == 0:
            print( f"{log_item["Time_relative"]}s: {log_item["Distances"]}/{self.total}")

@jax.jit
def kabsch_rmsd_improp(A, # (B, N, 3), B - batch size, N - number of atoms
                       B, # (B, N, 3)
                       perms, # (P, N)
                       A_sq_sum = None, # (B,)
                       B_sq_sum = None): # (B,)
    N = A.shape[1]
    if A_sq_sum is None:
        A_sq_sum = jnp.sum(A**2, axis = [1,2])/N
    if B_sq_sum is None:
        B_sq_sum = jnp.sum(B**2, axis = [1,2])/N
    Ap = jnp.take(A, perms, axis = 1) # Ap: (B, P, N, 3)
    Rp = jnp.einsum("bpij,bik->bpjk", Ap, B) #Rp: (B, P, 3, 3)
    S = jnp.linalg.svd(Rp, compute_uv = False) #S: (B, P, 3)
    S_term = jnp.max(jnp.sum(S, axis = 2), axis = 1) * 2 / N
    MSD  = jnp.maximum(A_sq_sum + B_sq_sum - S_term, 0.0)
    RMSD = jnp.sqrt(MSD)
    return {"RMSD": RMSD}


@jax.jit
def kabsch_rmsd_proper(A, # (B, N, 3), B - batch size, N - number of atoms
                       B, # (B, N, 3)
                       perms, # (P, N)
                       A_sq_sum = None, # (B,)
                       B_sq_sum = None): # (B,)
    """RMSD over proper rotations only; RMSD-only counterpart of kabsch_full_proper."""
    N = A.shape[1]
    if A_sq_sum is None:
        A_sq_sum = jnp.sum(A**2, axis = [1,2])/N
    if B_sq_sum is None:
        B_sq_sum = jnp.sum(B**2, axis = [1,2])/N
    Ap = jnp.take(A, perms, axis = 1) # Ap: (B, P, N, 3)
    Rp = jnp.einsum("bpij,bik->bpjk", Ap, B) #Rp: (B, P, 3, 3)
    detsigns = jnp.where(jnp.signbit(jnp.linalg.det(Rp)), -1, 1) # (B, P)
    S = jnp.linalg.svd(Rp, compute_uv = False) #S: (B, P, 3)
    S = S.at[:,:,2].multiply(detsigns)
    S_term = jnp.max(jnp.sum(S, axis = 2), axis = 1) * 2 / N
    MSD  = jnp.maximum(A_sq_sum + B_sq_sum - S_term, 0.0)
    RMSD = jnp.sqrt(MSD)
    return {"RMSD": RMSD}


@jax.jit
def kabsch_full_improp(A, # (B, N, 3)
                       B, # (B, N, 3)
                       perms, # (P, N)
                       A_sq_sum = None, # (B,)
                       B_sq_sum = None): # (B,)
    N = A.shape[1]
    if A_sq_sum is None:
        A_sq_sum = jnp.sum(A**2, axis = [1,2])/N
    if B_sq_sum is None:
        B_sq_sum = jnp.sum(B**2, axis = [1,2])/N
    Ap = jnp.take(A, perms, axis = 1) # Ap: (B, P, N, 3)
    Rp = jnp.einsum("bpij,bik->bpjk", Ap, B) #Rp: (B, P, 3, 3)
    U, S, tV = jnp.linalg.svd(Rp, compute_uv = True) #S: (B, P, 3), # U,tV: (B, P, 3, 3)
    permut_S_terms = jnp.sum(S, axis = 2) * 2 / N # (B,P)
    best_i = jnp.argmax(permut_S_terms, axis = 1) #(B)
    best_i_2d = jnp.expand_dims(best_i, 1) # (B, 1)
    best_i_4d = jnp.expand_dims(best_i, (1,2,3)) # (B, 1, 1, 1)
    best_perms = jnp.take_along_axis(perms, best_i_2d, axis = 0) # (B, N)
    S_term = jnp.take_along_axis(permut_S_terms, best_i_2d, axis = 1) # (B,1)
    S_term = jnp.squeeze(S_term, axis = 1) # (B)
    MSD = jnp.maximum(A_sq_sum  + B_sq_sum - S_term, 0)
    RMSD = jnp.sqrt(MSD)
    Rot = jnp.einsum("bpij,bpjk->bpik", U,tV) # (B, P, 3, 3)
    Rot = jnp.take_along_axis(Rot, best_i_4d , axis = 1) # (B, 1, 3, 3)
    Rot = jnp.squeeze(Rot, axis = 1) # (B, 3, 3)
    A_best = jnp.take_along_axis(Ap, best_i_4d, axis = 1)
    A_best = jnp.squeeze(A_best, axis = 1) # (B, N, 3)
    Trans = jnp.einsum("bji,bnj->bni", Rot, A_best) # (B, N, 3)
    return {'RMSD':RMSD, 'Permutation':best_perms, 'Rotation':Rot, 'Transformed':Trans}


@jax.jit
def kabsch_full_proper(A, # (B, N, 3)
                       B, # (B, N, 3)
                       perms, # (P, N)
                       A_sq_sum = None, # (B,)
                       B_sq_sum = None): # (B,)
    M, N, _ = A.shape
    P, _ = perms.shape
    if A_sq_sum is None:
        A_sq_sum = jnp.sum(A**2, axis = [1,2])/N
    if B_sq_sum is None:
        B_sq_sum = jnp.sum(B**2, axis = [1,2])/N
    Ap = jnp.take(A, perms, axis = 1) # Ap: (B, P, N, 3)
    Rp = jnp.einsum("bpij,bik->bpjk", Ap, B) #Rp: (B, P, 3, 3)
    dets = jnp.linalg.det(Rp) # (B, P)
    detsigns = jnp.signbit(dets).astype(jnp.int32)  * -2 + 1 # (B, P)
    eye = jnp.tile(jnp.eye(3), (M, P, 1, 1))
    eye = eye.at[:, :, 2, 2].set(detsigns)
    U, S, tV = jnp.linalg.svd(Rp, compute_uv = True) #S: (B, P, 3), # U,tV: (B, P, 3, 3)
    S_new = S.at[:,:,2].set(S[:,:,2] * detsigns)
    permut_S_terms = jnp.sum(S_new, axis = 2) * 2 / N # (B,P)
    best_i = jnp.argmax(permut_S_terms, axis = 1) #(B)
    best_i_2d = jnp.expand_dims(best_i, 1) # (B, 1)
    best_i_4d = jnp.expand_dims(best_i, (1,2,3)) # (B, 1, 1, 1)
    best_perms = jnp.take_along_axis(perms, best_i_2d, axis = 0) # (B, N)
    S_term = jnp.take_along_axis(permut_S_terms, best_i_2d, axis = 1) # (B,1)
    S_term = jnp.squeeze(S_term, axis = 1) # (B)
    MSD = jnp.maximum(A_sq_sum  + B_sq_sum - S_term, 0)
    RMSD = jnp.sqrt(MSD)
    Rot = jnp.einsum("bpij,bpjl,bplk->bpik", U, eye, tV) # (B, P, 3, 3)
    Rot = jnp.take_along_axis(Rot, best_i_4d , axis = 1) # (B, 1, 3, 3)
    Rot = jnp.squeeze(Rot, axis = 1) # (B, 3, 3)
    A_best = jnp.take_along_axis(Ap, best_i_4d, axis = 1)
    A_best = jnp.squeeze(A_best, axis = 1) # (B, N, 3)
    Trans = jnp.einsum("bji,bnj->bni", Rot, A_best) # (B, N, 3)
    return {'RMSD':RMSD, 'Permutation':best_perms, 'Rotation':Rot, 'Transformed':Trans}


@partial(jax.jit, static_argnums=0)
def _gather_and_run(rmsd_kernel, AB, AB_terms, permutations, i, j):
    """Gather the pairs (i, j) and run the kernel in one jitted call, so each
    device gathers only the pairs of its own shard."""
    return rmsd_kernel(AB[i], AB[j], permutations, AB_terms[i], AB_terms[j])


def calculate_pairs(AB,
                    permutations,
                    batched_index_gen,
                    rmsd_kernel,
                    logger = None,
                    devices = None):
    """Run rmsd_kernel on batches of index pairs (i, j); yield NumPy dicts.

    Each batch is split along the pair axis over `devices` (default: all of
    jax.devices()), with AB and the permutations replicated on every device.
    This is the same on several CPU devices (see jax_num_cpu_devices) and on
    several GPUs. Batches are padded to a multiple of the device count with
    the pair (0, 0); the padding is cut off before results are yielded.
    """
    devices = jax.devices() if devices is None else list(devices)
    mesh = Mesh(np.array(devices), ("pairs",))
    replicated = NamedSharding(mesh, PartitionSpec())
    by_pair = NamedSharding(mesh, PartitionSpec("pairs"))
    n_dev = len(devices)
    AB = jax.device_put(AB, replicated)
    permutations = jax.device_put(permutations, replicated)
    N = AB.shape[1]
    AB_terms = jnp.sum(AB**2, axis = (1,2)) / N # replicated, like AB

    def finish(pending):
        n, i, j, result = pending
        result = jax.device_get(result) # sync copy, mostly done by the async copy
        return {"i": i, "j": j, **{k: v[:n] for k, v in result.items()}}

    pending = None
    batch_count = 0
    dist_count = 0
    for i, j in batched_index_gen:
        i = np.asarray(i, dtype=np.int32)
        j = np.asarray(j, dtype=np.int32)
        n = len(i)
        pad = -n % n_dev
        i_dev = jax.device_put(np.pad(i, (0, pad)), by_pair)
        j_dev = jax.device_put(np.pad(j, (0, pad)), by_pair)
        result = _gather_and_run(rmsd_kernel, AB, AB_terms, permutations, i_dev, j_dev)
        batch_count += 1
        dist_count += n
        if logger:
            logger.log(batches = batch_count, distances = dist_count)
        if pending is not None:
            yield finish(pending) # previous batch, while this one computes
        for v in result.values():
            v.copy_to_host_async() # async copy for current iteration
        pending = (n, i, j, result)
    if pending is not None:
        yield finish(pending) # the last batch


