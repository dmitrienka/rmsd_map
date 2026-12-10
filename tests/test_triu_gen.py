#!/usr/bin/env python3
import numpy as np
import pytest

from rmsd_map.rmsd.pipelines import triu_gen_batched, triu_gen_batched_fast


def _collect(gen):
    batches = [(np.asarray(i), np.asarray(j)) for i, j in gen]
    return batches


@pytest.mark.parametrize("M", [0, 1, 2, 3, 7, 50])
@pytest.mark.parametrize("k", [0, 1, 2, 5])
@pytest.mark.parametrize("batch_size", [1, 3, 16, 10_000])
def test_matches_reference(M, k, batch_size):
    ref = _collect(triu_gen_batched(M, k, batch_size))
    fast = _collect(triu_gen_batched_fast(M, k, batch_size))
    assert len(ref) == len(fast)
    for (ri, rj), (fi, fj) in zip(ref, fast):
        assert fi.dtype == np.int32 and fj.dtype == np.int32
        np.testing.assert_array_equal(ri, fi)
        np.testing.assert_array_equal(rj, fj)


@pytest.mark.parametrize("M,k", [(123, 1), (64, 0), (40, 3)])
def test_matches_numpy_triu(M, k):
    ti, tj = np.triu_indices(M, k)
    batches = _collect(triu_gen_batched_fast(M, k, 97))
    i = np.concatenate([b[0] for b in batches])
    j = np.concatenate([b[1] for b in batches])
    np.testing.assert_array_equal(i, ti)
    np.testing.assert_array_equal(j, tj)
    assert all(len(b[0]) == 97 for b in batches[:-1])
