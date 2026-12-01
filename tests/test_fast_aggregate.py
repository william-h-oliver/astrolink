"""Unit, equivalence, and bug-regression tests for AstroLink's fast
superlevel-set CSR + zero-allocation Union-Find/linked-list backend."""

import numpy as np
import pytest

from astrolink import AstroLink
from astrolink.fast_aggregate import (
    aggregate_ordered_pairs_uf_njit,
    aggregate_superlevel_from_knn,
    argsort_vertices_desc,
)


@pytest.mark.parametrize("flt_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("idx_dtype", [np.uint32, np.uint64])
def test_parallel_radix_sort_desc(flt_dtype, idx_dtype):
    rng = np.random.default_rng(7)
    # Include negatives, zeros, positives, and exact ties
    n = 25_000
    x = rng.uniform(-5.0, 5.0, size=n).astype(flt_dtype)
    x[::100] = flt_dtype(0.0)
    x[1::100] = flt_dtype(0.5)
    x[2::100] = flt_dtype(-0.5)

    vo, rk, lr_s = argsort_vertices_desc(x, idx_dtype)
    assert vo.dtype == np.dtype(idx_dtype)
    assert rk.dtype == np.dtype(idx_dtype)
    assert lr_s.dtype == np.dtype(flt_dtype)
    assert np.all(lr_s[:-1] >= lr_s[1:])
    assert np.array_equal(lr_s, x[vo])
    assert np.array_equal(rk[vo], np.arange(n, dtype=idx_dtype))

    # Verify stability on ties (ascending original index for equal keys)
    ties = np.where(lr_s[:-1] == lr_s[1:])[0]
    assert np.all(vo[ties] < vo[ties + 1])


@pytest.mark.parametrize("flt_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("idx_dtype", [np.uint32, np.uint64])
def test_superlevel_and_ordered_pairs_all_dtypes(flt_dtype, idx_dtype):
    rng = np.random.default_rng(11)
    P = np.vstack([
        rng.normal(0.0, 1.0, (4000, 3)),
        rng.normal(5.0, 0.3, (1000, 3)),
        rng.normal(-5.0, 0.25, (800, 3)),
    ]).astype(flt_dtype)

    c = AstroLink(P, adaptive=0, S=3.5, workers=4)
    c.transform_data()
    c.estimate_density_and_kNN()
    kNN = c.kNN.astype(idx_dtype)
    lr = c.logRho.astype(flt_dtype)

    o_sl, g_sl, p_sl = aggregate_superlevel_from_knn(lr, kNN)
    assert o_sl.dtype == np.dtype(idx_dtype)
    assert g_sl.dtype == np.dtype(idx_dtype)
    assert p_sl.dtype == np.dtype(flt_dtype)
    assert np.unique(o_sl).size == P.shape[0]
    assert np.all(p_sl >= 0.0) and np.all(p_sl <= 1.0)

    pairs, edges = c._make_graph_njit(lr, kNN)
    op = pairs[edges.argsort()[::-1]]
    o_uf, g_uf, p_uf = aggregate_ordered_pairs_uf_njit(
        lr, op,
        idx_dtype(lr.size), idx_dtype(0), idx_dtype(1), idx_dtype(2), flt_dtype(0.0),
    )
    assert o_uf.dtype == np.dtype(idx_dtype)
    assert g_uf.dtype == np.dtype(idx_dtype)
    assert p_uf.dtype == np.dtype(flt_dtype)
    assert np.all(p_uf >= 0.0) and np.all(p_uf <= 1.0)


def test_bug_a2_float32_matches_float64_noise_correction():
    """Regression test for Bug A2: float32 and float64 must apply identical
    noise correction to `prominences[id_leq, 1]` and never produce negative
    prominences in column 0."""
    rng = np.random.default_rng(42)
    P = np.vstack([
        rng.normal(0.0, 1.0, (10_000, 3)),
        rng.normal(6.0, 0.4, (2_000, 3)),
        rng.normal(-6.0, 0.35, (1_500, 3)),
    ]).astype(np.float32)

    c = AstroLink(P, adaptive=0, workers=4)
    c.transform_data()
    c.estimate_density_and_kNN()
    pairs, edges = c._make_graph_njit(c.logRho, c.kNN)
    op = pairs[edges.argsort()[::-1]]

    o32, g32, p32 = c._aggregate_njit_float32_uint32(c.logRho.astype(np.float32), op)
    o64, g64, p64 = c._aggregate_njit_float64_uint32(c.logRho.astype(np.float64), op)
    assert np.array_equal(o32, o64)
    assert np.array_equal(g32, g64)
    assert np.all(p32 >= 0.0)
    assert np.allclose(p32, p64, atol=1e-5)


def test_bug_a3_workers_minus_one():
    """Regression test for Bug A3: workers=-1 must not crash numba.set_num_threads."""
    rng = np.random.default_rng(1)
    P = rng.normal(0, 1, (1000, 2))
    c = AstroLink(P, workers=-1)
    c.run()
    assert c.ordering.size == 1000


def test_bug_a4_rescale_zero_variance_column():
    """Regression test for Bug A4: zero-variance feature column must not leave
    uninitialized memory in P_transform."""
    rng = np.random.default_rng(2)
    P = np.column_stack([rng.normal(0, 2, 1000), np.full(1000, 3.5), rng.normal(0, 0.5, 1000)])
    out = AstroLink._rescale_njit(P)
    assert np.allclose(out[:, 1], 3.5)
    assert np.isclose(out[:, 0].std(), 1.0, atol=1e-6)
    assert np.isclose(out[:, 2].std(), 1.0, atol=1e-6)


def test_bug_a5_duplicate_points_no_overflow():
    """Regression test for Bug A5: >= k_link exact duplicate points must not
    cause out-of-bounds writes in _make_graph_njit or aggregate."""
    rng = np.random.default_rng(3)
    P = np.vstack([
        rng.normal(0, 1, (2000, 3)),
        np.zeros((25, 3)),  # 25 identical points (> k_den and > k_link)
        rng.normal(8, 0.3, (500, 3)),
    ]).astype(np.float32)
    c = AstroLink(P, k_den=20, adaptive=0, S=3.5, workers=4)
    c.run()
    assert np.unique(c.ordering).size == P.shape[0]
    assert np.all(np.isfinite(c.prominences))


def test_bug_a6_uint64_clusters_dtype_preserved():
    """Regression test for Bug A6: extract_clusters must preserve uint64 dtype."""
    rng = np.random.default_rng(4)
    P = np.vstack([rng.normal(0, 1, (2000, 2)), rng.normal(8, 0.3, (500, 2))])
    c = AstroLink(P, adaptive=0, S=3.5, workers=4)
    c.transform_data()
    c.estimate_density_and_kNN()
    c.kNN = c.kNN.astype(np.uint64)
    c.aggregate()
    c.compute_significances()
    c.extract_clusters()
    assert c.ordering.dtype == np.uint64
    assert c.groups.dtype == np.uint64
    assert c.clusters.dtype == np.uint64


def test_bug_a7_auto_k_link_with_small_k_den():
    """Regression test for Bug A7: k_link='auto' must be clamped to <= k_den."""
    rng = np.random.default_rng(5)
    P = rng.normal(0, 1, (1000, 3))
    c = AstroLink(P, k_den=5, k_link="auto", workers=2)
    assert c.k_link == 5
    c.run()
    assert c.ordering.size == 1000


def test_disconnected_components_and_weighted_logrho():
    """Verify multi-root merging on widely separated clusters and weighted logRho."""
    rng = np.random.default_rng(6)
    P = np.vstack([
        rng.normal([0, 0, 0], 0.2, (1500, 3)),
        rng.normal([100, 0, 0], 0.2, (800, 3)),
        rng.normal([0, 100, 0], 0.2, (600, 3)),
    ]).astype(np.float32)
    w = rng.uniform(1.0, 3.0, size=P.shape[0]).astype(np.float32)
    c = AstroLink(P, weights=w, k_den=16, adaptive=0, S=3.5, h_style=1, workers=4)
    c.run()
    assert np.unique(c.ordering).size == P.shape[0]
    assert c.clusters.shape[0] >= 3  # root + at least the separated clusters
    assert np.all(c.prominences >= 0.0) and np.all(c.prominences <= 1.0)
