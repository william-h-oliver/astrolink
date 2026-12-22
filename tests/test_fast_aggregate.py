"""Unit, equivalence, and bug-regression tests for AstroLink's fast
superlevel-set CSR + zero-allocation Union-Find/linked-list backend."""

import numpy as np
import pytest

from astrolink import AstroLink
from astrolink.fast_aggregate import (
    _build_dedup_rank_csr_njit,
    _scatter_edges_to_bins_njit,
    aggregate_ordered_pairs_uf_njit,
    aggregate_superlevel_from_knn,
    argsort_vertices_desc,
)


def _make_gaia_like_dataset(n_samples: int, seed: int = 42, dtype=np.float32):
    """Realistic 6D (d_intrinsic=5) Milky Way background + embedded clusters.

    Keeps the signal cluster fraction at ~1.5–2% of merge-tree groups across
    dataset sizes (matching real Gaia DR3 catalogues) and spans compact cores
    through broader associations log-uniformly in scale so the prominence
    distribution has no extreme empty gap that triggers L-BFGS-B line-search
    stalls.
    """
    rng = np.random.default_rng(seed)
    n_clusters = max(10, min(150, n_samples // 7500))
    n_cl_total = int(0.04 * n_samples)
    n_bg = n_samples - n_cl_total

    bg_pos = rng.normal(0.0, [1.0, 1.0, 0.35], size=(n_bg, 3)).astype(dtype)
    bg_vel = rng.normal(0.0, [1.5, 1.5, 0.9], size=(n_bg, 3)).astype(dtype)
    bg = np.hstack([bg_pos, bg_vel])

    cl_sizes = rng.multinomial(n_cl_total, np.ones(n_clusters) / n_clusters)
    base_scales = np.exp(np.linspace(np.log(0.02), np.log(0.09), n_clusters))
    rng.shuffle(base_scales)
    parts = [bg]
    for sz, bscale in zip(cl_sizes, base_scales):
        sz = int(sz)
        if sz == 0:
            continue
        center = rng.normal(0.0, [1.2, 1.2, 0.5, 1.6, 1.6, 1.0], size=6)
        scale = bscale * rng.uniform(0.8, 1.2, size=6)
        parts.append(rng.normal(center, scale, size=(sz, 6)).astype(dtype))

    P = np.vstack(parts).astype(dtype, copy=False)
    rng.shuffle(P, axis=0)
    weights = rng.uniform(1.0, 2.5, size=n_samples).astype(dtype)
    return P, weights


def _parent_index_from_ids(ids: np.ndarray) -> dict[int, int]:
    """Map each cluster index (excluding root 0) to its parent cluster index."""
    id_to_idx = {str(cid): i for i, cid in enumerate(ids)}
    parents: dict[int, int] = {}
    for i, cid in enumerate(ids):
        if i == 0:
            continue
        parent_id = str(cid).rsplit("-", 1)[0]
        parents[i] = id_to_idx[parent_id]
    return parents


def _compare_catalogues(
    ref: AstroLink,
    new: AstroLink,
    min_jaccard_thresh: float = 0.95,
    sig_rtol: float = 0.08,
    sig_atol: float = 0.35,
):
    """Compare two AstroLink catalogues on memberships, hierarchy, and significances."""
    n_cl_ref = ref.clusters.shape[0]
    n_cl_new = new.clusters.shape[0]
    assert n_cl_ref == n_cl_new, f"Cluster count mismatch: ref={n_cl_ref} vs new={n_cl_new}"

    # Root cluster matches trivially (index 0)
    assert str(ref.ids[0]) == "1" and str(new.ids[0]) == "1"
    assert np.isinf(ref.significances[0]) and np.isinf(new.significances[0])

    # Match non-root clusters via maximum Jaccard overlap
    sets_ref = [set(ref.ordering[int(c0) : int(c1)].tolist()) for c0, c1 in ref.clusters[1:]]
    sets_new = [set(new.ordering[int(c0) : int(c1)].tolist()) for c0, c1 in new.clusters[1:]]

    # Build bijection new_idx -> ref_idx (1-based cluster indices, with 0 -> 0)
    new_to_ref = {0: 0}
    used_ref: set[int] = set()
    jaccards = []
    for i_new, sn in enumerate(sets_new):
        best_j = -1.0
        best_r = -1
        for i_ref, sr in enumerate(sets_ref):
            if i_ref in used_ref:
                continue
            inter = len(sn & sr)
            if inter == 0:
                continue
            j = inter / len(sn | sr)
            if j > best_j:
                best_j = j
                best_r = i_ref
        assert best_r != -1, f"Unmatched cluster index {i_new + 1}"
        used_ref.add(best_r)
        new_to_ref[i_new + 1] = best_r + 1
        jaccards.append(best_j)

    jacc_arr = np.asarray(jaccards, dtype=np.float64)
    if jacc_arr.size > 0:
        assert float(np.median(jacc_arr)) >= 0.999, f"Median Jaccard too low: {np.median(jacc_arr)}"
        assert float(np.min(jacc_arr)) >= min_jaccard_thresh, (
            f"Min Jaccard {np.min(jacc_arr):.6f} < {min_jaccard_thresh}"
        )

    # Verify hierarchy isomorphism: depth distribution & parent-child mapping
    depths_ref = sorted(str(cid).count("-") for cid in ref.ids)
    depths_new = sorted(str(cid).count("-") for cid in new.ids)
    assert depths_ref == depths_new, f"Hierarchy depth mismatch: {depths_ref} vs {depths_new}"

    par_ref = _parent_index_from_ids(ref.ids)
    par_new = _parent_index_from_ids(new.ids)
    for i_new in range(1, n_cl_new):
        assert new_to_ref[par_new[i_new]] == par_ref[new_to_ref[i_new]], (
            f"Parent mismatch for cluster {new.ids[i_new]}: "
            f"new parent maps to {new_to_ref[par_new[i_new]]}, "
            f"ref parent is {par_ref[new_to_ref[i_new]]}"
        )

    # Verify Beta fit parameters & matched cluster significances
    assert np.allclose(new.pFit, ref.pFit, rtol=0.08, atol=0.15), (
        f"pFit mismatch: new={new.pFit} vs ref={ref.pFit}"
    )
    for i_new in range(1, n_cl_new):
        s_new = float(new.significances[i_new])
        s_ref = float(ref.significances[new_to_ref[i_new]])
        if np.isinf(s_ref) and np.isinf(s_new):
            continue
        if np.isfinite(s_ref) and np.isfinite(s_new):
            assert np.isclose(s_new, s_ref, rtol=sig_rtol, atol=sig_atol), (
                f"Significance mismatch for cluster {new.ids[i_new]}: new={s_new:.3f} vs ref={s_ref:.3f}"
            )
        else:
            # One side hit numerical survival-function saturation (~38.45 sigma -> inf)
            finite_val = s_ref if np.isfinite(s_ref) else s_new
            assert finite_val > 15.0, (
                f"Unexpected finite vs inf significance mismatch: new={s_new} vs ref={s_ref}"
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
    """Verify bit-for-bit equality between rank-indexed superlevel CSR and
    ordered-pairs UF MST given identical edge tie-breaking, plus catalogue
    equivalence under independent `edges.argsort()` tie-breaking."""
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
    n_samples = lr.size

    # 1. Run superlevel CSR path
    o_sl, g_sl, p_sl = aggregate_superlevel_from_knn(lr, kNN)
    assert o_sl.dtype == np.dtype(idx_dtype)
    assert g_sl.dtype == np.dtype(idx_dtype)
    assert p_sl.dtype == np.dtype(flt_dtype)
    assert np.unique(o_sl).size == n_samples
    assert np.all(p_sl >= 0.0) and np.all(p_sl <= 1.0)

    # 2. Extract exact edge sequence visited by the rank-indexed CSR and verify
    #    BIT-FOR-BIT identity with aggregate_ordered_pairs_uf_njit
    vo, rk, _ = argsort_vertices_desc(lr, idx_dtype)
    n_bins = min(256, max(1, n_samples))
    buf_lo, buf_hi, bin_ptr, bin_width = _scatter_edges_to_bins_njit(kNN, rk, n_bins)
    hi_indptr, hi_len, hi_r = _build_dedup_rank_csr_njit(
        buf_lo, buf_hi, bin_ptr, bin_width, n_samples, n_bins
    )
    n_csr_edges = int(hi_len.sum())
    csr_pairs = np.empty((n_csr_edges, 2), dtype=idx_dtype)
    pos = 0
    for r_lo in range(n_samples):
        elen = int(hi_len[r_lo])
        if elen == 0:
            continue
        e0 = int(hi_indptr[r_lo])
        v = vo[r_lo]
        csr_pairs[pos : pos + elen, 0] = vo[hi_r[e0 : e0 + elen]]
        csr_pairs[pos : pos + elen, 1] = v
        pos += elen

    o_uf_exact, g_uf_exact, p_uf_exact = aggregate_ordered_pairs_uf_njit(
        lr,
        csr_pairs,
        idx_dtype(n_samples),
        idx_dtype(0),
        idx_dtype(1),
        idx_dtype(2),
        flt_dtype(0.0),
    )
    assert np.array_equal(o_sl, o_uf_exact)
    assert np.array_equal(g_sl, g_uf_exact)
    assert np.allclose(p_sl, p_uf_exact, atol=0.0, rtol=0.0)

    # 3. Also verify end-to-end catalogue equivalence under independent
    #    legacy `_make_graph_njit` + deterministic `edges.argsort(kind="mergesort")[::-1]`
    pairs, edges = c._make_graph_njit(lr, kNN)
    op = pairs[edges.argsort(kind="mergesort")[::-1]]
    o_uf, g_uf, p_uf = aggregate_ordered_pairs_uf_njit(
        lr,
        op,
        idx_dtype(n_samples),
        idx_dtype(0),
        idx_dtype(1),
        idx_dtype(2),
        flt_dtype(0.0),
    )
    assert o_uf.dtype == np.dtype(idx_dtype)
    assert g_uf.dtype == np.dtype(idx_dtype)
    assert p_uf.dtype == np.dtype(flt_dtype)
    assert np.all(p_uf >= 0.0) and np.all(p_uf <= 1.0)

    c_sl = AstroLink(P, adaptive=0, S=3.5, workers=4)
    c_sl.logRho, c_sl.ordering, c_sl.groups, c_sl.prominences = lr, o_sl, g_sl, p_sl
    c_sl.compute_significances()
    c_sl.extract_clusters()

    c_uf = AstroLink(P, adaptive=0, S=3.5, workers=4)
    c_uf.logRho, c_uf.ordering, c_uf.groups, c_uf.prominences = lr, o_uf, g_uf, p_uf
    c_uf.compute_significances()
    c_uf.extract_clusters()

    _compare_catalogues(c_uf, c_sl, min_jaccard_thresh=0.99)


@pytest.mark.parametrize(
    "n_samples,flt_dtype,min_jacc",
    [
        # With accurate wide-gap W1 quadrature all ~81 injected ~185-star clusters
        # are recovered; a single tie-broken boundary star is 183/184 = 0.9946
        # (median Jaccard remains 1.000).
        (200_000, np.float64, 0.99),
        (200_000, np.float32, 0.99),
        (1_000_000, np.float32, 0.95),
    ],
)
def test_gaia_like_catalogue_equivalence(n_samples, flt_dtype, min_jacc):
    """Benchmark-scale (200k float64/float32 and 1M float32) end-to-end catalogue
    equivalence test comparing final cluster memberships, hierarchy,
    significances, and logRho between superlevel CSR and legacy ordered-pairs."""
    P, weights = _make_gaia_like_dataset(n_samples, seed=42, dtype=flt_dtype)

    # Run kNN + new fused weighted logRho once (shared input for fair comparison)
    c_new = AstroLink(
        P,
        d_intrinsic=5,
        weights=weights,
        k_den=16,
        adaptive=0,
        S=3.5,
        h_style=1,
        workers=4,
    )
    c_new.transform_data()
    c_new.estimate_density_and_kNN()
    kNN_copy = c_new.kNN.copy()
    lr_copy = c_new.logRho.copy()

    # Check weighted logRho kernel against independent NumPy reference on a slice
    rng = np.random.default_rng(99)
    sqr_d = np.sort(rng.uniform(1e-3, 2.0, size=(512, 16)), axis=1)
    idx_sub = rng.integers(0, n_samples, size=(512, 16), dtype=np.uint32)
    out_fast = np.empty(512, dtype=flt_dtype)
    AstroLink._compute_weighted_logRho_indexed_into_njit(
        sqr_d, idx_sub, weights, 5, out_fast
    )
    w_sub = weights[idx_sub].astype(np.float64)
    core = sqr_d[:, -1]
    ref_lr = np.log((w_sub.sum(axis=1) - (w_sub * sqr_d).sum(axis=1) / core) / core ** (5 / 2))
    lr_tol = 1e-12 if flt_dtype == np.float64 else 1e-5
    assert np.allclose(out_fast, ref_lr.astype(flt_dtype), atol=lr_tol, rtol=lr_tol)

    # Run new superlevel-CSR pipeline
    c_new.aggregate()
    c_new.compute_significances()
    c_new.extract_clusters()

    # Run legacy edge-materialization + argsort + ordered-pairs UF MST pipeline
    c_ref = AstroLink(
        P,
        d_intrinsic=5,
        weights=weights,
        k_den=16,
        adaptive=0,
        S=3.5,
        h_style=1,
        workers=4,
    )
    c_ref.logRho = lr_copy
    pairs, edges = c_ref._make_graph_njit(lr_copy, kNN_copy)
    ordered_pairs = pairs[edges.argsort(kind="mergesort")[::-1]]
    del pairs, edges, kNN_copy
    if flt_dtype == np.float64:
        c_ref.ordering, c_ref.groups, c_ref.prominences = c_ref._aggregate_njit_float64_uint32(
            lr_copy, ordered_pairs
        )
    else:
        c_ref.ordering, c_ref.groups, c_ref.prominences = c_ref._aggregate_njit_float32_uint32(
            lr_copy, ordered_pairs
        )
    del ordered_pairs
    c_ref.compute_significances()
    c_ref.extract_clusters()

    _compare_catalogues(c_ref, c_new, min_jaccard_thresh=min_jacc)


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


def test_wasserstein1_analytic_gradient_matches_fd():
    """Verify single-pass analytic subgradient (including wide-gap subdivision)
    matches central finite differences."""
    from scipy.special import betaln, digamma

    rng = np.random.default_rng(123)
    # Include both dense noise prominences (w <= 1e-3) and a wide signal gap (w > 1e-3)
    prom = np.sort(np.concatenate([rng.beta(2.0, 120.0, size=1500), rng.uniform(0.4, 0.85, size=25)]))
    c = AstroLink(rng.normal(0.0, 1.0, (200, 2)), adaptive=0, workers=2)
    _, model_args, _, _ = c._minimize_init_njit(prom)
    mid, omid, w, q = model_args
    lm, l1m = c._precompute_beta_logs_njit(mid, omid, w)

    h = 1e-7
    for a, b in [(1.5, 80.0), (2.2, 150.0), (3.1, 25.0)]:
        ln = float(betaln(a, b))
        psi_ab = float(digamma(a + b))
        da_n = float(digamma(a)) - psi_ab
        db_n = float(digamma(b)) - psi_ab

        w1_jit, ga_jit, gb_jit = c._wasserstein1_beta_log_and_grad_njit(
            a - 1.0, b - 1.0, ln, da_n, db_n, mid, lm, l1m, w, q
        )
        w1_py, ga_py, gb_py = c._wasserstein1_beta_log_and_grad_njit.py_func(
            a - 1.0, b - 1.0, ln, da_n, db_n, mid, lm, l1m, w, q
        )
        w1_val = c._wasserstein1_beta_log_accurate_njit(
            a - 1.0, b - 1.0, ln, mid, lm, l1m, w, q
        )
        w1_val_py = c._wasserstein1_beta_log_accurate_njit.py_func(
            a - 1.0, b - 1.0, ln, mid, lm, l1m, w, q
        )
        assert np.isclose(w1_jit, w1_py, rtol=1e-12, atol=1e-15)
        assert np.isclose(w1_jit, w1_val, rtol=1e-12, atol=1e-15)
        assert np.isclose(w1_jit, w1_val_py, rtol=1e-12, atol=1e-15)
        assert np.isclose(ga_jit, ga_py, rtol=1e-12, atol=1e-15)
        assert np.isclose(gb_jit, gb_py, rtol=1e-12, atol=1e-15)

        fa = (
            c._wasserstein1_beta_log_accurate_njit(
                a + h - 1.0, b - 1.0, float(betaln(a + h, b)), mid, lm, l1m, w, q
            )
            - c._wasserstein1_beta_log_accurate_njit(
                a - h - 1.0, b - 1.0, float(betaln(a - h, b)), mid, lm, l1m, w, q
            )
        ) / (2.0 * h)
        fb = (
            c._wasserstein1_beta_log_accurate_njit(
                a - 1.0, b + h - 1.0, float(betaln(a, b + h)), mid, lm, l1m, w, q
            )
            - c._wasserstein1_beta_log_accurate_njit(
                a - 1.0, b - h - 1.0, float(betaln(a, b - h)), mid, lm, l1m, w, q
            )
        ) / (2.0 * h)
        assert np.isclose(ga_jit, fa, rtol=1e-4, atol=1e-8)
        assert np.isclose(gb_jit, fb, rtol=1e-4, atol=1e-8)


def test_compute_significances_l1_kink_and_fallback(monkeypatch, capsys):
    """Verify compute_significances converges on a bimodal prominence gap and
    recovers via the Nelder-Mead fallback when L-BFGS-B reports non-convergence."""
    import astrolink.astrolink as al_mod
    from scipy.optimize import OptimizeResult, minimize as scipy_minimize

    rng = np.random.default_rng(77)
    noise_prom = rng.beta(1.8, 150.0, size=1300)
    signal_prom = rng.uniform(0.45, 0.90, size=75)
    prom_col1 = np.concatenate([noise_prom, signal_prom])
    prom = np.column_stack([prom_col1, prom_col1])

    c_direct = AstroLink(rng.normal(0.0, 1.0, (200, 2)), adaptive=0, workers=2)
    c_direct.prominences = prom.copy()
    c_direct.compute_significances()
    out_direct = capsys.readouterr().out
    assert "failed to converge" not in out_direct
    assert np.all(c_direct.pFit >= 1.0)
    assert np.all(np.isfinite(c_direct.pFit))

    # Simulate an L-BFGS-B ABNORMAL_TERMINATION_IN_LNSRCH failure and verify
    # the Nelder-Mead fallback rescues the fit cleanly without reverting to p0.
    calls = {"lbfgs": 0, "nm": 0}

    def fake_minimize(fun, x0, *args, **kwargs):
        method = kwargs.get("method")
        if method == "L-BFGS-B":
            calls["lbfgs"] += 1
            f_val, _ = fun(x0)
            return OptimizeResult(
                x=np.asarray(x0, dtype=np.float64),
                fun=float(f_val),
                success=False,
                status=2,
                message="ABNORMAL_TERMINATION_IN_LNSRCH",
            )
        if method == "Nelder-Mead":
            calls["nm"] += 1
        return scipy_minimize(fun, x0, *args, **kwargs)

    monkeypatch.setattr(al_mod, "minimize", fake_minimize)
    c_fb = AstroLink(rng.normal(0.0, 1.0, (200, 2)), adaptive=0, workers=2)
    c_fb.prominences = prom.copy()
    c_fb.compute_significances()
    out_fb = capsys.readouterr().out
    assert calls["lbfgs"] == 1 and calls["nm"] == 1
    assert "failed to converge" not in out_fb
    assert np.all(c_fb.pFit >= 1.0)
    assert np.allclose(c_fb.pFit, c_direct.pFit, rtol=0.05, atol=0.1)
