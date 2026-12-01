"""High-performance rank-indexed superlevel-set CSR + zero-allocation
Union-Find/linked-list aggregation backend for AstroLink.

Replaces the O(E log E) single-threaded edge materialization/sort/gather and
Numba reflected-list Kruskal MST with:

1. Parallel LSD radix sort on the N vertices by descending `logRho` (O(N),
   multi-threaded, deterministic tie-breaking).
2. Parallel 3-pass lock-free bucketed CSR construction over ALL higher-density
   edges keyed by rank `r_lo`, storing neighbor ranks `r_hi < r_lo` with
   in-bin mutual-kNN deduplication (~33% fewer edges, duplicate-point safe).
   Frees `kNN` and `rank` before the MST sweep starts.
3. Cache-localized, zero-allocation Union-Find (path compression +
   union-by-size) + singly-linked-list MST indexed entirely by density rank
   `r_lo = 0 .. N-1`, with FIFO chronological child lists, dynamic-capacity
   flat group arrays, top-down DFS noise correction (with float32/uint64
   Bug A2 fixed), and parallel rank -> vertex_id mapping for `ordering`.
"""

from __future__ import annotations

import numpy as np
from numba import get_num_threads, njit, prange


# ---------------------------------------------------------------------------
# 1. Parallel LSD radix sort on N vertices (descending by logRho)
# ---------------------------------------------------------------------------

@njit(parallel=True)
def _radix_sort_desc_f32_njit(raw_u32, idx_dtype_arr):
    """Stable parallel 3-pass (11+11+10 bit) LSD radix sort descending for float32."""
    n = raw_u32.size
    idx_dtype = idx_dtype_arr.dtype
    n_threads = get_num_threads()
    n_chunks = min(n_threads, (n + 4095) // 4096)
    if n_chunks < 1:
        n_chunks = 1
    chunk_size = (n + n_chunks - 1) // n_chunks

    keys_a = np.empty(n, dtype=np.uint32)
    keys_b = np.empty(n, dtype=np.uint32)
    idx_a = np.empty(n, dtype=idx_dtype)
    idx_b = np.empty(n, dtype=idx_dtype)

    # Pass 0: bits 0..10 (2048 buckets), transform IEEE-754 float32 -> descending u32
    hist0 = np.zeros((n_chunks, 2048), dtype=np.int64)
    for c in prange(n_chunks):
        start = c * chunk_size
        end = min(start + chunk_size, n)
        for i in range(start, end):
            u = raw_u32[i]
            if (u & np.uint32(0x80000000)) != np.uint32(0):
                k = u
            else:
                k = u ^ np.uint32(0x7FFFFFFF)
            keys_a[i] = k
            hist0[c, k & np.uint32(0x7FF)] += 1

    offsets0 = np.empty((n_chunks, 2048), dtype=np.int64)
    acc = 0
    for b in range(2048):
        for c in range(n_chunks):
            offsets0[c, b] = acc
            acc += hist0[c, b]

    for c in prange(n_chunks):
        start = c * chunk_size
        end = min(start + chunk_size, n)
        local_off = offsets0[c]
        for i in range(start, end):
            k = keys_a[i]
            b = k & np.uint32(0x7FF)
            pos = local_off[b]
            keys_b[pos] = k
            idx_b[pos] = i
            local_off[b] = pos + 1

    # Pass 1: bits 11..21 (2048 buckets)
    hist1 = np.zeros((n_chunks, 2048), dtype=np.int64)
    for c in prange(n_chunks):
        start = c * chunk_size
        end = min(start + chunk_size, n)
        for i in range(start, end):
            hist1[c, (keys_b[i] >> np.uint32(11)) & np.uint32(0x7FF)] += 1

    offsets1 = np.empty((n_chunks, 2048), dtype=np.int64)
    acc = 0
    for b in range(2048):
        for c in range(n_chunks):
            offsets1[c, b] = acc
            acc += hist1[c, b]

    for c in prange(n_chunks):
        start = c * chunk_size
        end = min(start + chunk_size, n)
        local_off = offsets1[c]
        for i in range(start, end):
            k = keys_b[i]
            b = (k >> np.uint32(11)) & np.uint32(0x7FF)
            pos = local_off[b]
            keys_a[pos] = k
            idx_a[pos] = idx_b[i]
            local_off[b] = pos + 1

    # Pass 2: bits 22..31 (1024 buckets) -> write final idx_b
    hist2 = np.zeros((n_chunks, 1024), dtype=np.int64)
    for c in prange(n_chunks):
        start = c * chunk_size
        end = min(start + chunk_size, n)
        for i in range(start, end):
            hist2[c, keys_a[i] >> np.uint32(22)] += 1

    offsets2 = np.empty((n_chunks, 1024), dtype=np.int64)
    acc = 0
    for b in range(1024):
        for c in range(n_chunks):
            offsets2[c, b] = acc
            acc += hist2[c, b]

    for c in prange(n_chunks):
        start = c * chunk_size
        end = min(start + chunk_size, n)
        local_off = offsets2[c]
        for i in range(start, end):
            b = keys_a[i] >> np.uint32(22)
            pos = local_off[b]
            idx_b[pos] = idx_a[i]
            local_off[b] = pos + 1

    return idx_b


@njit(parallel=True)
def _radix_sort_desc_f64_njit(raw_u64, idx_dtype_arr):
    """Stable parallel 6-pass (11*5 + 9 bit) LSD radix sort descending for float64."""
    n = raw_u64.size
    idx_dtype = idx_dtype_arr.dtype
    n_threads = get_num_threads()
    n_chunks = min(n_threads, (n + 4095) // 4096)
    if n_chunks < 1:
        n_chunks = 1
    chunk_size = (n + n_chunks - 1) // n_chunks

    keys_a = np.empty(n, dtype=np.uint64)
    keys_b = np.empty(n, dtype=np.uint64)
    idx_a = np.empty(n, dtype=idx_dtype)
    idx_b = np.empty(n, dtype=idx_dtype)

    hist0 = np.zeros((n_chunks, 2048), dtype=np.int64)
    for c in prange(n_chunks):
        start = c * chunk_size
        end = min(start + chunk_size, n)
        for i in range(start, end):
            u = raw_u64[i]
            if (u & np.uint64(0x8000000000000000)) != np.uint64(0):
                k = u
            else:
                k = u ^ np.uint64(0x7FFFFFFFFFFFFFFF)
            keys_a[i] = k
            hist0[c, k & np.uint64(0x7FF)] += 1

    offsets0 = np.empty((n_chunks, 2048), dtype=np.int64)
    acc = 0
    for b in range(2048):
        for c in range(n_chunks):
            offsets0[c, b] = acc
            acc += hist0[c, b]

    for c in prange(n_chunks):
        start = c * chunk_size
        end = min(start + chunk_size, n)
        local_off = offsets0[c]
        for i in range(start, end):
            k = keys_a[i]
            b = k & np.uint64(0x7FF)
            pos = local_off[b]
            keys_b[pos] = k
            idx_b[pos] = i
            local_off[b] = pos + 1

    for pass_idx in range(1, 5):
        shift = np.uint64(pass_idx * 11)
        src_k = keys_b if (pass_idx & 1) == 1 else keys_a
        src_i = idx_b if (pass_idx & 1) == 1 else idx_a
        dst_k = keys_a if (pass_idx & 1) == 1 else keys_b
        dst_i = idx_a if (pass_idx & 1) == 1 else idx_b

        hist = np.zeros((n_chunks, 2048), dtype=np.int64)
        for c in prange(n_chunks):
            start = c * chunk_size
            end = min(start + chunk_size, n)
            for i in range(start, end):
                hist[c, (src_k[i] >> shift) & np.uint64(0x7FF)] += 1

        offsets = np.empty((n_chunks, 2048), dtype=np.int64)
        acc = 0
        for b in range(2048):
            for c in range(n_chunks):
                offsets[c, b] = acc
                acc += hist[c, b]

        for c in prange(n_chunks):
            start = c * chunk_size
            end = min(start + chunk_size, n)
            local_off = offsets[c]
            for i in range(start, end):
                k = src_k[i]
                b = (k >> shift) & np.uint64(0x7FF)
                pos = local_off[b]
                dst_k[pos] = k
                dst_i[pos] = src_i[i]
                local_off[b] = pos + 1

    hist5 = np.zeros((n_chunks, 512), dtype=np.int64)
    for c in prange(n_chunks):
        start = c * chunk_size
        end = min(start + chunk_size, n)
        for i in range(start, end):
            hist5[c, keys_b[i] >> np.uint64(55)] += 1

    offsets5 = np.empty((n_chunks, 512), dtype=np.int64)
    acc = 0
    for b in range(512):
        for c in range(n_chunks):
            offsets5[c, b] = acc
            acc += hist5[c, b]

    for c in prange(n_chunks):
        start = c * chunk_size
        end = min(start + chunk_size, n)
        local_off = offsets5[c]
        for i in range(start, end):
            b = keys_b[i] >> np.uint64(55)
            pos = local_off[b]
            idx_a[pos] = idx_b[i]
            local_off[b] = pos + 1

    return idx_a


@njit(parallel=True)
def _invert_and_gather_logrho_njit(vert_order, logRho):
    """Compute rank[vert_order[r]] = r and logRho_sorted[r] = logRho[vert_order[r]] in parallel."""
    n = vert_order.size
    rank = np.empty(n, dtype=vert_order.dtype)
    lr_sorted = np.empty(n, dtype=logRho.dtype)
    for r in prange(n):
        v = vert_order[r]
        rank[v] = r
        lr_sorted[r] = logRho[v]
    return rank, lr_sorted


@njit(parallel=True)
def _map_ranks_to_vertices_njit(rank_ordering, vert_order):
    """Map rank-indexed ordering back to original vertex indices in parallel."""
    n = rank_ordering.size
    out = np.empty(n, dtype=vert_order.dtype)
    for i in prange(n):
        out[i] = vert_order[rank_ordering[i]]
    return out


def argsort_vertices_desc(
    logRho: np.ndarray, idx_dtype
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (vert_order, rank, logRho_sorted) sorted by descending logRho."""
    n = logRho.size
    idx_dtype = np.dtype(idx_dtype)
    if n < 16_384:
        vert_order = np.argsort(-logRho, kind="mergesort").astype(idx_dtype, copy=False)
    else:
        dummy = np.empty(0, dtype=idx_dtype)
        arr = np.ascontiguousarray(logRho)
        if arr.dtype == np.float32:
            vert_order = _radix_sort_desc_f32_njit(arr.view(np.uint32), dummy)
        elif arr.dtype == np.float64:
            vert_order = _radix_sort_desc_f64_njit(arr.view(np.uint64), dummy)
        else:
            vert_order = np.argsort(-arr, kind="mergesort").astype(idx_dtype, copy=False)
    rank, lr_sorted = _invert_and_gather_logrho_njit(vert_order, logRho)
    return vert_order, rank, lr_sorted


# ---------------------------------------------------------------------------
# 2. Parallel 3-pass lock-free rank-indexed deduplicated CSR builder
# ---------------------------------------------------------------------------

@njit(parallel=True)
def _scatter_edges_to_bins_njit(kNN, rank, n_bins):
    """Passes 1 & 2: scatter all oriented (r_lo, r_hi) edges (r_hi < r_lo) into coarse bins."""
    n_samples, k_link = kNN.shape
    idx_dtype = kNN.dtype
    n_threads = get_num_threads()
    n_chunks = min(n_threads, (n_samples + 4095) // 4096)
    if n_chunks < 1:
        n_chunks = 1
    chunk_size = (n_samples + n_chunks - 1) // n_chunks
    bin_width = (n_samples + n_bins - 1) // n_bins

    counts = np.zeros((n_chunks, n_bins), dtype=np.int64)
    for c in prange(n_chunks):
        start = c * chunk_size
        end = min(start + chunk_size, n_samples)
        local_cnt = counts[c]
        for i in range(start, end):
            r_i = rank[i]
            for k in range(k_link):
                j = kNN[i, k]
                if j != i:
                    r_j = rank[j]
                    r_lo = r_i if r_i > r_j else r_j
                    local_cnt[r_lo // bin_width] += 1

    write_pos = np.empty((n_chunks, n_bins), dtype=np.int64)
    bin_ptr = np.empty(n_bins + 1, dtype=np.int64)
    acc = 0
    for b in range(n_bins):
        bin_ptr[b] = acc
        for c in range(n_chunks):
            write_pos[c, b] = acc
            acc += counts[c, b]
    bin_ptr[n_bins] = acc
    e_total = acc

    buf_lo = np.empty(e_total, dtype=idx_dtype)
    buf_hi = np.empty(e_total, dtype=idx_dtype)
    for c in prange(n_chunks):
        start = c * chunk_size
        end = min(start + chunk_size, n_samples)
        local_pos = write_pos[c]
        for i in range(start, end):
            r_i = rank[i]
            for k in range(k_link):
                j = kNN[i, k]
                if j != i:
                    r_j = rank[j]
                    if r_i > r_j:
                        r_lo = r_i
                        r_hi = r_j
                    else:
                        r_lo = r_j
                        r_hi = r_i
                    b = r_lo // bin_width
                    pos = local_pos[b]
                    buf_lo[pos] = r_lo
                    buf_hi[pos] = r_hi
                    local_pos[b] = pos + 1

    return buf_lo, buf_hi, bin_ptr, bin_width


@njit(parallel=True)
def _build_dedup_rank_csr_njit(buf_lo, buf_hi, bin_ptr, bin_width, n_samples, n_bins):
    """Pass 3: independent parallel per-bin counting sort + mutual-kNN deduplication."""
    idx_dtype = buf_hi.dtype
    e_total = buf_hi.size
    hi_indptr = np.empty(n_samples, dtype=np.int64)
    hi_len = np.empty(n_samples, dtype=np.uint32)
    hi_r = np.empty(e_total, dtype=idx_dtype)

    for b in prange(n_bins):
        r_start = b * bin_width
        r_end = min(r_start + bin_width, n_samples)
        span = r_end - r_start
        if span <= 0:
            continue
        e_start = bin_ptr[b]
        e_end = bin_ptr[b + 1]

        # Count raw degree per rank in bin
        deg = np.zeros(span, dtype=np.uint32)
        for e in range(e_start, e_end):
            deg[buf_lo[e] - r_start] += np.uint32(1)

        # Prefix sum inside bin
        offsets = np.empty(span + 1, dtype=np.int64)
        rel = np.int64(0)
        for t in range(span):
            offsets[t] = e_start + rel
            cnt_t = np.int64(deg[t])
            deg[t] = np.uint32(0)
            rel += cnt_t
        offsets[span] = e_start + rel

        # Scatter into hi_r
        for e in range(e_start, e_end):
            off = buf_lo[e] - r_start
            pos = offsets[off] + np.int64(deg[off])
            hi_r[pos] = buf_hi[e]
            deg[off] += np.uint32(1)

        # In-place per-bin deduplication & compaction
        write_ptr = e_start
        for t in range(span):
            s0 = offsets[t]
            s1 = offsets[t + 1]
            d = s1 - s0
            row_start = write_ptr
            if d == 0:
                hi_indptr[r_start + t] = row_start
                hi_len[r_start + t] = np.uint32(0)
            elif d == 1:
                hi_r[write_ptr] = hi_r[s0]
                write_ptr += 1
                hi_indptr[r_start + t] = row_start
                hi_len[r_start + t] = np.uint32(1)
            elif d <= 32:
                for p in range(s0, s1):
                    nbr = hi_r[p]
                    is_dup = False
                    for q in range(row_start, write_ptr):
                        if hi_r[q] == nbr:
                            is_dup = True
                            break
                    if not is_dup:
                        hi_r[write_ptr] = nbr
                        write_ptr += 1
                hi_indptr[r_start + t] = row_start
                hi_len[r_start + t] = np.uint32(write_ptr - row_start)
            else:
                # High-degree hub: sort slice then linear deduplicate
                slice_sorted = np.sort(hi_r[s0:s1])
                prev = slice_sorted[0]
                hi_r[write_ptr] = prev
                write_ptr += 1
                for p in range(1, d):
                    cur = slice_sorted[p]
                    if cur != prev:
                        hi_r[write_ptr] = cur
                        write_ptr += 1
                        prev = cur
                hi_indptr[r_start + t] = row_start
                hi_len[r_start + t] = np.uint32(write_ptr - row_start)

    return hi_indptr, hi_len, hi_r


# ---------------------------------------------------------------------------
# 3. Zero-allocation Union-Find + Singly-Linked-List MST & Noise Correction
# ---------------------------------------------------------------------------

@njit(fastmath=True, inline="always")
def _uf_find(parent, x):
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:
        nxt = parent[x]
        parent[x] = root
        x = nxt
    return root


@njit(fastmath=True)
def _grow_group_buffers(
    old_cap,
    new_cap,
    sentinel,
    uf_parent,
    head_node,
    tail_node,
    grp_s0,
    grp_s1,
    grp_sz,
    prom0,
    prom1,
    child_head,
    child_tail,
    child_next,
):
    idx_dtype = uf_parent.dtype
    flt_dtype = prom0.dtype

    n_uf = np.empty(new_cap, dtype=idx_dtype)
    n_head = np.empty(new_cap, dtype=idx_dtype)
    n_tail = np.empty(new_cap, dtype=idx_dtype)
    n_s0 = np.empty(new_cap, dtype=idx_dtype)
    n_s1 = np.empty(new_cap, dtype=idx_dtype)
    n_sz = np.empty(new_cap, dtype=idx_dtype)
    n_p0 = np.empty(new_cap, dtype=flt_dtype)
    n_p1 = np.empty(new_cap, dtype=flt_dtype)
    n_ch = np.empty(new_cap, dtype=idx_dtype)
    n_ct = np.empty(new_cap, dtype=idx_dtype)
    n_cn = np.empty(new_cap, dtype=idx_dtype)

    n_uf[:old_cap] = uf_parent
    n_head[:old_cap] = head_node
    n_tail[:old_cap] = tail_node
    n_s0[:old_cap] = grp_s0
    n_s1[:old_cap] = grp_s1
    n_sz[:old_cap] = grp_sz
    n_p0[:old_cap] = prom0
    n_p1[:old_cap] = prom1
    n_ch[:old_cap] = child_head
    n_ct[:old_cap] = child_tail
    n_cn[:old_cap] = child_next

    for g in range(old_cap, new_cap):
        n_uf[g] = g
        n_ch[g] = sentinel
        n_ct[g] = sentinel
        n_cn[g] = sentinel

    return n_uf, n_head, n_tail, n_s0, n_s1, n_sz, n_p0, n_p1, n_ch, n_ct, n_cn


@njit
def _finalise_hierarchy_njit(
    n_samples,
    count,
    sentinel,
    zero_idx,
    one_idx,
    zero_f,
    node_group,
    next_node,
    uf_parent,
    head_node,
    tail_node,
    grp_s0,
    grp_s1,
    grp_sz,
    prom0,
    prom1,
    child_head,
    child_tail,
    child_next,
):
    """Merge disconnected roots (if any), build ordering, apply DFS noise
    correction, filter size > 2, and reorder groups."""
    idx_dtype = node_group.dtype
    flt_dtype = prom0.dtype
    cap = uf_parent.size

    # Promote any isolated vertices (degree 0) to size-1 groups for safety
    for p in range(n_samples):
        if node_group[p] == sentinel:
            if count == cap:
                new_cap = min(n_samples, cap * 2)
                if new_cap <= cap:
                    new_cap = cap + 1
                (
                    uf_parent, head_node, tail_node,
                    grp_s0, grp_s1, grp_sz,
                    prom0, prom1,
                    child_head, child_tail, child_next,
                ) = _grow_group_buffers(
                    cap, new_cap, sentinel,
                    uf_parent, head_node, tail_node,
                    grp_s0, grp_s1, grp_sz,
                    prom0, prom1,
                    child_head, child_tail, child_next,
                )
                cap = new_cap
            g_new = count
            count += one_idx
            node_group[p] = g_new
            head_node[g_new] = p
            tail_node[g_new] = p
            grp_s0[g_new] = zero_idx
            grp_s1[g_new] = zero_idx
            grp_sz[g_new] = one_idx
            prom0[g_new] = zero_f
            prom1[g_new] = zero_f

    n_created = int(count)

    # Collect active roots (O(n_created) instead of np.unique over N!)
    root_ids = np.empty(n_created, dtype=idx_dtype)
    root_sizes = np.empty(n_created, dtype=np.int64)
    n_roots = 0
    for g in range(n_created):
        if uf_parent[g] == g:
            root_ids[n_roots] = g
            root_sizes[n_roots] = np.int64(grp_sz[g])
            n_roots += 1

    if n_roots == 1:
        id_final = root_ids[0]
    else:
        order_r = np.argsort(root_sizes[:n_roots], kind="mergesort")
        id_final = root_ids[order_r[n_roots - 1]]
        for k in range(n_roots - 2, -1, -1):
            id_leq = root_ids[order_r[k]]
            size_leq = grp_sz[id_leq]
            next_node[tail_node[id_final]] = head_node[id_leq]
            tail_node[id_final] = tail_node[id_leq]
            grp_s0[id_leq] = grp_s1[id_final]
            grp_s1[id_leq] = grp_sz[id_final]
            prom0[id_leq] = prom1[id_final]
            grp_sz[id_final] += size_leq
            if child_head[id_final] == sentinel:
                child_head[id_final] = id_leq
                child_tail[id_final] = id_leq
            else:
                child_next[child_tail[id_final]] = id_leq
                child_tail[id_final] = id_leq

    # Materialize ordering via O(N) linked-list walk
    ordering = np.empty(n_samples, dtype=idx_dtype)
    cur = head_node[id_final]
    pos = 0
    while cur != sentinel:
        ordering[pos] = cur
        cur = next_node[cur]
        pos += 1

    # Top-down DFS noise correction & start-index propagation
    # Fixes Bug A2: always subtracts id_leq's children noise from prom1[id_leq],
    # and guards against float32 rounding underflow below 0.0.
    stack = np.empty(n_created, dtype=idx_dtype)
    sp = 0
    stack[sp] = id_final
    sp += 1
    while sp > 0:
        sp -= 1
        id_leq = stack[sp]
        ch = child_head[id_leq]
        if ch != sentinel:
            start_adjust = grp_s1[id_leq]
            noise = 0.0
            id_geq = 0
            while ch != sentinel:
                grp_s0[ch] += start_adjust
                grp_s1[ch] += start_adjust
                if id_geq > 0:
                    v0 = float(prom0[ch]) - np.sqrt(noise / id_geq)
                    prom0[ch] = zero_f if v0 < 0.0 else v0
                p_ch = float(prom1[ch])
                noise += p_ch * p_ch
                stack[sp] = ch
                sp += 1
                id_geq += 1
                ch = child_next[ch]
            v1 = float(prom1[id_leq]) - np.sqrt(noise / id_geq)
            prom1[id_leq] = zero_f if v1 < 0.0 else v1

    # Filter groups with size > 2, convert to [start_geq, start_leq, end_leq], and reorder
    n_kept = 0
    for g in range(n_created):
        if grp_sz[g] > 2:
            n_kept += 1

    groups_out = np.empty((n_kept, 3), dtype=idx_dtype)
    prom_out = np.empty((n_kept, 2), dtype=flt_dtype)
    k = 0
    for g in range(n_created):
        if grp_sz[g] > 2:
            s1 = grp_s1[g]
            groups_out[k, 0] = grp_s0[g]
            groups_out[k, 1] = s1
            groups_out[k, 2] = s1 + grp_sz[g]
            prom_out[k, 0] = prom0[g]
            prom_out[k, 1] = prom1[g]
            k += 1

    reorder = groups_out[:, 1].argsort()[1:]
    return ordering, groups_out[reorder], prom_out[reorder]


@njit(fastmath=True)
def _aggregate_rank_csr_njit(
    lr_sorted,
    hi_indptr,
    hi_len,
    hi_r,
    sentinel,
    zero_idx,
    one_idx,
    two_idx,
    zero_f,
):
    """Rank-indexed superlevel-set Union-Find + singly-linked-list Kruskal MST.

    All hot-loop accesses (`lr_sorted[r]`, `hi_indptr[r]`, `hi_len[r]`,
    `hi_r[e]`, `node_group[r]`) are sequential or density-rank-localized.
    """
    n_samples = lr_sorted.size
    idx_dtype = hi_r.dtype
    flt_dtype = lr_sorted.dtype

    node_group = np.full(n_samples, sentinel, dtype=idx_dtype)
    next_node = np.full(n_samples, sentinel, dtype=idx_dtype)

    cap = max(1024, n_samples // 16)
    if cap > n_samples:
        cap = n_samples
    uf_parent = np.arange(cap, dtype=idx_dtype)
    head_node = np.empty(cap, dtype=idx_dtype)
    tail_node = np.empty(cap, dtype=idx_dtype)
    grp_s0 = np.empty(cap, dtype=idx_dtype)
    grp_s1 = np.empty(cap, dtype=idx_dtype)
    grp_sz = np.empty(cap, dtype=idx_dtype)
    prom0 = np.empty(cap, dtype=flt_dtype)
    prom1 = np.empty(cap, dtype=flt_dtype)
    child_head = np.full(cap, sentinel, dtype=idx_dtype)
    child_tail = np.full(cap, sentinel, dtype=idx_dtype)
    child_next = np.full(cap, sentinel, dtype=idx_dtype)

    count = zero_idx

    for r_lo in range(n_samples):
        e_len = hi_len[r_lo]
        if e_len == 0:
            continue
        e0 = hi_indptr[r_lo]
        e1 = e0 + np.int64(e_len)
        curr_lr = lr_sorted[r_lo]
        id_1 = sentinel

        for e in range(e0, e1):
            r_hi = hi_r[e]
            g0_raw = node_group[r_hi]
            if g0_raw != sentinel:
                id_0 = _uf_find(uf_parent, g0_raw)
                if id_1 == sentinel:
                    node_group[r_lo] = id_0
                    next_node[tail_node[id_0]] = r_lo
                    tail_node[id_0] = r_lo
                    grp_sz[id_0] += one_idx
                    id_1 = id_0
                elif id_0 != id_1:
                    if grp_sz[id_0] < grp_sz[id_1]:
                        big = id_1
                        sml = id_0
                    else:
                        big = id_0
                        sml = id_1
                    uf_parent[sml] = big
                    next_node[tail_node[big]] = head_node[sml]
                    tail_node[big] = tail_node[sml]

                    grp_s0[sml] = grp_s1[big]
                    grp_s1[sml] = grp_sz[big]
                    grp_sz[big] += grp_sz[sml]

                    p_big = prom1[big]
                    p_sml = prom1[sml]
                    prom0[sml] = p_big - curr_lr
                    if p_sml > p_big:
                        prom1[big] = p_sml
                    prom1[sml] = p_sml - curr_lr

                    if child_head[big] == sentinel:
                        child_head[big] = sml
                        child_tail[big] = sml
                    else:
                        child_next[child_tail[big]] = sml
                        child_tail[big] = sml
                    id_1 = big
            else:
                if id_1 == sentinel:
                    if count == cap:
                        new_cap = min(n_samples, cap * 2)
                        if new_cap <= cap:
                            new_cap = cap + 1
                        (
                            uf_parent, head_node, tail_node,
                            grp_s0, grp_s1, grp_sz,
                            prom0, prom1,
                            child_head, child_tail, child_next,
                        ) = _grow_group_buffers(
                            cap, new_cap, sentinel,
                            uf_parent, head_node, tail_node,
                            grp_s0, grp_s1, grp_sz,
                            prom0, prom1,
                            child_head, child_tail, child_next,
                        )
                        cap = new_cap
                    g_new = count
                    count += one_idx
                    node_group[r_hi] = g_new
                    node_group[r_lo] = g_new
                    head_node[g_new] = r_hi
                    next_node[r_hi] = r_lo
                    tail_node[g_new] = r_lo
                    grp_s0[g_new] = zero_idx
                    grp_s1[g_new] = zero_idx
                    grp_sz[g_new] = two_idx
                    prom0[g_new] = zero_f
                    prom1[g_new] = lr_sorted[r_hi]
                    id_1 = g_new
                else:
                    node_group[r_hi] = id_1
                    next_node[tail_node[id_1]] = r_hi
                    tail_node[id_1] = r_hi
                    grp_sz[id_1] += one_idx
                    lr_u = lr_sorted[r_hi]
                    if lr_u > prom1[id_1]:
                        prom1[id_1] = lr_u

    return _finalise_hierarchy_njit(
        n_samples,
        count,
        sentinel,
        zero_idx,
        one_idx,
        zero_f,
        node_group,
        next_node,
        uf_parent,
        head_node,
        tail_node,
        grp_s0,
        grp_s1,
        grp_sz,
        prom0,
        prom1,
        child_head,
        child_tail,
        child_next,
    )


@njit(fastmath=True)
def aggregate_ordered_pairs_uf_njit(
    logRho,
    ordered_pairs,
    sentinel,
    zero_idx,
    one_idx,
    two_idx,
    zero_f,
):
    """Drop-in zero-allocation Union-Find + linked-list MST for pre-sorted
    `ordered_pairs` (bit-identical ordering/groups/prominences to upstream
    float64_uint32)."""
    n_samples = logRho.size
    idx_dtype = ordered_pairs.dtype
    flt_dtype = logRho.dtype

    node_group = np.full(n_samples, sentinel, dtype=idx_dtype)
    next_node = np.full(n_samples, sentinel, dtype=idx_dtype)

    cap = max(1024, n_samples // 16)
    if cap > n_samples:
        cap = n_samples
    uf_parent = np.arange(cap, dtype=idx_dtype)
    head_node = np.empty(cap, dtype=idx_dtype)
    tail_node = np.empty(cap, dtype=idx_dtype)
    grp_s0 = np.empty(cap, dtype=idx_dtype)
    grp_s1 = np.empty(cap, dtype=idx_dtype)
    grp_sz = np.empty(cap, dtype=idx_dtype)
    prom0 = np.empty(cap, dtype=flt_dtype)
    prom1 = np.empty(cap, dtype=flt_dtype)
    child_head = np.full(cap, sentinel, dtype=idx_dtype)
    child_tail = np.full(cap, sentinel, dtype=idx_dtype)
    child_next = np.full(cap, sentinel, dtype=idx_dtype)

    count = zero_idx
    n_edges = ordered_pairs.shape[0]

    for e in range(n_edges):
        p0 = ordered_pairs[e, 0]
        p1 = ordered_pairs[e, 1]
        g0_raw = node_group[p0]
        g1_raw = node_group[p1]
        id_0 = _uf_find(uf_parent, g0_raw) if g0_raw != sentinel else sentinel
        id_1 = _uf_find(uf_parent, g1_raw) if g1_raw != sentinel else sentinel

        if id_0 != sentinel:
            if id_0 == id_1:
                continue
            elif id_1 == sentinel:
                node_group[p1] = id_0
                next_node[tail_node[id_0]] = p1
                tail_node[id_0] = p1
                grp_sz[id_0] += one_idx
            else:
                if grp_sz[id_0] < grp_sz[id_1]:
                    big = id_1
                    sml = id_0
                else:
                    big = id_0
                    sml = id_1
                uf_parent[sml] = big
                next_node[tail_node[big]] = head_node[sml]
                tail_node[big] = tail_node[sml]

                curr_lr = logRho[p1]
                grp_s0[sml] = grp_s1[big]
                grp_s1[sml] = grp_sz[big]
                grp_sz[big] += grp_sz[sml]

                p_big = prom1[big]
                p_sml = prom1[sml]
                prom0[sml] = p_big - curr_lr
                if p_sml > p_big:
                    prom1[big] = p_sml
                prom1[sml] = p_sml - curr_lr

                if child_head[big] == sentinel:
                    child_head[big] = sml
                    child_tail[big] = sml
                else:
                    child_next[child_tail[big]] = sml
                    child_tail[big] = sml
        elif id_1 == sentinel:
            if count == cap:
                new_cap = min(n_samples, cap * 2)
                if new_cap <= cap:
                    new_cap = cap + 1
                (
                    uf_parent, head_node, tail_node,
                    grp_s0, grp_s1, grp_sz,
                    prom0, prom1,
                    child_head, child_tail, child_next,
                ) = _grow_group_buffers(
                    cap, new_cap, sentinel,
                    uf_parent, head_node, tail_node,
                    grp_s0, grp_s1, grp_sz,
                    prom0, prom1,
                    child_head, child_tail, child_next,
                )
                cap = new_cap
            g_new = count
            count += one_idx
            node_group[p0] = g_new
            node_group[p1] = g_new
            head_node[g_new] = p0
            next_node[p0] = p1
            tail_node[g_new] = p1
            grp_s0[g_new] = zero_idx
            grp_s1[g_new] = zero_idx
            grp_sz[g_new] = two_idx
            prom0[g_new] = zero_f
            prom1[g_new] = logRho[p0]
        else:
            node_group[p0] = id_1
            next_node[tail_node[id_1]] = p0
            tail_node[id_1] = p0
            grp_sz[id_1] += one_idx
            lr_p0 = logRho[p0]
            if lr_p0 > prom1[id_1]:
                prom1[id_1] = lr_p0

    return _finalise_hierarchy_njit(
        n_samples,
        count,
        sentinel,
        zero_idx,
        one_idx,
        zero_f,
        node_group,
        next_node,
        uf_parent,
        head_node,
        tail_node,
        grp_s0,
        grp_s1,
        grp_sz,
        prom0,
        prom1,
        child_head,
        child_tail,
        child_next,
    )


def aggregate_superlevel_from_knn(
    logRho: np.ndarray,
    kNN: np.ndarray,
    release_knn_cb=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run full rank-indexed superlevel-set CSR + Union-Find/linked-list MST.

    If `release_knn_cb` is provided, it is invoked right after Pass 2 so the
    caller can drop its reference to `kNN` before Pass 3 allocates the CSR.
    """
    n_samples = logRho.size
    idx_dtype = kNN.dtype
    flt_dtype = logRho.dtype

    vert_order, rank, lr_sorted = argsort_vertices_desc(logRho, idx_dtype)
    n_bins = 1024 if n_samples >= 10_000_000 else min(256, max(1, n_samples))
    buf_lo, buf_hi, bin_ptr, bin_width = _scatter_edges_to_bins_njit(kNN, rank, n_bins)
    del rank, kNN
    if release_knn_cb is not None:
        release_knn_cb()

    hi_indptr, hi_len, hi_r = _build_dedup_rank_csr_njit(
        buf_lo, buf_hi, bin_ptr, bin_width, n_samples, n_bins
    )
    del buf_lo, buf_hi, bin_ptr

    sentinel = idx_dtype.type(n_samples)
    zero_idx = idx_dtype.type(0)
    one_idx = idx_dtype.type(1)
    two_idx = idx_dtype.type(2)
    zero_f = flt_dtype.type(0.0)

    rank_ordering, groups, prominences = _aggregate_rank_csr_njit(
        lr_sorted,
        hi_indptr,
        hi_len,
        hi_r,
        sentinel,
        zero_idx,
        one_idx,
        two_idx,
        zero_f,
    )
    del lr_sorted, hi_indptr, hi_len, hi_r

    ordering = _map_ranks_to_vertices_njit(rank_ordering, vert_order)
    return ordering, groups, prominences
