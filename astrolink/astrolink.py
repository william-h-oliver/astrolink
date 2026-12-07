"""
AstroLink: A general-purpose algorithm for finding astrophysically-relevant
clusters from point-cloud data.

Author: William H. Oliver <william.hardie.oliver@gmail.com>
License: MIT
"""

# Standard libraries
import os
import time

# Third-party libraries
from numba import get_num_threads, njit, prange, set_num_threads
import numpy as np
from pykdtree.kdtree import KDTree
from scipy.optimize import minimize
from scipy.special import beta as beta_fun, betaln, digamma
from scipy.stats import norm, beta
from psutil import virtual_memory

from .fast_aggregate import (
    aggregate_ordered_pairs_uf_njit,
    aggregate_superlevel_from_knn,
)


class AstroLink:
    """A class to represent the AstroLink clustering algorithm.

    AstroLink, the algorithmic successor of CluSTAR-ND and Halo-OPTICS, finds
    clusters from point-cloud data that are statistical outliers from the
    stochastic clumps within the input data. In addition to this, clusters are
    defined as contiguous groupings of points with local density greater than
    some bounding iso-density contour.

    Given a point-cloud data set, AstroLink;
    * (optionally) transforms the data so that each feature has unit variance,
    * estimates the local-density of each point,
    * aggregates points into an ordered list while keeping track of groups,
    * calculates the prominence (a measure of clusteredness) for each group,
    * fits a descriptive model to the prominence distribution, and
    * labels outliers (from this distribution) as clusters.

    Parameters
    ----------
    P : `numpy.ndarray` of shape (n_samples, d_features)
        A feature array of the point-cloud data set from which AstroLink finds
        clusters.
    d_intrinsic : `int`, default = None
        The intrinsic dimensionality of the input data. If `d_intrinsic` is set
        to None, then AstroLink assumes that the data has the same
        dimensionality as the number of features in `P`.
    weights : `numpy.ndarray` of shape (n_samples,), default = None
        The weights of each point in the input data. If `weights` is set to
        None, then all points are given equal weight. Otherwise, the weights
        must be a 1D numpy array with the same length as the number of samples
        in `P`.
    k_den : `int`, default = 20
        The number of nearest neighbours used to estimate the local density of
        each point.
    adaptive : `int`, default = 1
        A flag that determines the behaviour of the input data transformation.
        If `adaptive` is set to 0, then AstroLink does not transform the
        data. If `adaptive` is set to 1, then AstroLink rescales each feature so
        that is has unit variance.
    S : `float` or `str`, default = 'auto'
        The lower significance threshold of any clusters found, i.e clusters are
        `S`-sigma outliers from the stochastic clumps within the input data.
        If `S` is set to a float, then this value is used directly. If `S`
        is set to 'auto', then a data-driven value of `S` is used.
    k_link : `int` or `str`, default = 'auto'
        The number of nearest neighbours used to aggregate points. If `k_link`
        is set to an int, this value is used directly. If `k_link` is set to
        'auto', then a data-driven value of `k_link` is used.
    h_style : `int`, default = 1
        A flag that determines the behaviour of the cluster hierarchy. If
        `h_style` is set to 0, then the resultant hierarchy is styled
        similarly to SubFind and EnLink. If `h_style` is set to 1, then
        additional clusters are incorporated into the cluster hierarchy.
    workers : `int`, default = 8
        The number of processors used in parallelised computations. If `workers`
        is set to -1, then AstroLink will use all processors available.
        Otherwise, `workers` must be a value between 1 and N_cpu.
    verbose : `int`, default = 0
        The verbosity of the AstroLink class. If `verbose` is set to 0, then
        AstroLink will not report any of its activity. Increasing `verbose` will
        make AstroLink report more of its activity.
    working_memory : `float` or `int`, default = None
        The amount of working memory (in bytes) to use for computations. If
        `working_memory` is set to None, then this will be set to half of the
        available memory.

    Attributes
    ----------
    logRho : `numpy.ndarray` of shape (n_samples,)
        The normalised log-scaled local densities of each point, such that
        `logRho[i]` corresponds to the data point `P[i]`.
    ordering : `numpy.ndarray` of shape (n_samples,)
        The ordered list of points, such that `P[ordering[i]]` is the point that
        belongs in the `i`-th position in the ordered list. The ordered-density
        plot, which can used to visualise clustering structure, can be created
        by plotting `y = logRho[ordering]` vs `x = range(n_samples)`.
    clusters : `numpy.ndarray` of shape (n_clusters, 2)
        The start and end positions of each cluster as it appears in the ordered
        list, such that `ordering[clusters[i, 0]:clusters[i, 1]]` gives an array
        of the indices of the points within cluster `i`.
    ids : `numpy.ndarray` of shape (n_clusters,)
        The id strings of the clusters, such that `ids[i]` corresponds to
        cluster `i`. These id strings have a hierarchical structure to their
        notation; the cluster with id '1', is the parent of the cluster with id
        '1-1', which is the sibling of the cluster with id '1-2', which is the
        parent of the cluster with id '1-2-1' (and so on...).
    significances : `numpy.ndarray` of shape (n_clusters,)
        The statistical significance of each cluster, such that
        `significance[i]` corresponds to cluster `i`. These values equivalent to
        'how many sigma' outliers the clusters are from the noise within the
        input data.
    groups : `numpy.ndarray` of shape (n_groups, 3)
        Similar to `clusters`, however `groups` contains the start and end
        positions of all pairs of larger and smaller groups that were merged
        together during the aggregation process. Here `groups[:, 0]` and
        `groups[:, 1]` correspond to the start and end positions of the larger
        groups, while `groups[:, 1]` and `groups[:, 2]` correspond to the start
        and end positions of the smaller groups. `groups` can be used to
        visualise the aggregation merge tree.
    prominences : `numpy.ndarray` of shape (n_groups, 2)
        The prominence values of each group in `groups`, such that
        `prominences[i]` contains the prominence values of both groups stored in
        `groups[i]`.
    groups_sigs : `numpy.ndarray` of shape (n_groups, 2)
        The statistical significance of each group, such that `groups_sigs[i]`
        contains the statistical significance values of both groups stored in
        `groups[i]`.
    pFit : `numpy.ndarray` of shape (2,)
        The shape parameters, `[a, b]`, of the Beta distribution model that fits
        the `prominences`.
    """

    def __init__(self, P, d_intrinsic = None, weights = None, k_den = 20, adaptive = 1, S = 'auto', k_link = 'auto', h_style = 1, workers = 8, verbose = 0, working_memory = None):
        # Input Data
        check_P = isinstance(P, np.ndarray) and len(P.shape) == 2
        assert check_P, "Input data 'P' needs to be a 2D numpy array!"
        self.P = P
        self.n_samples, self.d_features = self.P.shape

        # Intrinsic Dimensionality
        check_d_intrinsic = d_intrinsic is None or (isinstance(d_intrinsic, int) and 1 <= d_intrinsic <= self.d_features)
        assert check_d_intrinsic, "Parameter 'd_intrinsic' must be None or an integer between 1 and the number of features in 'P'!"
        self.d_intrinsic = d_intrinsic if d_intrinsic is not None else self.d_features

        # Weights
        check_weights = weights is None or (isinstance(weights, np.ndarray) and len(weights.shape) == 1 and weights.size == self.n_samples)
        assert check_weights, "Parameter 'weights' must be None or a 1D numpy array with the same length as the number of samples in 'P'!"
        self.weights = weights

        # Parameters
        check_k_den = int(k_den) == k_den and k_den <= self.n_samples
        assert check_k_den, "Parameter 'k_den' must be an integer less than P.shape[0]!"
        self.k_den = int(k_den)

        check_adaptive = adaptive in [0, 1]
        assert check_adaptive, "Parameter 'adaptive' must be set as either '0' or '1'!"
        self.adaptive = adaptive

        check_S = S == 'auto' or S <= 38.44939448087599
        assert check_S, "Parameter 'S' must be set to 'auto' or be less than or equal to 38.44939448087599 due to the limiting precision of the (inverse) survival functions from scipy.stats!"
        self.S = S

        check_k_link = k_link == 'auto' or 1 < k_link <= self.k_den
        assert check_k_link, "Parameter 'k_link' needs to be an integer satisfying 1 < k_link <= k_den or 'auto'!"
        if k_link == 'auto':
            k_auto = max(int(np.ceil(11.97*self.d_intrinsic**(-2.23) - 22.97*self.k_den**(-0.57) + 10.03)), 7) # Fitted params [ 11.97420072  -2.22754059 -22.96660813  -0.56948651   9.03446908]
            self.k_link = min(k_auto, self.k_den)
        else:
            self.k_link = int(k_link)

        check_h_style = h_style in [0, 1]
        assert check_h_style, "Parameter 'h_style' must be set as either '0' or '1'!"
        self.h_style = h_style

        check_workers = 1 <= workers or workers == -1
        assert check_workers, "Parameter 'workers' must be set as either '-1' or needs to be an integer that is >= 1 (values > N_cpu will be set to N_cpu)"
        n_cpu = os.cpu_count() or 1
        n_workers = n_cpu if workers == -1 else min(int(workers), n_cpu)
        os.environ["OMP_NUM_THREADS"] = f"{n_workers}"
        set_num_threads(n_workers)
        self.workers = workers

        self.verbose = verbose

        check_working_memory = working_memory is None or (isinstance(working_memory, (int, float)) and working_memory > 0)
        assert check_working_memory, "Parameter 'working_memory' must be None or a positive number!"
        self.working_memory = working_memory

    def _printFunction(self, message, returnLine = True, urgent = False):
        if self.verbose or urgent:
            if returnLine: print(f"AstroLink: {message}\r", end = '')
            else: print(f"AstroLink: {message}")

    def run(self):
        """Runs the AstroLink algorithm and produces a hierarchy of clusters
        from the input data.

        This method runs `transform_data()`, `estimate_density_and_kNN()`,
        `aggregate()`, `compute_significances()`, `extract_clusters()`.
        """

        self._printFunction(f"Started             | {time.strftime('%Y-%m-%d %H:%M:%S')}", returnLine = False)
        begin = time.perf_counter()

        # Transform the data
        self.transform_data()

        # Compute densities and nearest neighbours
        self.estimate_density_and_kNN()

        # Order points, find groups, compute prominences
        self.aggregate()

        # Fit model to subgroup prominences and find group significance
        self.compute_significances()

        # Find clusters and hierarchy
        self.extract_clusters()

        self._totalTime = time.perf_counter() - begin
        if self.verbose > 1:
            self._printFunction(f"Transformation time | {100*self._transformTime/self._totalTime:.2f}%    ", returnLine = False)
            self._printFunction(f"kNN query time      | {100*self._logRhoTime/self._totalTime:.2f}%       ", returnLine = False)
            self._printFunction(f"Aggregation time    | {100*self._aggregateTime/self._totalTime:.2f}%    ", returnLine = False)
            self._printFunction(f"Regression time     | {100*self._regrTime/self._totalTime:.2f}%         ", returnLine = False)
            self._printFunction(f"Rejection time      | {100*self._rejTime/self._totalTime:.2f}%          ", returnLine = False)
        self._printFunction(f"Completed           | {time.strftime('%Y-%m-%d %H:%M:%S')}       ", returnLine = False)

    def transform_data(self):
        """Transforms the input data according to the parameter `adaptive`.

        If `adaptive` is set to 0, then the data is not transformed. However, if
        `adaptive` is set to 1 (default), then each feature of the data is
        rescaled so that it has unit variance.

        This method generates the `P_transform` attribute.
        """

        start = time.perf_counter()
        if self.adaptive:
            if self.verbose > 1: self._printFunction('Transforming data...      ')
            if self.d_features > 1:
                self.P_transform = self._rescale_njit(self.P)
            else:
                std = float(self.P.std(dtype = np.float64))
                self.P_transform = self.P / std if std > 0.0 else self.P.copy()
        else:
            self.P_transform = self.P
        self._transformTime = time.perf_counter() - start

    @staticmethod
    @njit(fastmath = True, parallel = True)
    def _rescale_njit(P):
        n_samples, d_features = P.shape
        # Parallel row-major float64 mean & variance (avoids float32 cancellation
        # and scales across all threads instead of only d_features threads)
        means = np.zeros(d_features, dtype = np.float64)
        for j in range(d_features):
            s = 0.0
            for i in prange(n_samples):
                s += float(P[i, j])
            means[j] = s / n_samples

        inv_stds = np.ones(d_features, dtype = np.float64)
        for j in range(d_features):
            m = means[j]
            ss = 0.0
            for i in prange(n_samples):
                diff = float(P[i, j]) - m
                ss += diff * diff
            std = np.sqrt(ss / n_samples)
            if std > 0.0:
                inv_stds[j] = 1.0 / std

        P_transform = np.empty_like(P)
        for i in prange(n_samples):
            for j in range(d_features):
                P_transform[i, j] = P[i, j] * inv_stds[j]
        return P_transform

    def estimate_density_and_kNN(self):
        """Estimates the normalised log-scaled local density of each point from
        its `k_den` nearest neighbours and then keeps only the `k_link` nearest
        neighbours of each point.

        Uses a KD-Tree to find the `k_den` nearest neighbours of every point in
        the input data and then uses these neighbours to estimate the local
        density of each point using an Epanechnikov kernel + Balloon estimator.
        The local densities are then log-scaled and normalised between 0 and 1.

        This method requires the `P_transform` attribute to have already been
        created, via the `transform_data()` method or otherwise.

        This method generates the `logRho` and `kNN` attributes.

        This method deletes the `P_transform` attribute.
        """

        if self.verbose > 1: self._printFunction('Computing densities...    ')
        start = time.perf_counter()

        # Empty arrays for logRho and kNN and build kd-tree
        self.logRho = np.empty_like(self.P_transform, shape = (self.n_samples,))
        intType = np.uint32 if self.n_samples < 2**32 - 1 else np.uint64
        self.kNN = np.empty((self.n_samples, self.k_link), dtype = intType)
        nbrs = KDTree(self.P_transform)

        # Chunking for memory efficiency
        if self.working_memory is None: working_memory = 0.5 * virtual_memory().available # in bytes
        else: working_memory = self.working_memory
        chunk_n_rows = max(min(int(working_memory // (16*self.k_den)), self.n_samples), 1)

        # Estimate densities and find kNN in a memory efficient way using batches
        for start_idx in range(0, self.n_samples, chunk_n_rows):
            end_idx = min(start_idx + chunk_n_rows, self.n_samples)

            # k-nearest neighbours query
            sqr_distances, indices = nbrs.query(self.P_transform[start_idx:end_idx], k = self.k_den, sqr_dists = True)

            # Compute logRho for this slice (parallel, zero temporary 2D allocations)
            if self.weights is None:
                self._compute_logRho_into_njit(sqr_distances, self.k_den, self.d_intrinsic, self.logRho[start_idx:end_idx])
            else:
                self._compute_weighted_logRho_indexed_into_njit(
                    sqr_distances, indices, self.weights, self.d_intrinsic, self.logRho[start_idx:end_idx]
                )

            # Keep only the k_link nearest neighbours
            self.kNN[start_idx:end_idx] = indices[:, :self.k_link]
        del self.P_transform

        # Normalise logRho in-place (parallel, zero extra N-element allocation)
        self._normalise_inplace_njit(self.logRho)
        self._logRhoTime = time.perf_counter() - start

    @staticmethod
    @njit(fastmath = True, parallel = True)
    def _compute_logRho_into_njit(sqr_distances, k_den, d_intrinsic, out):
        n = sqr_distances.shape[0]
        half_d = 0.5 * d_intrinsic
        k_f = float(k_den)
        for i in prange(n):
            core = float(sqr_distances[i, k_den - 1])
            s = 0.0
            for j in range(k_den):
                s += float(sqr_distances[i, j])
            out[i] = np.log(k_f - s / core) - half_d * np.log(core)

    @staticmethod
    @njit(fastmath = True, parallel = True)
    def _compute_logRho_njit(sqr_distances, k_den, d_intrinsic):
        n = sqr_distances.shape[0]
        out = np.empty(n, dtype = np.float64)
        half_d = 0.5 * d_intrinsic
        k_f = float(k_den)
        for i in prange(n):
            core = float(sqr_distances[i, k_den - 1])
            s = 0.0
            for j in range(k_den):
                s += float(sqr_distances[i, j])
            out[i] = np.log(k_f - s / core) - half_d * np.log(core)
        return out

    @staticmethod
    @njit(fastmath = True, parallel = True)
    def _compute_weighted_logRho_indexed_into_njit(sqr_distances, indices, weights, d_intrinsic, out):
        n, k_den = sqr_distances.shape
        half_d = 0.5 * d_intrinsic
        for i in prange(n):
            core = float(sqr_distances[i, k_den - 1])
            w_sum = 0.0
            wd_sum = 0.0
            for j in range(k_den):
                w = float(weights[indices[i, j]])
                w_sum += w
                wd_sum += w * float(sqr_distances[i, j])
            out[i] = np.log(w_sum - wd_sum / core) - half_d * np.log(core)

    @staticmethod
    @njit(fastmath = True, parallel = True)
    def _compute_weighted_logRho_njit(sqr_distances, weights, d_intrinsic):
        n, k_den = sqr_distances.shape
        out = np.empty(n, dtype = np.float64)
        half_d = 0.5 * d_intrinsic
        for i in prange(n):
            core = float(sqr_distances[i, k_den - 1])
            w_sum = 0.0
            wd_sum = 0.0
            for j in range(k_den):
                w = float(weights[i, j])
                w_sum += w
                wd_sum += w * float(sqr_distances[i, j])
            out[i] = np.log(w_sum - wd_sum / core) - half_d * np.log(core)
        return out

    @staticmethod
    @njit(fastmath = True, parallel = True)
    def _normalise_inplace_njit(x):
        n = x.size
        n_chunks = min(get_num_threads(), (n + 4095) // 4096)
        if n_chunks < 1:
            n_chunks = 1
        chunk_size = (n + n_chunks - 1) // n_chunks
        cmin = np.empty(n_chunks, dtype = x.dtype)
        cmax = np.empty(n_chunks, dtype = x.dtype)
        for c in prange(n_chunks):
            start = c * chunk_size
            end = min(start + chunk_size, n)
            lo = x[start]
            hi = lo
            for i in range(start + 1, end):
                xi = x[i]
                if xi < lo:
                    lo = xi
                elif xi > hi:
                    hi = xi
            cmin[c] = lo
            cmax[c] = hi
        minVal = cmin[0]
        maxVal = cmax[0]
        for c in range(1, n_chunks):
            if cmin[c] < minVal:
                minVal = cmin[c]
            if cmax[c] > maxVal:
                maxVal = cmax[c]
        rng = float(maxVal) - float(minVal)
        inv_range = 1.0 / rng if rng > 0.0 else 0.0
        min_f = float(minVal)
        for i in prange(n):
            v = (float(x[i]) - min_f) * inv_range
            if v < 0.0:
                v = 0.0
            elif v > 1.0:
                v = 1.0
            x[i] = v

    @staticmethod
    @njit(fastmath = True, parallel = True)
    def _normalise_njit(x):
        out = x.copy()
        n = out.size
        n_chunks = min(get_num_threads(), (n + 4095) // 4096)
        if n_chunks < 1:
            n_chunks = 1
        chunk_size = (n + n_chunks - 1) // n_chunks
        cmin = np.empty(n_chunks, dtype = out.dtype)
        cmax = np.empty(n_chunks, dtype = out.dtype)
        for c in prange(n_chunks):
            start = c * chunk_size
            end = min(start + chunk_size, n)
            lo = out[start]
            hi = lo
            for i in range(start + 1, end):
                xi = out[i]
                if xi < lo:
                    lo = xi
                elif xi > hi:
                    hi = xi
            cmin[c] = lo
            cmax[c] = hi
        minVal = cmin[0]
        maxVal = cmax[0]
        for c in range(1, n_chunks):
            if cmin[c] < minVal:
                minVal = cmin[c]
            if cmax[c] > maxVal:
                maxVal = cmax[c]
        rng = float(maxVal) - float(minVal)
        inv_range = 1.0 / rng if rng > 0.0 else 0.0
        min_f = float(minVal)
        for i in prange(n):
            v = (float(out[i]) - min_f) * inv_range
            if v < 0.0:
                v = 0.0
            elif v > 1.0:
                v = 1.0
            out[i] = v
        return out

    def aggregate(self):
        """Aggregates the data points together to form the ordered list whilst
        keeping track of groups.

        Sorts vertices by descending `logRho` via parallel LSD radix sort,
        constructs a rank-indexed deduplicated CSR of higher-density edges in
        parallel, and aggregates points via zero-allocation Union-Find +
        singly-linked-list Kruskal MST while tracking group prominences.

        This method requires the `logRho` and 'kNN' attributes to have already
        been created, via the `estimate_density_and_kNN` method or otherwise.

        This method generates the `ordering`, `groups`, `prominences`
        attributes.

        This method deletes the `kNN` attribute.
        """

        if self.verbose > 1: self._printFunction('Aggregating points...        ')
        start = time.perf_counter()

        kNN = self.kNN
        def _release_knn():
            if hasattr(self, 'kNN'):
                del self.kNN

        self.ordering, self.groups, self.prominences = aggregate_superlevel_from_knn(
            self.logRho, kNN, release_knn_cb = _release_knn
        )
        del kNN
        _release_knn()
        self._aggregateTime = time.perf_counter() - start

    @staticmethod
    @njit(fastmath = True, parallel = True)
    def _make_graph_njit(logRho, kNN):
        """Legacy helper retained for backwards compatibility (fixed for duplicate points)."""
        n_samples, k_link = kNN.shape
        graphShape = n_samples*(k_link - 1)
        edges = np.empty(graphShape, dtype = logRho.dtype)
        pairs = np.empty((graphShape, 2), dtype = kNN.dtype)

        for id_i in prange(n_samples):
            lr_i = logRho[id_i]
            base = id_i*(k_link - 1)
            written = 0
            for k in range(k_link):
                id_j = kNN[id_i, k]
                if id_i != id_j and written < (k_link - 1):
                    pos = base + written
                    lr_j = logRho[id_j]
                    if lr_i >= lr_j:
                        edges[pos] = lr_j
                        pairs[pos, 0] = id_i
                        pairs[pos, 1] = id_j
                    else:
                        edges[pos] = lr_i
                        pairs[pos, 0] = id_j
                        pairs[pos, 1] = id_i
                    written += 1

        return pairs, edges

    @staticmethod
    @njit(fastmath = True)
    def _aggregate_njit_float32_uint32(logRho, ordered_pairs):
        return aggregate_ordered_pairs_uf_njit(
            logRho, ordered_pairs,
            np.uint32(logRho.size), np.uint32(0), np.uint32(1), np.uint32(2), np.float32(0.0)
        )

    @staticmethod
    @njit(fastmath = True)
    def _aggregate_njit_float64_uint32(logRho, ordered_pairs):
        return aggregate_ordered_pairs_uf_njit(
            logRho, ordered_pairs,
            np.uint32(logRho.size), np.uint32(0), np.uint32(1), np.uint32(2), np.float64(0.0)
        )

    @staticmethod
    @njit(fastmath = True)
    def _aggregate_njit_float32_uint64(logRho, ordered_pairs):
        return aggregate_ordered_pairs_uf_njit(
            logRho, ordered_pairs,
            np.uint64(logRho.size), np.uint64(0), np.uint64(1), np.uint64(2), np.float32(0.0)
        )

    @staticmethod
    @njit(fastmath = True)
    def _aggregate_njit_float64_uint64(logRho, ordered_pairs):
        return aggregate_ordered_pairs_uf_njit(
            logRho, ordered_pairs,
            np.uint64(logRho.size), np.uint64(0), np.uint64(1), np.uint64(2), np.float64(0.0)
        )

    def compute_significances(self):
        """Computes statistical significances for all groups by fitting a
        descriptive model to their prominences.

        Fits the prominence model (a Beta distribution) by minimising the
        Wasserstein-1 distance between the numerical and empirical cdfs. The
        noise model (with model-fitted parameters) is then used alongside the
        standard normal distribution to transform prominence values into
        statistical significance values.

        The method requires the `prominences` attribute to have already been
        created, via the `aggregate` method or otherwise.

        This method generates the `groups_sigs` and `pFit` attributes.
        """

        if self.verbose > 1: self._printFunction('Finding significances...  ')
        start = time.perf_counter()

        # Setup for model fitting
        self.pFit, modelArgs, modelBounds, tol = self._minimize_init_njit(self.prominences[:, 1])
        midPoints, oneMinusMidPoints, widths, quantiles = modelArgs
        log_mid, log_1m_mid = self._precompute_beta_logs_njit(midPoints, oneMinusMidPoints, widths)

        # Fit model in linearly scaled coordinates u = p / scale so a (O(1)) and
        # b (O(10-300)) have comparable Hessian conditioning, using exact
        # single-pass analytic subgradients, adaptive subdivision for wide
        # prominence gaps (preventing midpoint Riemann-sum under-integration),
        # and a derivative-free Nelder-Mead fallback if L-BFGS-B aborts its
        # line search at an L1 kink.
        p0 = np.asarray(self.pFit, dtype = np.float64)
        scale = np.maximum(p0, 1.0)
        u0 = p0 / scale
        u_bounds = (
            (modelBounds[0][0] / scale[0], modelBounds[0][1]),
            (modelBounds[1][0] / scale[1], modelBounds[1][1]),
        )

        def _val_and_grad_u(u):
            a = float(u[0] * scale[0])
            b = float(u[1] * scale[1])
            log_norm = float(betaln(a, b))
            psi_ab = float(digamma(a + b))
            d_a_norm = float(digamma(a)) - psi_ab
            d_b_norm = float(digamma(b)) - psi_ab
            w1, da, db = self._wasserstein1_beta_log_and_grad_njit(
                a - 1.0, b - 1.0, log_norm, d_a_norm, d_b_norm,
                midPoints, log_mid, log_1m_mid, widths, quantiles,
            )
            return w1, np.array([da * scale[0], db * scale[1]], dtype = np.float64)

        def _val_only_u(u):
            a = float(u[0] * scale[0])
            b = float(u[1] * scale[1])
            return self._wasserstein1_beta_log_accurate_njit(
                a - 1.0, b - 1.0, float(betaln(a, b)),
                midPoints, log_mid, log_1m_mid, widths, quantiles,
            )

        f0 = _val_only_u(u0)
        sol = minimize(
            _val_and_grad_u,
            u0,
            method = 'L-BFGS-B',
            jac = True,
            bounds = u_bounds,
            options = {'ftol': min(tol * 1e-3, 1e-12), 'gtol': tol},
        )
        if np.all(np.isfinite(sol.x)) and sol.fun <= f0:
            best_u = sol.x
            best_f = float(sol.fun)
        else:
            best_u = u0
            best_f = float(f0)

        converged = bool(sol.success)
        if not converged:
            simplex = np.vstack((
                best_u,
                best_u + np.array([max(0.05 * best_u[0], 0.05), 0.0]),
                best_u + np.array([0.0, max(0.05 * best_u[1], 0.05)]),
            ))
            sol_nm = minimize(
                _val_only_u,
                best_u,
                method = 'Nelder-Mead',
                bounds = u_bounds,
                options = {
                    'initial_simplex': simplex,
                    'xatol': 1e-6,
                    'fatol': min(tol * 1e-2, 1e-10),
                    'maxiter': 500,
                },
            )
            if np.all(np.isfinite(sol_nm.x)) and sol_nm.fun <= best_f:
                best_u = sol_nm.x
                best_f = float(sol_nm.fun)
            converged = bool(sol_nm.success)

        if converged or best_f < f0:
            self.pFit = np.maximum(best_u * scale, np.array([modelBounds[0][0], modelBounds[1][0]], dtype = np.float64))
        if not converged:
            self._printFunction('[Warning] Prominence model fitting failed to converge!', returnLine = False, urgent = True)
        del modelArgs, modelBounds, tol, log_mid, log_1m_mid

        # Calculate statistical significance values
        self.groups_sigs = norm.isf(beta.sf(self.prominences, self.pFit[0], self.pFit[1]))

        self._regrTime = time.perf_counter() - start

    @staticmethod
    @njit(fastmath = True)
    def _minimize_init_njit(prominences):
        # Sort prominences to help with calculations
        prominence_sorted = np.sort(prominences)

        # Initial guess for Beta model parameters
        iqr = prominence_sorted[3*prominences.size//4] - prominence_sorted[prominences.size//4]
        binwidth = 2*iqr*prominences.size**(-1/3) # Freedman-Diaconis rule
        mu, var = prominence_sorted.mean(), prominence_sorted.var()
        term1 = 1 - mu
        term2 = mu*term1/var - 1 if var > 0 else 1.0
        a1, b1 = mu*term2, term1*term2
        if binwidth > 0:
            bins = np.maximum((prominence_sorted//binwidth).astype(np.int64), 0)
            mode = binwidth*(np.bincount(bins).argmax() + 0.5)
            denom = term1*mode - (1 - mode)*mu
            if denom != 0:
                a2 = (2*mode - 1)*mu/denom
                b2 = a2*term1/mu
            else:
                a2, b2 = a1, b1
        else:
            a2, b2 = a1, b1
        modelParams = np.array([max(0.5*(a1 + a2), 1.0), max(0.5*(b1 + b2), 1.0)])

        # Precalculate terms for Wasserstein-1 distance with model
        midPoints = np.concatenate((np.zeros(1), prominence_sorted))
        widths = midPoints[1:] - midPoints[:-1]
        midPoints = (midPoints[1:] + midPoints[:-1])/2
        oneMinusMidPoints = 1 - midPoints
        halfInterval = 1/(2*prominences.size)
        quantiles = np.linspace(halfInterval, 1 - halfInterval, prominences.size)
        modelArgs = [midPoints, oneMinusMidPoints, widths, quantiles]

        # Bounds for Beta model parameters
        modelBounds = [(1, np.inf), (1, np.inf)]

        # Tolerance for minimisation
        tol = 10**(-np.ceil(np.log10(prominences.size)) - 3)

        return modelParams, modelArgs, modelBounds, tol

    @staticmethod
    @njit(parallel = True)
    def _precompute_beta_logs_njit(midPoints, oneMinusMidPoints, widths):
        n = midPoints.size
        log_mid = np.empty(n, dtype = np.float64)
        log_1m_mid = np.empty(n, dtype = np.float64)
        for i in prange(n):
            if widths[i] > 0.0:
                log_mid[i] = np.log(midPoints[i])
                log_1m_mid[i] = np.log(oneMinusMidPoints[i])
            else:
                log_mid[i] = 0.0
                log_1m_mid[i] = 0.0
        return log_mid, log_1m_mid

    def _wasserstein1_beta_log(self, p, log_mid, log_1m_mid, widths, quantiles):
        return self._wasserstein1_beta_log_njit(
            p[0] - 1.0, p[1] - 1.0, float(betaln(p[0], p[1])), log_mid, log_1m_mid, widths, quantiles
        )

    @staticmethod
    @njit()
    def _wasserstein1_beta_log_njit(am1, bm1, log_norm, log_mid, log_1m_mid, widths, quantiles):
        cdf = 0.0
        w1 = 0.0
        n = widths.size
        for i in range(n):
            w = widths[i]
            if w > 0.0:
                pdf_i = np.exp(am1 * log_mid[i] + bm1 * log_1m_mid[i] - log_norm)
                cdf += pdf_i * w
                diff = cdf - quantiles[i]
                w1 += (-diff if diff < 0.0 else diff) * w
        return w1

    @staticmethod
    @njit()
    def _wasserstein1_beta_log_accurate_njit(
        am1, bm1, log_norm, midPoints, log_mid, log_1m_mid, widths, quantiles
    ):
        cdf = 0.0
        w1 = 0.0
        n = widths.size
        h_max = 1e-3
        for i in range(n):
            w = widths[i]
            if w > 0.0:
                if w <= h_max:
                    pdf_w = np.exp(am1 * log_mid[i] + bm1 * log_1m_mid[i] - log_norm) * w
                    cdf += pdf_w
                    diff = cdf - quantiles[i]
                    w1 += (-diff if diff < 0.0 else diff) * w
                else:
                    n_sub = int(np.ceil(w / h_max))
                    dw = w / n_sub
                    left = midPoints[i] - 0.5 * w
                    qi = quantiles[i]
                    for s in range(n_sub):
                        m = left + (s + 0.5) * dw
                        lm = np.log(m)
                        l1m = np.log(1.0 - m)
                        pdf_dw = np.exp(am1 * lm + bm1 * l1m - log_norm) * dw
                        cdf += pdf_dw
                        diff = cdf - qi
                        w1 += (-diff if diff < 0.0 else diff) * dw
        return w1

    @staticmethod
    @njit()
    def _wasserstein1_beta_log_and_grad_njit(
        am1, bm1, log_norm, d_a_norm, d_b_norm, midPoints, log_mid, log_1m_mid, widths, quantiles
    ):
        cdf = 0.0
        dcdf_da = 0.0
        dcdf_db = 0.0
        w1 = 0.0
        dw1_da = 0.0
        dw1_db = 0.0
        n = widths.size
        h_max = 1e-3
        for i in range(n):
            w = widths[i]
            if w > 0.0:
                if w <= h_max:
                    lm = log_mid[i]
                    l1m = log_1m_mid[i]
                    pdf_w = np.exp(am1 * lm + bm1 * l1m - log_norm) * w
                    cdf += pdf_w
                    dcdf_da += pdf_w * (lm - d_a_norm)
                    dcdf_db += pdf_w * (l1m - d_b_norm)
                    diff = cdf - quantiles[i]
                    if diff > 0.0:
                        w1 += diff * w
                        dw1_da += w * dcdf_da
                        dw1_db += w * dcdf_db
                    elif diff < 0.0:
                        w1 -= diff * w
                        dw1_da -= w * dcdf_da
                        dw1_db -= w * dcdf_db
                else:
                    n_sub = int(np.ceil(w / h_max))
                    dw = w / n_sub
                    left = midPoints[i] - 0.5 * w
                    qi = quantiles[i]
                    for s in range(n_sub):
                        m = left + (s + 0.5) * dw
                        lm = np.log(m)
                        l1m = np.log(1.0 - m)
                        pdf_dw = np.exp(am1 * lm + bm1 * l1m - log_norm) * dw
                        cdf += pdf_dw
                        dcdf_da += pdf_dw * (lm - d_a_norm)
                        dcdf_db += pdf_dw * (l1m - d_b_norm)
                        diff = cdf - qi
                        if diff > 0.0:
                            w1 += diff * dw
                            dw1_da += dw * dcdf_da
                            dw1_db += dw * dcdf_db
                        elif diff < 0.0:
                            w1 -= diff * dw
                            dw1_da -= dw * dcdf_da
                            dw1_db -= dw * dcdf_db
        return w1, dw1_da, dw1_db

    def _wasserstein1_beta(self, p, midPoints, oneMinusMidPoints, widths, quantiles):
        return self._wasserstein1_beta_njit(p, midPoints, oneMinusMidPoints, widths, quantiles, beta_fun(p[0], p[1]))

    @staticmethod
    @njit()
    def _wasserstein1_beta_njit(p, midPoints, oneMinusMidPoints, widths, quantiles, norm_constant):
        am1 = p[0] - 1.0
        bm1 = p[1] - 1.0
        inv_norm = 1.0 / norm_constant
        cdf = 0.0
        w1 = 0.0
        for i in range(widths.size):
            w = widths[i]
            if w > 0.0:
                pdf_i = (midPoints[i] ** am1) * (oneMinusMidPoints[i] ** bm1) * inv_norm
                cdf += pdf_i * w
                diff = cdf - quantiles[i]
                w1 += (-diff if diff < 0.0 else diff) * w
        return w1

    def extract_clusters(self):
        """Classifies groups that have significance of at least `S` as clusters
        and forms the hierarchy according to the parameter `h_style`.

        First classifies any groups that are statistical outliers. Then if
        `h_style` is set to 1, finds the corresponding groups that are also
        statistical outliers. For each of these that are the smallest out of
        those that share the same starting position within the ordered list,
        classify them too as clusters. The input data is always classified as
        the root cluster in addition to these overdensities. Finally, generate
        the array of id strings for the clusters.

        This method requires the `groups` attribute to have already been
        created, via the `aggregate()` method or otherwise. It also requires the
        `groups_sigs` and `pFit` attributes to have already been created, via
        the `compute_significance` method or otherwise.

        This method generates the 'clusters', `ids`, and `significances`
        attributes.
        """

        if self.verbose > 1: self._printFunction('Finding clusters...       ')
        start = time.perf_counter()

        # Classify clusters as groups that are significant outliers
        if self.S == 'auto': self.S = norm.isf(1 - 0.5**(1/self.prominences.shape[0]))
        sl = self.groups_sigs[:, 1] >= self.S
        self.clusters = self.groups[sl, 1:]
        self.significances = self.groups_sigs[sl, 1]

        # Optional hierarchy correction
        if self.h_style == 1:
            # Retrieve complementary groups whose corresponding subgroup is
            # significantly clustered and who is itself significantly clustered
            sl = np.logical_and(sl, self.groups_sigs[:, 0] >= self.S)
            significances_geq = self.groups_sigs[sl, 0]
            clusters_geq = self.groups[sl, :2]

            # Keep only those complementary groups that are the smallest in their cascade (O(C log C))
            if clusters_geq.shape[0] > 0:
                _, first_idx = np.unique(clusters_geq[:, 0], return_index = True)
                sl = np.zeros(clusters_geq.shape[0], dtype = np.bool_)
                sl[first_idx] = True
            else:
                sl = np.zeros(0, dtype = np.bool_)

            # Merge the hierarchy and clean arrays
            self.clusters = np.vstack((self.clusters, clusters_geq[sl]))
            self.significances = np.concatenate((self.significances, significances_geq[sl]))
            reorder = np.lexsort((np.arange(self.clusters.shape[0]), self.n_samples - self.clusters[:, 1], self.clusters[:, 0]))
            self.clusters = self.clusters[reorder]
            self.significances = self.significances[reorder]

        # Add on root-level cluster (preserving index dtype for N >= 2**32)
        self.significances = np.concatenate((np.array([np.inf]), self.significances))
        self.clusters = np.vstack((np.array([[0, self.n_samples]], dtype = self.clusters.dtype), self.clusters))
        self.ids = ['1']

        # Label clusters according to their hierarchy
        currentParents = [0]
        children = np.zeros(self.clusters.shape[0], dtype = np.uint32)
        for i, clst in enumerate(self.clusters[1:]):
            # Search through hierarchy to find parent cluster
            while clst[0] >= self.clusters[currentParents[-1]][1]:
                currentParents.pop(-1)
            parent = currentParents[-1]
            currentParents.append(i + 1)

            # Assign cluster id to child cluster of parent
            children[parent] += 1
            self.ids.append(f"{self.ids[parent]}-{children[parent]}")
        self.ids = np.array(self.ids)

        self._rejTime = time.perf_counter() - start
