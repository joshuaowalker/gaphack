"""Global-gap gapHACk computed from counts of each distinct distance.

``GapOptimizedClustering`` scores a candidate merge by rebuilding the sorted lists of every
within-cluster and every between-cluster distance, so the cost of one run grows steeply with
the number of sequences. When distances take few distinct values (whole mismatch counts over
one normalization length do), the same percentiles can be read from how often each value
occurs. ``HistogramGapClustering`` does that. It makes the same merges in the same order as
``GapOptimizedClustering`` and returns the same result; only the route to each number differs.
"""

from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .core import GapCalculator, GapOptimizedClustering

# With more distinct distances than this the count tables are not worth building
MAX_DISTINCT_DISTANCES = 4096
# Candidate merges scored in one pass: this many table cells (candidates x distinct distances)
_CELLS_PER_PASS = 4_000_000


class _SortedCounts:
    """Reads like the sorted list of the distances whose running counts are ``cumulative``."""

    def __init__(self, values: np.ndarray, cumulative: np.ndarray):
        self.values, self.cumulative = values, cumulative

    def __len__(self) -> int:
        return int(self.cumulative[-1])

    def __getitem__(self, k: int):
        return self.values[np.searchsorted(self.cumulative, k, side="right")]


def _percentiles(values: np.ndarray, cumulative: np.ndarray, fraction: float) -> np.ndarray:
    """The distance ``fraction`` of the way through each row's sorted distances.

    ``cumulative[r, b]`` counts row r's distances that are at most ``values[b]``. The position
    and the linear interpolation are those of ``core._percentile_from_sorted``, operation for
    operation, so the results are the same floats. A row with no distances gives NaN.
    """
    total = cumulative[:, -1]
    index = (total - 1) * fraction
    lower = np.floor(index)
    part = index - lower
    lower = lower.astype(np.int64)
    upper = np.minimum(lower + 1, total - 1)
    last = len(values) - 1
    at_lower = values[np.minimum((cumulative <= lower[:, None]).sum(axis=1), last)]
    at_upper = values[np.minimum((cumulative <= upper[:, None]).sum(axis=1), last)]
    result = at_lower + part * (at_upper - at_lower)
    result[total == 0] = np.nan
    return result


class _DistanceCounts:
    """The clusters of one run, described by counts of each distinct distance.

    Clusters are held in the order of gapHACk's cluster list: a merge removes its two clusters
    and appends their union. ``link[i, j]`` with i < j is the percentile linkage between the
    clusters at positions i and j (inf elsewhere, and for a pair with no scored distance).
    """

    @classmethod
    def build(cls, matrix, percentile: float, max_lump: float) -> Optional["_DistanceCounts"]:
        """Counts for ``matrix``, or None if it should be clustered from sorted lists instead."""
        matrix = np.asarray(matrix)
        if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or len(matrix) < 2
                or matrix.dtype != np.float64):
            return None
        scored = ~np.isnan(matrix)
        if not np.isfinite(matrix[scored]).all() or not np.array_equal(matrix, matrix.T, equal_nan=True):
            return None
        values, codes = np.unique(matrix[scored], return_inverse=True)
        if not 0 < len(values) <= MAX_DISTINCT_DISTANCES:
            return None
        return cls(matrix, scored, values, codes, percentile, max_lump)

    def __init__(self, matrix: np.ndarray, scored: np.ndarray, values: np.ndarray,
                 codes: np.ndarray, percentile: float, max_lump: float):
        n = len(matrix)
        self.values = values
        self.bins = len(values)
        # codes[a, b]: which distinct value the distance between sequences a and b is; the
        # extra last code marks a pair that cannot be scored
        self.codes = np.full((n, n), self.bins, dtype=np.int64)
        self.codes[scored] = codes.ravel()
        self.fraction = percentile / 100.0
        self.max_lump = max_lump
        self.members: List[np.ndarray] = [np.array([i], dtype=np.int64) for i in range(n)]
        self.position = np.arange(n, dtype=np.int64)    # of each sequence's cluster in the list
        link = np.where(scored, matrix, np.inf)
        link[np.tril_indices(n)] = np.inf
        self.link = link
        # Filled when the gap phase starts
        self.gap_phase = False
        self.within: Optional[np.ndarray] = None     # running counts of within-cluster distances
        self.between: Optional[np.ndarray] = None    # running counts of between-cluster distances
        self.row_of: Optional[np.ndarray] = None     # [i, j] -> row of `rows` for a mergeable pair
        self.rows = np.zeros((0, self.bins), dtype=np.int32)
        self.free: List[int] = []

    # --- shared by both phases ---------------------------------------------------------

    def _counts_against_all(self, rows: np.ndarray) -> np.ndarray:
        """counts[k, b]: distances with value b between sequences ``rows`` and the cluster at
        position k."""
        width = self.bins + 1
        clusters = len(self.members)
        flat = (self.position[None, :] * width + self.codes[rows]).ravel()
        return np.bincount(flat, minlength=clusters * width).reshape(clusters, width)[:, :self.bins]

    def closest_pair(self) -> Tuple[float, int, int]:
        """The first pair, in list order, with the smallest linkage: (linkage, i, j)."""
        i, j = divmod(int(np.argmin(self.link)), len(self.members))
        distance = float(self.link[i, j])
        if distance == float("inf"):
            return distance, -1, -1
        return distance, i, j

    def merge(self, i: int, j: int) -> None:
        """Replace the clusters at positions i and j by their union, appended to the list."""
        low, high = (i, j) if i < j else (j, i)
        clusters = len(self.members)
        keep = np.ones(clusters, dtype=bool)
        keep[[low, high]] = False
        if self.gap_phase:
            if self.row_of[low, high] < 0:
                raise ValueError("merge of a pair beyond max_lump during the gap phase")
            joined = self.rows[self.row_of[low, high]]
            self.within = self.within + joined
            self.between = self.between - joined
            released = np.concatenate([self.row_of[low], self.row_of[:, low],
                                       self.row_of[high], self.row_of[:, high]])
            self.free.extend(np.unique(released[released >= 0]).tolist())

        merged = np.concatenate([self.members[low], self.members[high]])
        del self.members[high], self.members[low]
        self.members.append(merged)
        self.position -= (self.position > low).astype(np.int64) + (self.position > high)
        self.position[merged] = clusters - 2

        running = np.cumsum(self._counts_against_all(merged)[:-1], axis=1)
        linkage = _percentiles(self.values, running, self.fraction)
        linkage[np.isnan(linkage)] = np.inf
        link = np.full((clusters - 1, clusters - 1), np.inf)
        link[:-1, :-1] = self.link[keep][:, keep]
        link[:-1, -1] = linkage
        self.link = link
        if self.gap_phase:
            row_of = np.full((clusters - 1, clusters - 1), -1, dtype=np.int64)
            row_of[:-1, :-1] = self.row_of[keep][:, keep]
            mergeable = np.flatnonzero(linkage <= self.max_lump)
            row_of[mergeable, -1] = self._keep_rows(running[mergeable])
            self.row_of = row_of

    # --- gap phase ---------------------------------------------------------------------

    def _keep_rows(self, running: np.ndarray) -> np.ndarray:
        """Store running counts for mergeable pairs; returns their rows in ``self.rows``."""
        need = len(running)
        if len(self.free) < need:
            size = len(self.rows)
            extra = max(need - len(self.free), size, 64)
            self.rows = np.concatenate([self.rows, np.zeros((extra, self.bins), dtype=np.int32)])
            self.free.extend(range(size, size + extra))
        taken = np.array(self.free[len(self.free) - need:], dtype=np.int64)
        del self.free[len(self.free) - need:]
        self.rows[taken] = running
        return taken

    def start_gap_phase(self) -> None:
        """Count within-cluster and between-cluster distances, and keep the counts between
        every pair of clusters close enough to merge."""
        if self.gap_phase:
            return
        clusters = len(self.members)
        a, b = np.triu_indices(len(self.codes), 1)
        codes = self.codes[a, b]
        together = self.position[a] == self.position[b]
        self.within = np.cumsum(np.bincount(codes[together], minlength=self.bins + 1)[:self.bins])
        self.between = np.cumsum(np.bincount(codes[~together], minlength=self.bins + 1)[:self.bins])
        self.row_of = np.full((clusters, clusters), -1, dtype=np.int64)
        for i in range(clusters - 1):
            mergeable = i + 1 + np.flatnonzero(self.link[i, i + 1:] <= self.max_lump)
            if len(mergeable):
                running = np.cumsum(self._counts_against_all(self.members[i])[mergeable], axis=1)
                self.row_of[i, mergeable] = self._keep_rows(running)
        self.gap_phase = True

    def sorted_distances(self) -> Tuple[_SortedCounts, _SortedCounts]:
        """The within-cluster and the between-cluster distances of the current clusters."""
        self.start_gap_phase()
        return _SortedCounts(self.values, self.within), _SortedCounts(self.values, self.between)

    def best_gap_merge(self, epsilon: float) -> Tuple[float, int, int, float]:
        """The merge ``GapOptimizedClustering`` would pick: (gap after it, i, j, its linkage).

        Candidates are the pairs within max_lump, in list order. The winner has the largest
        gap; with ``epsilon`` > 0, gaps in the same epsilon-wide bucket tie and the smaller
        linkage wins. The first candidate wins any remaining tie.
        """
        self.start_gap_phase()
        clusters = len(self.members)
        candidates = np.flatnonzero(np.triu(self.link <= self.max_lump, 1))
        if not len(candidates):
            return float("-inf"), -1, -1, -1.0
        linkage = self.link.ravel()[candidates]
        rows = self.row_of.ravel()[candidates]
        gaps = np.empty(len(candidates))
        step = max(1, _CELLS_PER_PASS // self.bins)
        for start in range(0, len(candidates), step):
            joined = self.rows[rows[start:start + step]]
            gaps[start:start + step] = (
                _percentiles(self.values, self.between - joined, 1.0 - self.fraction)
                - _percentiles(self.values, self.within + joined, self.fraction))
        gaps[np.isnan(gaps)] = 0.0     # no within-cluster or no between-cluster distances
        if epsilon > 0:
            bucket = np.floor(gaps / epsilon)
            top = np.flatnonzero(bucket == bucket.max())
            best = int(top[np.argmin(linkage[top])])
        else:
            best = int(np.argmax(gaps))
        i, j = divmod(int(candidates[best]), clusters)
        return float(gaps[best]), i, j, float(linkage[best])


class _CountedGapCalculator(GapCalculator):
    """A GapCalculator that reads a clustering's distances from the run's counts."""

    def __init__(self, target_percentile: int, counts: _DistanceCounts):
        super().__init__(target_percentile)
        self.counts = counts

    def calculate_gap_for_clustering(self, clusters, cache) -> Dict:
        return self.gap_metrics_from_sorted(*self.counts.sorted_distances())


class HistogramGapClustering(GapOptimizedClustering):
    """``GapOptimizedClustering`` with the global gap computed from distance counts.

    Results are identical. The counts are used when gap_method is 'global' and the matrix is
    a symmetric float64 matrix of finite distances (NaN = not scored) with at most
    ``MAX_DISTINCT_DISTANCES`` distinct values; any other run goes through the parent class
    unchanged. A run on counts needs no worker processes and starts none.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._counts: Optional[_DistanceCounts] = None

    def cluster(self, distance_matrix: np.ndarray,
                normalization_length: Optional[int] = None,
                sequences: Optional[List[str]] = None) -> Tuple[List[List[int]], List[int], Dict]:
        if sequences is not None and (self.count_identical_once or self.content_order):
            if len(sequences) != len(distance_matrix):
                raise ValueError(f"{len(sequences)} sequences for a {len(distance_matrix)}-row matrix")
            return self._cluster_by_content(distance_matrix, normalization_length, sequences)
        self._counts = None
        if self.gap_method == 'global':
            self._counts = _DistanceCounts.build(distance_matrix, self.target_percentile, self.max_lump)
        if self._counts is None:
            return super().cluster(distance_matrix, normalization_length)
        single_process = self.single_process
        self.single_process = True
        try:
            return super().cluster(distance_matrix, normalization_length)
        finally:
            self.single_process, self._counts = single_process, None

    def _find_next_merge_candidate(self, clusters: List[Set[int]], distance_matrix: np.ndarray,
                                   percentile: float = 95.0) -> Tuple[float, int, int]:
        if self._counts is None:
            return super()._find_next_merge_candidate(clusters, distance_matrix, percentile)
        return self._counts.closest_pair()

    def _perform_cluster_merge(self, clusters: List[Set[int]], merge_i: int, merge_j: int) -> List[Set[int]]:
        if self._counts is not None:
            self._counts.merge(merge_i, merge_j)
        return super()._perform_cluster_merge(clusters, merge_i, merge_j)

    def _make_gap_calculator(self):
        if self._counts is None:
            return super()._make_gap_calculator()
        return _CountedGapCalculator(self.target_percentile, self._counts)

    def _find_best_gap_merge(self, clusters: List[Set[int]], pbar, cache, gap_calculator,
                             executor, num_threads: int) -> Tuple[float, int, int, float]:
        if self._counts is None:
            return super()._find_best_gap_merge(clusters, pbar, cache, gap_calculator, executor, num_threads)
        if pbar:
            pbar.update(len(clusters) * (len(clusters) - 1) // 2)
        return self._counts.best_gap_merge(self._resolved_tie_break_epsilon)
