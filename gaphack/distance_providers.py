"""Distance providers for gapHACk clustering: context-free pairwise distances (the default
of every tool), distances read from one SPOA alignment, and precomputed matrices."""

import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Set, Tuple, Optional
import numpy as np
from .utils import MSAAlignmentError, MSADistanceResult

logger = logging.getLogger(__name__)


class DistanceProvider(ABC):
    """Abstract base class for distance providers."""

    @abstractmethod
    def get_distance(self, seq_idx1: int, seq_idx2: int) -> float:
        """Get distance between two sequences by index."""
        pass

    @abstractmethod
    def get_distances_from_sequence(self, seq_idx: int, target_indices: Set[int]) -> Dict[int, float]:
        """Get distances from one sequence to a set of target sequences."""
        pass

    @abstractmethod
    def ensure_distances_computed(self, seq_indices: Set[int]) -> None:
        """Ensure all pairwise distances within a set are computed."""
        pass


class MSACachedDistanceProvider(DistanceProvider):
    """Distance provider that caches MSA and computes distances on-demand.

    This provider runs SPOA once to create a multiple sequence alignment,
    then computes pairwise distances on-demand from the shared alignment space.
    Raises MSAAlignmentError if SPOA fails.
    """

    def __init__(self, sequences: List[str], headers: Optional[List[str]] = None,
                 hp_normalize_min_length: int = 6):
        """Initialize with sequences and create MSA.

        Args:
            sequences: List of DNA sequences
            headers: List of sequence headers (for debugging)
            hp_normalize_min_length: Minimum homopolymer run length for normalization.
                Runs shorter than this are counted as edits. Default 1 normalizes all.

        Raises:
            MSAAlignmentError: If SPOA fails to create alignment
        """
        from .utils import (run_spoa_msa, replace_terminal_gaps, trim_alignment_by_coverage,
                            spoa_failure_reasons)
        import numpy as np

        if not sequences:
            raise MSAAlignmentError("Cannot create MSA distance provider with empty sequence list")

        self.sequences = sequences
        self.headers = headers if headers is not None else [f"seq_{i}" for i in range(len(sequences))]
        self.n = len(sequences)
        self.hp_normalize_min_length = hp_normalize_min_length
        self._distance_cache: Dict[Tuple[int, int], MSADistanceResult] = {}

        # Compute median sequence length for distance normalization
        sequence_lengths = [len(seq) for seq in sequences]
        self.normalization_length = int(np.median(sequence_lengths))
        logger.debug(
            f"MSA normalization length (median): {self.normalization_length}bp "
            f"(range: {min(sequence_lengths)}-{max(sequence_lengths)}bp, n={self.n})"
        )

        # Run SPOA once and cache aligned sequences
        logger.debug(f"Creating MSA for {self.n} sequences using SPOA")
        aligned = run_spoa_msa(sequences)

        if aligned is None:
            # SPOA failed - raise exception
            raise MSAAlignmentError(
                f"SPOA failed to create multiple sequence alignment for {self.n} sequences: "
                f"{spoa_failure_reasons()}."
            )

        # SPOA succeeded - use MSA-based scoring
        self.aligned_sequences = replace_terminal_gaps(aligned)
        self.aligned_sequences = trim_alignment_by_coverage(self.aligned_sequences)
        logger.debug(f"MSA created successfully, alignment length: {len(self.aligned_sequences[0])}")

    def get_distance_detailed(self, idx1: int, idx2: int) -> MSADistanceResult:
        """Get detailed distance result between two sequences using cached MSA.

        Returns:
            MSADistanceResult with both normalized and pairwise distances
        """
        from .utils import compute_msa_distance_detailed

        if idx1 == idx2:
            return MSADistanceResult(
                distance_normalized=0.0,
                distance_pairwise=0.0,
                mismatches=0,
                pairwise_overlap=len(self.sequences[idx1]),
                is_valid=True
            )

        # Check cache
        cache_key = (min(idx1, idx2), max(idx1, idx2))
        if cache_key in self._distance_cache:
            return self._distance_cache[cache_key]

        result = compute_msa_distance_detailed(
            self.aligned_sequences[idx1],
            self.aligned_sequences[idx2],
            original_len1=len(self.sequences[idx1]),
            original_len2=len(self.sequences[idx2]),
            normalization_length=self.normalization_length,
            hp_normalize_min_length=self.hp_normalize_min_length
        )

        # Cache and return
        self._distance_cache[cache_key] = result
        return result

    def get_distance(self, idx1: int, idx2: int) -> float:
        """Get normalized distance between two sequences using cached MSA.

        This is the distance used by the clustering algorithm.
        """
        result = self.get_distance_detailed(idx1, idx2)
        return result.distance_normalized if result.is_valid else np.nan

    def get_pairwise_distance(self, idx1: int, idx2: int) -> float:
        """Get pairwise distance between two sequences.

        This distance uses the actual pairwise overlap as the denominator,
        making it more comparable to BLAST identity values.
        """
        result = self.get_distance_detailed(idx1, idx2)
        return result.distance_pairwise if result.is_valid else np.nan

    def get_distances_from_sequence(self, idx: int, targets: Set[int]) -> Dict[int, float]:
        """Get distances from one sequence to multiple targets."""
        return {target_idx: self.get_distance(idx, target_idx)
                for target_idx in targets}

    def ensure_distances_computed(self, indices: Set[int]) -> None:
        """No-op for MSA provider - all distances available from MSA."""
        pass

    def build_distance_matrix(self) -> np.ndarray:
        """Build full distance matrix from cached MSA."""
        matrix = np.zeros((self.n, self.n))
        for i in range(self.n):
            for j in range(i + 1, self.n):
                dist = self.get_distance(i, j)
                matrix[i, j] = dist
                matrix[j, i] = dist
        return matrix

    def get_cache_stats(self) -> Dict[str, int]:
        """Get statistics about the distance cache."""
        theoretical_max = (self.n * (self.n - 1)) // 2
        return {
            'cached_distances': len(self._distance_cache),
            'theoretical_max': theoretical_max,
            'n_sequences': self.n
        }


class PairwiseDistanceProvider(DistanceProvider):
    """Context-free distances, computed on demand: every pair is aligned on its own.

    A pair's distance is the one gaphack-refine uses by default (``refine_distances.score_pair``:
    an affine-gap pairwise alignment with free end gaps, adjusted mismatches / the median length
    of all the sequences given). It does not depend on which other sequences are in the set, nor
    on their order, and needs no external program.

    By default pairs are aligned in this process, one at a time, the first time they are asked
    for, so the provider starts no worker processes and is safe inside a library call or a web
    request. It costs a few milliseconds per pair of full ITS sequences. Identical sequences
    share their results.

    With ``num_threads`` it aligns on worker processes instead, a whole row at a time: the
    first time a sequence is asked for as one side of a pair, its distances to every other
    sequence are computed together. That suits target mode, where every member of the growing
    cluster is compared with all the rest. Call ``close()`` when done. For all pairs of a set,
    ``calculate_distance_matrix`` with ``num_threads`` is the direct way.
    """

    def __init__(self, sequences: List[str], headers: Optional[List[str]] = None,
                 hp_normalize_min_length: int = 6, num_threads: Optional[int] = 0):
        """Initialize with sequences; nothing is aligned yet.

        Args:
            sequences: List of DNA sequences
            headers: List of sequence headers (for debugging)
            hp_normalize_min_length: Minimum homopolymer run length for normalization.
                Runs shorter than this are counted as edits.
            num_threads: 0 (default) aligns in this process. None uses a worker process per
                core, N uses N; the calling script then needs a ``__main__`` guard (macOS and
                Windows). A set too small to be worth a pool is aligned in this process anyway.

        Raises:
            ValueError: If no sequences are given, or one of them is empty
        """
        from .refine_distances import check_not_empty, make_aligner

        if not sequences:
            raise ValueError("Cannot create a pairwise distance provider with an empty sequence list")
        check_not_empty(sequences, headers)

        self.sequences = sequences
        self.headers = headers if headers is not None else [f"seq_{i}" for i in range(len(sequences))]
        self.n = len(sequences)
        self.hp_normalize_min_length = hp_normalize_min_length

        # As in PairwiseDistanceStore: upper case, identical sequences share a row, and rows are
        # in sorted order so that a pair is always aligned in the same orientation
        upper = [seq.upper() for seq in sequences]
        self.normalization_length = int(np.median([len(seq) for seq in upper]))
        self._rows: List[str] = sorted(set(upper))
        row_by_sequence = {seq: row for row, seq in enumerate(self._rows)}
        self._row_of: List[int] = [row_by_sequence[seq] for seq in upper]
        self._aligner = make_aligner()
        self._distance_cache: Dict[Tuple[int, int], MSADistanceResult] = {}
        logger.debug(f"Pairwise distances for {self.n} sequences ({len(self._rows)} distinct), "
                     f"normalization length (median): {self.normalization_length}bp")

        # Rows on worker processes: the same distances, from the store gaphack-refine uses
        self._store = None
        self._row_cache: Dict[int, np.ndarray] = {}
        from .utils import PAIRS_WORTH_A_POOL
        if num_threads != 0 and self.n * (self.n - 1) // 2 >= PAIRS_WORTH_A_POOL:
            from .refine_distances import PairwiseDistanceStore
            self._store = PairwiseDistanceStore([str(i) for i in range(self.n)], sequences,
                                                hp_normalize_min_length, workers=num_threads or None)

    def close(self) -> None:
        """Stop the worker processes, if there are any."""
        if self._store is not None:
            self._store.close()

    def _row(self, idx: int) -> np.ndarray:
        """Distances from one sequence to every sequence, aligned on the worker processes."""
        row = self._row_cache.get(idx)
        if row is None:
            row = self._store.pair_distances(np.full(self.n, idx, dtype=np.int64), np.arange(self.n))
            self._row_cache[idx] = row
        return row

    def get_distance_detailed(self, idx1: int, idx2: int) -> MSADistanceResult:
        """Get detailed distance result between two sequences, aligning them if needed.

        Returns:
            MSADistanceResult with both normalized and pairwise distances
        """
        from .refine_distances import score_pair

        row1, row2 = self._row_of[idx1], self._row_of[idx2]
        if row1 == row2:
            return MSADistanceResult(
                distance_normalized=0.0,
                distance_pairwise=0.0,
                mismatches=0,
                pairwise_overlap=len(self.sequences[idx1]),
                is_valid=True
            )

        cache_key = (row1, row2) if row1 < row2 else (row2, row1)
        result = self._distance_cache.get(cache_key)
        if result is None:
            result = score_pair(self._aligner, self._rows[cache_key[0]], self._rows[cache_key[1]],
                                self.normalization_length, self.hp_normalize_min_length)
            self._distance_cache[cache_key] = result
        return result

    def get_distance(self, idx1: int, idx2: int) -> float:
        """Get normalized distance between two sequences.

        This is the distance used by the clustering algorithm.
        """
        if self._store is not None:
            if idx2 in self._row_cache and idx1 not in self._row_cache:
                return float(self._row_cache[idx2][idx1])
            return float(self._row(idx1)[idx2])
        result = self.get_distance_detailed(idx1, idx2)
        return result.distance_normalized if result.is_valid else np.nan

    def get_pairwise_distance(self, idx1: int, idx2: int) -> float:
        """Get the distance over the pair's own overlap, comparable to BLAST identity values."""
        result = self.get_distance_detailed(idx1, idx2)
        return result.distance_pairwise if result.is_valid else np.nan

    def get_distances_from_sequence(self, idx: int, targets: Set[int]) -> Dict[int, float]:
        """Get distances from one sequence to multiple targets."""
        if self._store is not None:
            # The targets are the cluster in target mode: theirs are the rows worth having whole
            return {target_idx: float(self._row(target_idx)[idx]) for target_idx in targets}
        return {target_idx: self.get_distance(idx, target_idx)
                for target_idx in targets}

    def ensure_distances_computed(self, indices: Set[int]) -> None:
        """Align every pair within a set now (they are otherwise aligned when first needed)."""
        ordered = sorted(indices)
        if self._store is not None:
            self._store.submatrix(ordered)
            return
        for position, idx1 in enumerate(ordered):
            for idx2 in ordered[position + 1:]:
                self.get_distance_detailed(idx1, idx2)

    def build_distance_matrix(self) -> np.ndarray:
        """Build the full distance matrix (aligns every pair not aligned yet)."""
        if self._store is not None:
            return self._store.submatrix(range(self.n))
        matrix = np.zeros((self.n, self.n))
        for i in range(self.n):
            for j in range(i + 1, self.n):
                dist = self.get_distance(i, j)
                matrix[i, j] = dist
                matrix[j, i] = dist
        return matrix

    def get_cache_stats(self) -> Dict[str, int]:
        """Get statistics about the pairs aligned so far."""
        theoretical_max = (self.n * (self.n - 1)) // 2
        aligned = len(self._distance_cache) + (self._store.computed if self._store is not None else 0)
        return {
            'cached_distances': aligned,
            'theoretical_max': theoretical_max,
            'n_sequences': self.n
        }


class PrecomputedDistanceProvider(DistanceProvider):
    """Distance provider that wraps a precomputed distance matrix.

    This provider is used when all pairwise distances have been computed
    in advance (e.g., for testing or when a full distance matrix is available).
    """

    def __init__(self, distance_matrix: np.ndarray):
        """Initialize with precomputed distance matrix.

        Args:
            distance_matrix: Symmetric matrix of pairwise distances
        """
        self.distance_matrix = distance_matrix
        self.n = len(distance_matrix)

    def get_distance(self, idx1: int, idx2: int) -> float:
        """Get precomputed distance between two sequences."""
        return self.distance_matrix[idx1, idx2]

    def get_distances_from_sequence(self, idx: int, targets: Set[int]) -> Dict[int, float]:
        """Get precomputed distances from one sequence to multiple targets."""
        return {target_idx: self.distance_matrix[idx, target_idx]
                for target_idx in targets}

    def ensure_distances_computed(self, indices: Set[int]) -> None:
        """No-op for precomputed provider - all distances already available."""
        pass

    def build_distance_matrix(self) -> np.ndarray:
        """Return the precomputed distance matrix."""
        return self.distance_matrix




class SubsetDistanceProvider(DistanceProvider):
    """A view of another provider restricted to some of its sequences.

    Local index i is the base provider's index ``indices[i]``. Distances come from the
    base provider (and its cache), so a subset clustered on its own keeps the distances
    of the full alignment rather than realigning.
    """

    def __init__(self, base: DistanceProvider, indices: List[int]):
        self.base = base
        self.indices = list(indices)
        self.n = len(self.indices)

    def get_distance(self, idx1: int, idx2: int) -> float:
        return self.base.get_distance(self.indices[idx1], self.indices[idx2])

    def get_distances_from_sequence(self, idx: int, targets: Set[int]) -> Dict[int, float]:
        return {target_idx: self.get_distance(idx, target_idx) for target_idx in targets}

    def ensure_distances_computed(self, indices: Set[int]) -> None:
        self.base.ensure_distances_computed({self.indices[i] for i in indices})
