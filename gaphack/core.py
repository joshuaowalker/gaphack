"""
Core clustering algorithm for gapHACk.

This module implements the gap-optimized hierarchical agglomerative clustering
algorithm that maximizes the barcode gap between intra-species and inter-species
genetic distances.
"""

import logging
import copy
import math
from typing import List, Dict, Tuple, Optional, Set, Union
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import os

# The metrics of a configuration whose gap is undefined: it has no pairs on one side (see
# GapOptimizedClustering._gap_is_undefined and target mode). Reported as None, never as a number
UNDEFINED_GAP = {'gap_size': None, 'gap_exists': False, 'intra_upper': None, 'inter_lower': None}

# Gaps closer than this are equal. Distances are mismatches over a length, and the percentiles of
# a gap interpolate in steps of 0.01 to 0.05 of a mismatch, so two different gaps differ by about
# 1e-5 or more (1 / length is 1.7e-3 at 600 bp); the same gap reached by different arithmetic
# differs by about 1e-16. Without a tolerance, rounding decides ties.
GAP_TIE_TOLERANCE = 1e-12

# The rules of full mode before 0.8.1: no presumed width, gaps compared exactly, ties to the earlier
# configuration. gaphack-refine keeps them with RefinementConfig.previous_algorithm()
PREVIOUS_GAP_RULES = dict(presumed_width=None, gap_tie_tolerance=0.0, gap_ties="split")

# gaphack-refine's rules for its scopes and split pass since 0.8.1: gaps compared within the
# tolerance, ties still to the earlier configuration (ties to the merged one changed more and did no
# better there), and no width floor in the gap (refine applies its own presumed width to placement,
# the split pass and the merge of gapless clusters; a floor in the gap as well changed nothing)
REFINE_GAP_RULES = dict(presumed_width=None, gap_tie_tolerance=GAP_TIE_TOLERANCE, gap_ties="split")


def _merge_candidate_key(gap: float, merge_distance: float, epsilon: float) -> tuple:
    """Comparison key for choosing among candidate merges.

    With epsilon == 0 the key is the gap alone (first-scanned candidate wins
    ties, the historical behavior). With epsilon > 0, gaps are quantized into
    epsilon-wide buckets and candidates in the same bucket are ranked by
    smaller merge distance. This resolves knife-edge near-ties (candidate
    merges whose gap scores differ by less than metric noise) in favor of
    merging clusters that are actually close, instead of letting percentile
    dilution steer a small cluster into a large distant one. Quantization
    keeps the ordering a total order, so single-process scans and multiprocess
    per-chunk reduction pick the same winner.
    """
    if epsilon > 0 and math.isfinite(gap):
        return (math.floor(gap / epsilon), -merge_distance)
    return (gap, 0.0)



class PersistentWorker:
    """
    Persistent worker class for multiprocessing that maintains caches across multiple work assignments.
    This reduces initialization overhead compared to recreating caches for each task.
    Used only by the ProcessPoolExecutor workers, not by single-process mode.
    """
    
    def __init__(self, distance_matrix, min_split, max_lump, target_percentile, gap_method='global',
                 alpha=0.0, tie_break_epsilon=0.0, width_floor=0.0):
        """Initialize worker with persistent cache and gap calculator."""
        self.distance_matrix = distance_matrix
        self.min_split = min_split
        self.max_lump = max_lump
        self.target_percentile = target_percentile
        self.gap_method = gap_method
        self.alpha = alpha
        self.tie_break_epsilon = tie_break_epsilon

        # Create persistent instances that will be reused
        self.cache = DistanceCache(distance_matrix)

        # Choose gap calculator based on gap_method
        if gap_method == 'local':
            self.gap_calculator = LocalGapCalculator(alpha=alpha, max_lump=max_lump, width_floor=width_floor)
        else:
            self.gap_calculator = GapCalculator(target_percentile)

        # Track current cluster state
        self.current_clusters = None
    
    def update_clusters(self, clusters_list):
        """Update worker's cluster state and refresh global caches."""
        # Convert clusters from lists to sets
        self.current_clusters = [set(cluster) for cluster in clusters_list]
        
        # Refresh global caches for new clustering state
        self.cache.refresh_global_intra(self.current_clusters)
        self.cache.refresh_global_inter(self.current_clusters)
    
    
    def offset_to_pair(self, offset, n_clusters):
        """
        Convert linear offset to (i,j) pair coordinates.
        Uses mathematical formula to avoid iteration.
        """
        if offset < 0:
            raise ValueError("Offset must be non-negative")
        
        # Find i using quadratic formula solution
        # We want largest i where: i*(2*n - i - 1)/2 <= offset
        # Rearranging: i^2 - i*(2*n - 1) + 2*offset <= 0
        # Using quadratic formula and taking the floor of the positive root
        discriminant = (2 * n_clusters - 1) ** 2 - 8 * offset
        if discriminant < 0:
            raise ValueError(f"Offset {offset} exceeds maximum pairs for {n_clusters} clusters")
        
        i = int(((2 * n_clusters - 1) - discriminant ** 0.5) / 2)
        
        # Calculate j from the remaining offset
        pairs_before_i = i * (2 * n_clusters - i - 1) // 2
        j = offset - pairs_before_i + i + 1
        
        if j >= n_clusters:
            raise ValueError(f"Invalid offset {offset} for {n_clusters} clusters")
        
        return i, j
    
    def evaluate_pairs_offset(self, start_offset, count):
        """
        Evaluate merge pairs starting from a linear offset for a given count.
        This provides perfect load balancing with minimal IPC overhead.
        Uses sequential iteration for maximum efficiency.
        """
        if self.current_clusters is None:
            raise ValueError("Worker clusters not initialized. Call update_clusters first.")
        
        clusters = self.current_clusters
        n_clusters = len(clusters)
        
        best_gap = float('-inf')
        best_merge_i, best_merge_j = -1, -1
        best_merge_distance = -1.0
        processed_count = 0
        
        # Convert start offset to initial (i, j) coordinates once
        try:
            i, j = self.offset_to_pair(start_offset, n_clusters)
        except ValueError:
            # Start offset is beyond valid pairs
            return best_gap, best_merge_i, best_merge_j, best_merge_distance, processed_count
        
        # Process exactly 'count' pairs using sequential iteration
        for _ in range(count):
            # Bounds check
            if i >= n_clusters - 1:
                break
            
            # Check if merge would exceed max threshold
            merge_distance = self.gap_calculator.calculate_percentile_cluster_distance(
                clusters[i], clusters[j], self.cache
            )
            
            if merge_distance <= self.max_lump:
                # Calculate gap incrementally without materializing hypothetical cluster
                try:
                    gap = self.gap_calculator.calculate_incremental_gap(
                        clusters, i, j, self.cache
                    )

                    # Update best if this candidate ranks higher
                    if (_merge_candidate_key(gap, merge_distance, self.tie_break_epsilon) >
                            _merge_candidate_key(best_gap, best_merge_distance, self.tie_break_epsilon)):
                        best_gap = gap
                        best_merge_i, best_merge_j = i, j
                        best_merge_distance = merge_distance

                except Exception as e:
                    logging.debug(f"Gap calculation failed for merge ({i},{j}): {e}")

            processed_count += 1

            # Advance to next pair sequentially
            j += 1
            if j >= n_clusters:
                # Move to next row
                i += 1
                j = i + 1
                # Check if we've exhausted all pairs
                if i >= n_clusters - 1:
                    break
        
        return best_gap, best_merge_i, best_merge_j, best_merge_distance, processed_count


# Global worker instance for multiprocessing
_worker_instance = None


def _init_worker(distance_matrix, min_split, max_lump, target_percentile, gap_method='global',
                 alpha=0.0, tie_break_epsilon=0.0, width_floor=0.0):
    """Initialize persistent worker instance for this process."""
    global _worker_instance
    _worker_instance = PersistentWorker(distance_matrix, min_split, max_lump, target_percentile, gap_method,
                                       alpha, tie_break_epsilon, width_floor)


def _evaluate_merge_pairs_multiprocess_worker(args):
    """
    Multiprocessing worker function that uses persistent worker instance.
    Uses offset-based workload distribution for perfect load balancing with minimal IPC overhead.
    """
    # Offset-based: ('offset', start_offset, count, clusters_list)
    mode, start_offset, count, clusters_list = args
    if mode != 'offset':
        raise ValueError(f"Expected 'offset' mode indicator, got: {mode}")
    
    _worker_instance.update_clusters(clusters_list)
    return _worker_instance.evaluate_pairs_offset(start_offset, count)


def _percentile_from_sorted(sorted_values, percentile: float) -> float:
    """Calculate percentile from sorted values with linear interpolation."""
    if not sorted_values:
        return 0.0

    index = (len(sorted_values) - 1) * (percentile / 100.0)
    if index == int(index):
        return sorted_values[int(index)]
    else:
        lower_idx = int(index)
        upper_idx = min(lower_idx + 1, len(sorted_values) - 1)
        fraction = index - lower_idx
        return sorted_values[lower_idx] + fraction * (sorted_values[upper_idx] - sorted_values[lower_idx])


class DistanceCache:
    """Cache for both intra-cluster and inter-cluster distances to avoid recomputation."""
    
    def __init__(self, distance_matrix: np.ndarray):
        self.distance_matrix = distance_matrix
        self.intra_cache = {}  # frozenset(cluster) -> sorted list of distances
        self.inter_cache = {}  # frozenset([cluster1_key, cluster2_key]) -> sorted list of distances
        
        # Global distance caches for current clustering state
        self.global_intra_distances = None
        self.global_inter_distances = None
        self.global_inter_sorted = None
        
    
    def get_intra_distances(self, cluster: Set[int]) -> tuple:
        """Get sorted intra-cluster distances as immutable tuple."""
        cluster_key = frozenset(cluster)
        
        # Check cache first
        if cluster_key in self.intra_cache:
            return self.intra_cache[cluster_key]
        
        # Calculate distances
        if len(cluster) <= 1:
            calculated_distances = []
        else:
            cluster_list = list(cluster)
            calculated_distances = []
            for i in range(len(cluster_list)):
                for j in range(i + 1, len(cluster_list)):
                    distance = self.distance_matrix[cluster_list[i], cluster_list[j]]
                    if not np.isnan(distance):
                        calculated_distances.append(distance)
            calculated_distances.sort()
        
        # Convert to immutable tuple and cache
        calculated_tuple = tuple(calculated_distances)
        self.intra_cache[cluster_key] = calculated_tuple
        return calculated_tuple
    
    def get_inter_distances(self, cluster1: Set[int], cluster2: Set[int]) -> tuple:
        """Get sorted inter-cluster distances as immutable tuple."""
        # Create a canonical key that's independent of parameter order
        cluster1_key = frozenset(cluster1)
        cluster2_key = frozenset(cluster2)
        pair_key = frozenset([cluster1_key, cluster2_key])
        
        # Check cache first
        if pair_key in self.inter_cache:
            return self.inter_cache[pair_key]
        
        # Calculate distances
        calculated_distances = []
        for i in cluster1:
            for j in cluster2:
                distance = self.distance_matrix[i, j]
                if not np.isnan(distance):
                    calculated_distances.append(distance)
        calculated_distances.sort()
        
        # Convert to immutable tuple and cache
        calculated_tuple = tuple(calculated_distances)
        self.inter_cache[pair_key] = calculated_tuple
        return calculated_tuple
    
    def refresh_global_intra(self, clusters: List[Set[int]]):
        """Refresh global intra-cluster distances for current clustering."""
        self.global_intra_distances = []
        for cluster in clusters:
            if len(cluster) > 1:
                cluster_distances = self.get_intra_distances(cluster)
                if cluster_distances:
                    self.global_intra_distances.extend(cluster_distances)
    
    def refresh_global_inter(self, clusters: List[Set[int]]):
        """Refresh global inter-cluster distances for current clustering."""
        inter_distances = []
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                pair_distances = self.get_inter_distances(clusters[i], clusters[j])
                if pair_distances:
                    inter_distances.extend(pair_distances)
        self.global_inter_sorted = sorted(inter_distances)


class GapCalculator:
    """Handles all gap-related calculations for clustering optimization."""
    
    def __init__(self, target_percentile: int = 95):
        self.target_percentile = target_percentile
    
    def calculate_percentile_cluster_distance(self, cluster1: Set[int], cluster2: Set[int],
                                             cache: DistanceCache) -> float:
        """
        Calculate percentile linkage distance between two clusters.

        Uses the target percentile of the inter-cluster (between-cluster) distances only,
        consistent with Phase 1 percentile complete linkage. Pooling in intra-cluster
        distances would dilute the linkage for size-asymmetric merges, letting a large
        cluster absorb a small distant one without the max_lump gate ever firing.
        """
        inter_distances = cache.get_inter_distances(cluster1, cluster2)
        if not inter_distances:
            # No measurable distances between the clusters - keep them split
            return float('inf')

        return _percentile_from_sorted(inter_distances, self.target_percentile)
    
    def calculate_incremental_gap(self, clusters: List[Set[int]], merge_i: int, merge_j: int, 
                                  cache: DistanceCache) -> float:
        """
        Calculate gap size for a hypothetical merge without materializing the merged cluster.
        
        Args:
            clusters: Current cluster configuration
            merge_i, merge_j: Indices of clusters to hypothetically merge
            cache: Distance cache (with refreshed global caches)
            
        Returns:
            Gap size if the merge were performed
        """
        # Start with cached global intra-cluster distances
        intra_distances = cache.global_intra_distances[:]
        
        # Add inter-cluster distances between i and j (now become intra-cluster)
        cluster_i = clusters[merge_i]
        cluster_j = clusters[merge_j]
        ij_distances = cache.get_inter_distances(cluster_i, cluster_j)
        if ij_distances:
            intra_distances.extend(ij_distances)
        
        # Get inter-cluster distances by subtracting inter(i,j) from base
        if ij_distances:
            # Sort the distances to subtract
            sorted_ij_distances = sorted(ij_distances)
            
            # Create inter_distances by walking base and skipping ij_distances
            inter_distances = []
            base_idx = 0
            ij_idx = 0
            
            while base_idx < len(cache.global_inter_sorted):
                base_val = cache.global_inter_sorted[base_idx]
                
                # Check if this value should be skipped (it's in ij_distances)
                if ij_idx < len(sorted_ij_distances) and base_val == sorted_ij_distances[ij_idx]:
                    # Skip this value and advance the ij pointer
                    ij_idx += 1
                else:
                    # Keep this value
                    inter_distances.append(base_val)
                
                base_idx += 1
        else:
            # No distances to subtract, use cached global as-is
            inter_distances = cache.global_inter_sorted[:]
        
        # Calculate gap (inter_distances already sorted from subtraction)
        if not intra_distances or not inter_distances:
            return 0.0
        
        sorted_intra = sorted(intra_distances)
        sorted_inter = inter_distances  # Already sorted from the subtraction operation
        
        return self._calculate_percentile_gap(sorted_intra, sorted_inter)
    
    def calculate_gap_for_clustering(self, clusters: List[Set[int]], cache: DistanceCache) -> Dict:
        """
        Calculate barcode gap metrics for a given clustering configuration.
        
        Args:
            clusters: List of cluster sets containing sequence indices
            cache: Distance cache
            
        Returns:
            Dict with gap metrics at different percentiles
        """
        # Collect all distances and sort once
        intra_distances = []
        inter_distances = []

        for cluster in clusters:
            if len(cluster) > 1:
                cluster_distances = cache.get_intra_distances(cluster)
                if cluster_distances:  # Only add non-empty lists
                    intra_distances.extend(cluster_distances)
        
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                cluster1, cluster2 = clusters[i], clusters[j]
                pair_distances = cache.get_inter_distances(cluster1, cluster2)
                if pair_distances:  # Only add non-empty lists
                    inter_distances.extend(pair_distances)

        # Sort once outside of _calculate_single_percentile_gap
        sorted_intra_distances = sorted(intra_distances) if intra_distances else []
        sorted_inter_distances = sorted(inter_distances) if inter_distances else []

        return self.gap_metrics_from_sorted(sorted_intra_distances, sorted_inter_distances)

    def gap_metrics_from_sorted(self, sorted_intra_distances, sorted_inter_distances) -> Dict:
        """
        Gap metrics from all within-cluster and all between-cluster distances of a clustering.

        Args:
            sorted_intra_distances: Within-cluster distances in ascending order
            sorted_inter_distances: Between-cluster distances in ascending order
                (each needs only len() and indexing by position)

        Returns:
            Dict with gap metrics at different percentiles
        """
        # If no intra or inter distances, return empty metrics
        if not sorted_intra_distances or not sorted_inter_distances:
            return {
                f'p{self.target_percentile}': {'gap_size': 0.0, 'gap_exists': False, 'intra_upper': 0.0, 'inter_lower': 0.0},
                'p100': {'gap_size': 0.0, 'gap_exists': False, 'intra_upper': 0.0, 'inter_lower': 0.0},
                'p95': {'gap_size': 0.0, 'gap_exists': False, 'intra_upper': 0.0, 'inter_lower': 0.0},
                'p90': {'gap_size': 0.0, 'gap_exists': False, 'intra_upper': 0.0, 'inter_lower': 0.0}
            }
        
        # Calculate gap metrics at standard percentiles (pass already-sorted lists)
        result = {
            'p100': self._calculate_single_percentile_gap(sorted_intra_distances, sorted_inter_distances, 100),
            'p95': self._calculate_single_percentile_gap(sorted_intra_distances, sorted_inter_distances, 95),
            'p90': self._calculate_single_percentile_gap(sorted_intra_distances, sorted_inter_distances, 90)
        }
        
        if self.target_percentile not in [100, 95, 90]:
            result[f'p{self.target_percentile}'] = self._calculate_single_percentile_gap(
                sorted_intra_distances, sorted_inter_distances, self.target_percentile
            )

        return result
    
    def _calculate_percentile_gap(self, sorted_intra: List[float], sorted_inter: List[float]) -> float:
        """Calculate gap at target percentile."""
        gap_data = self._calculate_single_percentile_gap(sorted_intra, sorted_inter, self.target_percentile)
        return gap_data['gap_size']
    
    def _calculate_single_percentile_gap(self, sorted_intra_distances: List[float], 
                                        sorted_inter_distances: List[float],
                                        percentile: int) -> Dict:
        """
        Calculate gap at a specific percentile.
        
        Args:
            sorted_intra_distances: Already-sorted list of intra-cluster distances
            sorted_inter_distances: Already-sorted list of inter-cluster distances
            percentile: Percentile to calculate (0-100)
            
        Returns:
            Dict with gap metrics at the specified percentile
        """
        
        # Calculate percentile boundaries
        # For intra: use upper percentile (e.g., 95th percentile of intra distances)
        # For inter: use lower percentile (e.g., 5th percentile of inter distances for P95 gap)
        intra_percentile = percentile / 100.0
        inter_percentile = 1.0 - (percentile / 100.0)
        
        # Calculate percentile values
        intra_index = (len(sorted_intra_distances) - 1) * intra_percentile
        if intra_index == int(intra_index):
            intra_upper = sorted_intra_distances[int(intra_index)]
        else:
            lower_idx = int(intra_index)
            upper_idx = min(lower_idx + 1, len(sorted_intra_distances) - 1)
            fraction = intra_index - lower_idx
            intra_upper = sorted_intra_distances[lower_idx] + fraction * (sorted_intra_distances[upper_idx] - sorted_intra_distances[lower_idx])
        
        inter_index = (len(sorted_inter_distances) - 1) * inter_percentile
        if inter_index == int(inter_index):
            inter_lower = sorted_inter_distances[int(inter_index)]
        else:
            lower_idx = int(inter_index)
            upper_idx = min(lower_idx + 1, len(sorted_inter_distances) - 1)
            fraction = inter_index - lower_idx
            inter_lower = sorted_inter_distances[lower_idx] + fraction * (sorted_inter_distances[upper_idx] - sorted_inter_distances[lower_idx])
        
        # Calculate gap
        gap_size = inter_lower - intra_upper
        
        return {
            'gap_exists': bool(gap_size > GAP_TIE_TOLERANCE),
            'gap_size': float(gap_size),
            'intra_upper': float(intra_upper),
            'inter_lower': float(inter_lower)
        }


class LocalGapCalculator:
    """
    Calculate local gap (sum of per-cluster gaps) for clustering optimization.

    Each cluster's gap is calculated relative to its nearest neighbor cluster only,
    using multiple percentiles (p90, p95, p100) to capture separation quality across
    the distribution rather than relying on a single arbitrary threshold.

    For each cluster and each percentile:
    - Intra: Upper percentile of intra-cluster distances
    - Inter: Lower percentile of distances to nearest neighbor cluster
    - Cluster gap at percentile p: inter_lower - intra_upper
    - Total cluster gap: sum of gaps across all percentiles [90, 95, 100]

    This approach is less sensitive to dataset composition than global gap, since each
    cluster only compares to its nearest neighbor. The multi-percentile design reduces
    sensitivity to arbitrary percentile choice and includes p100 (max) to avoid "sweeping
    issues under the rug."
    """

    def __init__(self, alpha: float = 0.0, max_lump=0.02, width_floor: float = 0.0):
        """
        Initialize local gap calculator.

        Args:
            alpha: Parsimony parameter controlling cluster count preference (default 0.0)
                   Score = local_gap / (num_clusters^alpha)
                   0.0 = no parsimony penalty (maximize sum of gaps)
                   1.0 = strong parsimony (mean gap per cluster)
                   0.5 = moderate parsimony (recommended starting point)
            max_lump: Maximum distance threshold for merging clusters (default 0.02)

            width_floor: No cluster is taken as narrower than this (the presumed width); a single
                sequence is exactly this wide (0, the default, was the only rule before 0.8.1)

        Note: Uses fixed multi-percentile calculation [90, 95, 100] for robustness.
        """
        self.percentiles = [90, 95, 100]  # Hardcoded multi-percentile
        self.alpha = alpha
        self.max_lump = max_lump
        self.width_floor = width_floor

    def _calculate_percentile(self, sorted_values: List[float], percentile: float) -> float:
        """Calculate percentile from sorted values with linear interpolation."""
        return _percentile_from_sorted(sorted_values, percentile)

    def calculate_percentile_cluster_distance(self, cluster1: Set[int], cluster2: Set[int],
                                             cache: DistanceCache) -> float:
        """
        Calculate percentile linkage distance between two clusters (for max_lump check).

        Uses the first (lowest, most permissive) percentile of the inter-cluster
        (between-cluster) distances only, consistent with Phase 1 percentile complete
        linkage. Pooling in intra-cluster distances would dilute the linkage for
        size-asymmetric merges, letting a large cluster absorb a small distant one
        without the max_lump gate ever firing.
        """
        inter_distances = cache.get_inter_distances(cluster1, cluster2)
        if not inter_distances:
            # No measurable distances between the clusters - keep them split
            return float('inf')

        return _percentile_from_sorted(inter_distances, self.percentiles[0])

    def calculate_cluster_gap(self, cluster_idx: int, clusters: List[Set[int]],
                             cache: DistanceCache) -> float:
        """
        Calculate gap for a single cluster relative to its nearest neighbor.
        Uses multi-percentile calculation (sum of gaps at p90, p95, p100).

        Returns:
            Sum of gaps across all percentiles (can be negative if intra > inter at some percentiles)
        """
        cluster = clusters[cluster_idx]
        intra_distances = cache.get_intra_distances(cluster)

        # Calculate gaps at multiple percentiles
        total_gap = 0.0

        for percentile in self.percentiles:
            # Calculate intra-cluster upper bound at this percentile
            if len(cluster) == 1:
                intra_upper = self.width_floor
            else:
                intra_upper = max(self._calculate_percentile(intra_distances, percentile), self.width_floor)

            # Find nearest neighbor cluster at this percentile
            min_inter_lower = float('inf')
            inter_percentile = 100 - percentile  # Complement percentile

            for other_idx in range(len(clusters)):
                if other_idx == cluster_idx:
                    continue

                inter_distances = cache.get_inter_distances(cluster, clusters[other_idx])
                if inter_distances:
                    inter_lower = self._calculate_percentile(inter_distances, inter_percentile)
                    if inter_lower < min_inter_lower:
                        min_inter_lower = inter_lower

            # Calculate gap at this percentile
            if min_inter_lower == float('inf'):
                # No other clusters (shouldn't happen in practice)
                gap_at_percentile = self.max_lump
            else:
                gap_at_percentile = min_inter_lower - intra_upper

            # Include all gaps (positive and negative) in aggregation
            # Negative gaps indicate over-lumping and create pressure to split
            total_gap += gap_at_percentile

        return total_gap

    def calculate_gap_for_clustering(self, clusters: List[Set[int]], cache: DistanceCache) -> float:
        """
        Calculate local gap (sum of per-cluster multi-percentile gaps) for current clustering.

        Returns:
            Local gap score = sum(cluster_gaps) / (num_clusters^alpha)
        """
        if len(clusters) <= 1:
            return 0.0

        # Sum gaps across all clusters (each cluster gap is already multi-percentile sum)
        local_gap = sum(self.calculate_cluster_gap(i, clusters, cache) for i in range(len(clusters)))

        # Apply parsimony penalty if configured
        if self.alpha > 0:
            num_clusters = len(clusters)
            parsimony_factor = num_clusters ** self.alpha
            return local_gap / parsimony_factor

        return local_gap

    def calculate_incremental_gap(self, clusters: List[Set[int]], merge_i: int, merge_j: int,
                                  cache: DistanceCache) -> float:
        """
        Calculate total gap if we hypothetically merge clusters i and j.

        Args:
            clusters: Current cluster configuration
            merge_i, merge_j: Indices of clusters to hypothetically merge
            cache: Distance cache

        Returns:
            Total gap after the hypothetical merge
        """
        # Create hypothetical merged clustering
        merged_cluster = clusters[merge_i].union(clusters[merge_j])
        temp_clusters = [c for idx, c in enumerate(clusters) if idx not in [merge_i, merge_j]]
        temp_clusters.append(merged_cluster)

        # Calculate total gap for hypothetical configuration
        return self.calculate_gap_for_clustering(temp_clusters, cache)


class GapOptimizedClustering:
    """
    Gap-optimized hierarchical agglomerative clustering for DNA barcoding.
    
    This algorithm implements a two-phase clustering approach:
    1. Fast greedy merging below a minimum threshold
    2. Gap-optimized merging with real-time threshold optimization
    
    For library usage:
    - Set show_progress=False to disable progress bars in headless environments
    - Pass a custom logger to integrate with your application's logging system
    - Default behavior (show_progress=True, logger=None) is appropriate for CLI usage
    """
    
    def __init__(self,
                 min_split: float = 0.01,
                 max_lump: float = 0.02,
                 target_percentile: int = 95,
                 show_progress: bool = True,
                 logger: Optional[logging.Logger] = None,
                 num_threads: Optional[int] = None,
                 single_process: bool = False,
                 gap_method: str = 'local',
                 alpha: float = 0.0,
                 tie_break_epsilon: Union[float, str] = "auto",
                 presumed_width: Union[float, str, None] = "half",
                 gap_tie_tolerance: float = GAP_TIE_TOLERANCE,
                 gap_ties: str = "merged",
                 count_identical_once: bool = True,
                 content_order: bool = True):
        """
        Initialize the gap-optimized clustering algorithm.

        Args:
            min_split: Minimum distance to split clusters - sequences closer are lumped together (default 1%;
                       0.5% before 0.8.0, see "Default thresholds" in the README)
            max_lump: Maximum distance to lump clusters - sequences farther are kept split (default 2%)
            target_percentile: Which percentile to use for gap optimization and linkage decisions (default 95)
                              Only used when gap_method='global'
            show_progress: If True, show progress bars during clustering (default True)
            logger: Optional logger instance for output; uses default logging if None
            num_threads: Number of threads for parallel processing (default: auto-detect)
            single_process: If True, run entirely in single process for library usage (default False)
            gap_method: Gap calculation method - 'local' (default) or 'global'
                       Local gap evaluates each cluster relative to its nearest neighbor and is
                       more robust to high-variance datasets. Global gap is provided for
                       comparison to literature (e.g., Wilson et al. 2023).
            alpha: Parsimony parameter for local gap - controls cluster count preference (default 0.0)
                   Only used when gap_method='local'. 0.0 = no parsimony (maximize total gap),
                   1.0 = strong parsimony (mean gap per cluster), 0.5 = moderate balance.
            tie_break_epsilon: Gap-score quantum for merge tie-breaking (default "auto"; 0.0 = off).
                   When > 0, candidate merges whose gap scores fall in the same
                   epsilon-wide bucket are ranked by smaller merge distance. This
                   resolves knife-edge near-ties in favor of merging clusters that
                   are actually close, instead of letting percentile dilution steer
                   a small cluster into a large distant one.
                   The string "auto" derives epsilon per run as 1/(2*normalization_length):
                   distances sit on a lattice of spacing 1/L (integer adjusted-mismatch
                   counts over the shared median normalization length L), so sub-lattice
                   objective differences come from percentile interpolation, not evidence;
                   half a lattice quantum is the chosen balance. Requires the caller to
                   pass normalization_length to cluster(); without it, auto falls back
                   to 0.0 (tie-breaking disabled) with a log message.
            presumed_width: With the local gap, no cluster is taken as narrower than this
                distance, and a single sequence is exactly that wide, as in target mode.
                "half" (default): half of min_split. None: 0, the rule before 0.8.1. The global
                gap pools the distances within all clusters, so it has no per-cluster width.
            gap_tie_tolerance: Configuration gaps closer than this are equal (default
                GAP_TIE_TOLERANCE; 0 compares them exactly, as before 0.8.1)
            gap_ties: Which of two configurations with equal gaps wins: "merged" (default; the
                later, with fewer clusters, like target mode's larger cluster) or "split" (the
                earlier, the rule before 0.8.1)
            count_identical_once: When cluster() is given the sequences, cluster identical ones
                (case ignored) as one, so copies add no weight to the percentiles (default)
            content_order: When cluster() is given the sequences, cluster them in content order,
                so the result does not depend on input order (default)
        """
        self.min_split = min_split
        self.max_lump = max_lump
        self.target_percentile = target_percentile
        self.show_progress = show_progress
        self.logger = logger or logging.getLogger(__name__)
        if min_split > max_lump:
            # Easy to do by lowering max_lump alone: the default min_split is 0.01
            self.logger.warning(f"min_split ({min_split:g}) is above max_lump ({max_lump:g}): clusters "
                                f"closer than min_split always merge, so max_lump has no effect")
        self.num_threads = num_threads
        self.single_process = single_process
        self.gap_method = gap_method
        self.alpha = alpha
        if tie_break_epsilon != "auto":
            tie_break_epsilon = float(tie_break_epsilon)
            if tie_break_epsilon < 0:
                raise ValueError(f"tie_break_epsilon must be >= 0 or 'auto', got {tie_break_epsilon}")
        if presumed_width == "half":
            presumed_width = min_split / 2
        elif presumed_width is not None and not (isinstance(presumed_width, (int, float))
                                                 and 0 <= presumed_width < float("inf")):
            raise ValueError(f'presumed_width must be a distance >= 0, "half" or None, got {presumed_width!r}')
        self.presumed_width = None if presumed_width is None else float(presumed_width)
        self.width_floor = 0.0 if self.presumed_width is None else self.presumed_width
        if not 0 <= gap_tie_tolerance < float("inf"):
            raise ValueError(f"gap_tie_tolerance must be >= 0, got {gap_tie_tolerance!r}")
        if gap_ties not in ("merged", "split"):
            raise ValueError(f'gap_ties must be "merged" or "split", got {gap_ties!r}')
        self.gap_tie_tolerance = gap_tie_tolerance
        self.gap_ties = gap_ties
        self.count_identical_once = count_identical_once
        self.content_order = content_order
        self.tie_break_epsilon = tie_break_epsilon

        # Validate gap_method
        if self.gap_method not in ['global', 'local']:
            raise ValueError(f"gap_method must be 'global' or 'local', got '{self.gap_method}'")

    def _gap_is_undefined(self, clusters: List[Set[int]]) -> bool:
        """Whether a configuration's gap is undefined: it has no pairs between clusters (one
        cluster), or, with the global gap, no pairs within (no cluster of two or more). The
        local gap gives a single sequence a width of 0, so for it only one cluster is."""
        if len(clusters) <= 1:
            return True
        return self.gap_method == 'global' and all(len(cluster) == 1 for cluster in clusters)

    def _resolve_tie_break_epsilon(self, normalization_length: Optional[int]) -> float:
        """Resolve tie_break_epsilon to a numeric value for this run.

        "auto" derives half the distance-lattice quantum, 1/(2*L), from the
        normalization length L the distance matrix was built with.
        """
        if self.tie_break_epsilon != "auto":
            return float(self.tie_break_epsilon)

        if normalization_length and normalization_length > 0:
            epsilon = 1.0 / (2 * normalization_length)
            self.logger.info(f"Tie-break epsilon (auto): {epsilon:.6f} "
                             f"= 1/(2*{normalization_length}bp normalization length)")
            return epsilon

        self.logger.info("Tie-break epsilon 'auto' requested but no normalization length "
                         "available; tie-breaking disabled for this run")
        return 0.0

    def _better_gap(self, gap: float, best: float) -> bool:
        """Whether a later configuration with this gap replaces the best so far."""
        if self.gap_ties == "merged":
            return gap >= best - self.gap_tie_tolerance
        return gap > best + self.gap_tie_tolerance

    def _cluster_by_content(self, distance_matrix: np.ndarray, normalization_length: Optional[int],
                            sequences: List[str]) -> Tuple[List[List[int]], List[int], Dict]:
        """Cluster one row per group of identical sequences (count_identical_once), groups in
        content order (content_order), and give each group the place of its row."""
        groups: Dict[str, List[int]] = {}
        for i, sequence in enumerate(sequences):
            key = sequence.upper() if self.count_identical_once else (sequence.upper(), i)
            groups.setdefault(key, []).append(i)
        keys = sorted(groups) if self.content_order else list(groups)
        members = [groups[k] for k in keys]
        rows = [group[0] for group in members]
        matrix = np.asarray(distance_matrix)[np.ix_(rows, rows)]
        self._log_unit = " of distinct sequences" if len(members) < len(sequences) else ""
        try:
            found, lone, info = self.cluster(matrix, normalization_length)
        finally:
            self._log_unit = ""
        clusters = [sorted(i for slot in cluster for i in members[slot]) for cluster in found]
        singletons = []
        for slot in lone:
            if len(members[slot]) > 1:
                clusters.append(sorted(members[slot]))      # identical records: a cluster
            else:
                singletons.append(members[slot][0])
        clusters.sort(key=len, reverse=True)
        best = info.get('best_config', {})
        if 'clusters' in best:
            best['clusters'] = [sorted(i for slot in cluster for i in members[slot]) for cluster in best['clusters']]
        info['distinct_sequences'] = len(members)
        if len(members) < len(sequences):
            self.logger.info(f"In records ({len(sequences)}, {len(members)} distinct): {len(clusters)} clusters "
                             f"{[len(c) for c in clusters]} and {len(singletons)} singletons")
        return clusters, sorted(singletons), info

    def cluster(self, distance_matrix: np.ndarray,
                normalization_length: Optional[int] = None,
                sequences: Optional[List[str]] = None) -> Tuple[List[List[int]], List[int], Dict]:
        """
        Perform gap-optimized hierarchical clustering.

        Args:
            distance_matrix: Pairwise distance matrix (n x n numpy array)
            normalization_length: Median sequence length the distance matrix was
                normalized by (used to derive tie_break_epsilon="auto"; optional)
            sequences: The sequences of the matrix's rows (optional). With them, identical
                sequences count once and rows are clustered in content order (see
                count_identical_once and content_order)

        Returns:
            Tuple of (clusters, singletons, gap_history) where:
            - clusters is List[List[int]] of cluster indices
            - singletons is List[int] of singleton indices
            - gap_history is Dict containing optimization history
        """
        if sequences is not None and (self.count_identical_once or self.content_order):
            if len(sequences) != len(distance_matrix):
                raise ValueError(f"{len(sequences)} sequences for a {len(distance_matrix)}-row matrix")
            return self._cluster_by_content(distance_matrix, normalization_length, sequences)
        self._resolved_tie_break_epsilon = self._resolve_tie_break_epsilon(normalization_length)
        n = len(distance_matrix)

        # Initialize each sequence as its own cluster
        clusters = [{i} for i in range(n)]
        
        # Track best configuration
        best_config = {
            'clusters': copy.deepcopy(clusters),
            'gap_size': -1,
            'merge_distance': 0,
            'gap_percentile': self.target_percentile,
            'gap_metrics': None
        }
        
        # Combined clustering with single progress bar
        step = 0
        initial_clusters = len(clusters)
        gap_history = []

        self.logger.info(f"Running fast clustering up to {self.min_split} min split.")

        # Create single progress bar for entire clustering process (if enabled)
        pbar = None
        if self.show_progress:
            # Total is max possible merges (down to 1 cluster)
            pbar = tqdm(total=initial_clusters - 1, 
                       desc="Clustering", 
                       unit=" merges")

        # Phase 1: Fast merging below minimum threshold
        while len(clusters) > 1:
            min_distance, merge_i, merge_j = self._find_next_merge_candidate(
                clusters, distance_matrix, self.target_percentile
            )
            
            if min_distance >= self.min_split:
                self.logger.debug(f"Gap-optimized clustering: Reached minimum threshold at step {step}")
                break
            
            # Merge without gap checking (assumed intraspecific)
            clusters = self._perform_cluster_merge(clusters, merge_i, merge_j)
            step += 1
            if pbar:
                pbar.update(1)
                pbar.set_postfix({"phase": "fast", "clusters": len(clusters), "dist": f"{min_distance:.4f}"})

        if pbar:
            pbar.close()

        self.logger.debug(f"Fast clustering finished with {len(clusters)} clusters.")
        # Initialize distance cache and gap calculator
        cache = DistanceCache(distance_matrix)

        gap_calculator = self._make_gap_calculator()

        gap_metrics = gap_calculator.calculate_gap_for_clustering(clusters, cache)

        # Handle different return types for different gap methods
        if self.gap_method == 'local':
            # LocalGapCalculator returns a float directly
            current_gap = gap_metrics
        else:
            # GapCalculator returns a dict with percentile metrics
            current_gap = gap_metrics[f'p{self.target_percentile}']['gap_size']

        # Seed best-config tracking with the Phase 1 result: the configuration entering
        # Phase 2 is a legitimate candidate partition and may already have the best gap
        # (e.g. two clean species within max_lump would otherwise be lost to the merge path)
        best_config = {
            'clusters': copy.deepcopy(clusters),
            'gap_size': float(current_gap),
            'merge_distance': float(self.min_split),
            'gap_percentile': self.target_percentile,
            'gap_metrics': gap_metrics
        }

        # Phase 2: Gap-aware merging between thresholds
        self.logger.info(f"Running gap-optimized clustering.")

        n = len(clusters)
        expected_pairs = int(n*(n-1)*(n+1)/6)
        if self.show_progress:
            pbar = tqdm(total=expected_pairs,
                       desc="Clustering",
                       unit="steps")
            pbar.set_postfix({"phase": "gap-aware",
                              "clusters": len(clusters),
                              "gap": f"{current_gap:.4f}",
                              "best": f"{best_config['gap_size']:.4f}"})

        # Determine execution mode and number of threads
        max_clusters = len(clusters)
        max_pairs = max_clusters * (max_clusters - 1) // 2

        # Handle special case: num_threads=0 means single-process mode
        if self.num_threads == 0:
            self.single_process = True

        if self.single_process:
            # Single-process mode: run everything in main thread
            executor = None
            num_threads = 1
        else:
            # Multi-process mode: create ProcessPoolExecutor with persistent worker initialization
            num_threads = self.num_threads or min(os.cpu_count() or 4, max_pairs)
            # Ensure at least 1 worker for ProcessPoolExecutor
            num_threads = max(1, num_threads)
            executor = ProcessPoolExecutor(
                max_workers=num_threads,
                initializer=_init_worker,
                initargs=(cache.distance_matrix, self.min_split, self.max_lump, self.target_percentile,
                         self.gap_method, self.alpha, self._resolved_tie_break_epsilon, self.width_floor)
            )
        
        try:
            while len(clusters) > 1:
                if pbar:
                    pbar.set_postfix({"phase": "gap-aware",
                                    "clusters": len(clusters),
                                    "gap": f"{current_gap:.4f}",
                                    "best": f"{best_config['gap_size']:.4f}"})

                # Find best merge candidate using offset-based gap heuristic
                best_gap, best_merge_i, best_merge_j, best_merge_distance = self._find_best_gap_merge(
                    clusters, pbar, cache, gap_calculator, executor, num_threads
                )
                
                # Stop if no valid merges (all exceed max threshold)
                if best_merge_i == -1:
                    break
                
                # Perform the merge that produces the best gap
                clusters = self._perform_cluster_merge(clusters, best_merge_i, best_merge_j)
                
                # Calculate gap metrics for this configuration
                gap_metrics = gap_calculator.calculate_gap_for_clustering(clusters, cache)

                # Handle different return types for different gap methods
                if self.gap_method == 'local':
                    current_gap = gap_metrics
                    gap_exists = True  # Local gap always exists (can be negative)
                else:
                    current_gap = gap_metrics[f'p{self.target_percentile}']['gap_size']
                    gap_exists = bool(gap_metrics[f'p{self.target_percentile}']['gap_exists'])

                undefined = self._gap_is_undefined(clusters)
                gap_history.append({
                    'num_clusters': len(clusters),
                    'merge_distance': float(best_merge_distance),
                    'gap_size': None if undefined else float(current_gap),
                    'gap_exists': False if undefined else gap_exists
                })
                
                # Track best configuration encountered so far (equal gaps: see gap_ties)
                if self._better_gap(current_gap, best_config['gap_size']):
                    best_config = {
                        'clusters': copy.deepcopy(clusters),
                        'gap_size': float(current_gap),
                        'merge_distance': float(best_merge_distance),
                        'gap_percentile': self.target_percentile,
                        'gap_metrics': gap_metrics
                    }
                    self.logger.debug(f"New best gap found: {current_gap:.4f} with {len(clusters)} clusters")
        
        finally:
            # Clean up executor if we created one
            if executor is not None:
                executor.shutdown(wait=True)

        # Close progress bar and report results
        if pbar:
            pbar.close()
            
        # Report why clustering stopped
        if len(clusters) > 1:
            self.logger.info(f"Gap optimization stopped: no more valid merges within max lump threshold")
        else:
            self.logger.debug(f"Gap optimization complete: merged down to single cluster")
        
        # If no gap was ever calculated, use current clustering state
        if best_config['gap_metrics'] is None:
            self.logger.info(f"Gap optimization found no gaps within thresholds. Using current clustering state with {len(clusters)} clusters.")
            best_config['clusters'] = clusters
            best_config['merge_distance'] = self.max_lump
            # Try to calculate a gap for the current configuration
            if len(clusters) > 1:
                try:
                    gap_metrics = gap_calculator.calculate_gap_for_clustering(clusters, cache)
                    if self.gap_method == 'local':
                        best_config['gap_size'] = gap_metrics
                    else:
                        best_config['gap_size'] = gap_metrics[f'p{self.target_percentile}']['gap_size']
                    best_config['gap_metrics'] = gap_metrics
                except Exception as e:
                    self.logger.info(f"Could not calculate gap metrics for final configuration: {e}")
                    best_config['gap_size'] = 0.0
        
        # Convert best configuration to required format, sorted by cluster size
        final_clusters = []
        singletons_set = set()
        
        for cluster_set in best_config['clusters']:
            if len(cluster_set) >= 2:
                final_clusters.append(list(cluster_set))
            else:
                singletons_set.update(cluster_set)
        
        # Sort clusters by size (largest first) for consistent output ordering
        final_clusters.sort(key=len, reverse=True)
        singletons = list(singletons_set)
        
        # A configuration with no pairs on one side (one cluster, or with the global gap no
        # cluster of two or more) has an undefined gap. It competes as 0.0, so it wins only when
        # no other partition scored a positive gap; it is reported as undefined (None)
        best_undefined = self._gap_is_undefined(best_config['clusters'])
        if len(best_config['clusters']) == 1:
            self.logger.info(
                "Best configuration is a single cluster: no multi-cluster partition achieved "
                "a positive gap within thresholds (the gap of a single cluster is undefined)")

        # Report gap components from the best configuration
        if best_undefined:
            self.logger.info("Gap optimization complete. Best gap: undefined")
        elif best_config['gap_metrics'] is not None:
            if self.gap_method == 'local':
                # For local gap, best_config['gap_metrics'] is a float
                self.logger.info(f"Gap optimization complete. Best local gap: {best_config['gap_size']:.4f}")
            else:
                # For global gap, best_config['gap_metrics'] is a dict
                target_metrics = best_config['gap_metrics'][f'p{self.target_percentile}']
                self.logger.info(f"Gap optimization complete. Best gap: {best_config['gap_size']:.4f} "
                            f"(intra≤{target_metrics['intra_upper']:.4f}, inter≥{target_metrics['inter_lower']:.4f})")
        else:
            self.logger.info(f"Gap optimization complete. Best gap: {best_config['gap_size']:.4f}")
        
        # Report cluster size summary
        if final_clusters:
            cluster_sizes = [len(cluster) for cluster in final_clusters]
            self.logger.info(f"{len(final_clusters)} clusters {cluster_sizes} and {len(singletons)} singletons"
                             f"{getattr(self, '_log_unit', '')}")
        elif singletons:
            self.logger.info(f"No clusters formed, {len(singletons)} singletons{getattr(self, '_log_unit', '')}")
        
        # Convert sets to lists for JSON serialization
        gap_metrics = best_config['gap_metrics']
        if best_undefined and isinstance(gap_metrics, dict):
            gap_metrics = {key: dict(UNDEFINED_GAP) for key in gap_metrics}
        elif best_undefined:
            gap_metrics = None
        json_safe_config = {
            'clusters': [list(cluster) for cluster in best_config['clusters']],
            # None when the chosen configuration's gap is undefined
            'gap_size': None if best_undefined else float(best_config['gap_size']),
            'merge_distance': float(best_config['merge_distance']),
            'gap_percentile': int(best_config['gap_percentile']),
            'gap_metrics': gap_metrics
        }
        
        # Return clusters, singletons, and optimization history
        return final_clusters, singletons, {
            'best_config': json_safe_config,
            'gap_history': gap_history,
            'final_gap_metrics': best_config['gap_metrics']
        }
    
    def _make_gap_calculator(self):
        """The gap calculator for this run, chosen by gap_method."""
        if self.gap_method == 'local':
            return LocalGapCalculator(alpha=self.alpha, max_lump=self.max_lump, width_floor=self.width_floor)
        return GapCalculator(self.target_percentile)

    def _find_next_merge_candidate(self, clusters: List[Set[int]], 
                                  distance_matrix: np.ndarray,
                                  percentile: float = 95.0) -> Tuple[float, int, int]:
        """
        Find the next pair of clusters to merge based on percentile complete linkage.
        
        Args:
            clusters: List of cluster sets
            distance_matrix: Pairwise distance matrix
            percentile: Percentile for complete linkage (default 95.0)
            
        Returns:
            Tuple of (min_distance, cluster_i, cluster_j)
        """
        min_distance = float('inf')
        merge_i, merge_j = -1, -1
        
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                dist = self._percentile_complete_linkage_distance(
                    clusters[i], clusters[j], distance_matrix, percentile
                )
                if dist < min_distance:
                    min_distance = dist
                    merge_i, merge_j = i, j
        
        return float(min_distance), merge_i, merge_j
    
    def _percentile_complete_linkage_distance(self, cluster1: Set[int], cluster2: Set[int], 
                                            distance_matrix: np.ndarray, 
                                            percentile: float = 95.0) -> float:
        """
        Calculate percentile-based complete linkage distance between two clusters.
        Uses 95th percentile instead of maximum to handle alignment failures.
        
        Args:
            cluster1, cluster2: Sets of sequence indices
            distance_matrix: Pairwise distance matrix
            percentile: Percentile to use (95.0 = 95th percentile)
            
        Returns:
            Percentile distance between clusters
        """
        distances = []
        for i in cluster1:
            for j in cluster2:
                distance = distance_matrix[i, j]
                if not np.isnan(distance):
                    distances.append(distance)
        
        if not distances:
            return float('inf')
        
        # Calculate percentile
        sorted_distances = sorted(distances)
        percentile_idx = (len(sorted_distances) - 1) * (percentile / 100.0)
        
        if percentile_idx == int(percentile_idx):
            return float(sorted_distances[int(percentile_idx)])
        else:
            lower_idx = int(percentile_idx)
            upper_idx = min(lower_idx + 1, len(sorted_distances) - 1)
            fraction = percentile_idx - lower_idx
            return float(sorted_distances[lower_idx] + fraction * (sorted_distances[upper_idx] - sorted_distances[lower_idx]))
    
    def _perform_cluster_merge(self, clusters: List[Set[int]], merge_i: int, merge_j: int) -> List[Set[int]]:
        """
        Merge two clusters and return the updated cluster list.
        
        Args:
            clusters: List of cluster sets
            merge_i, merge_j: Indices of clusters to merge
            
        Returns:
            Updated cluster list with merged clusters
        """
        # Merge clusters
        new_cluster = clusters[merge_i].union(clusters[merge_j])
        
        # Remove old clusters (remove higher index first to maintain indices)
        if merge_i < merge_j:
            clusters.pop(merge_j)
            clusters.pop(merge_i)
        else:
            clusters.pop(merge_i)
            clusters.pop(merge_j)
        
        # Add merged cluster
        clusters.append(new_cluster)
        
        return clusters
    
    def _find_best_gap_merge(self, clusters: List[Set[int]], pbar, cache: DistanceCache,
                                   gap_calculator: GapCalculator, executor: Optional[ProcessPoolExecutor], 
                                   num_threads: int) -> Tuple[float, int, int, float]:
        """
        Find the merge that produces the best gap.
        Delegates to either single-process or multi-process implementation.
        """
        if executor is None:
            return self._find_best_gap_merge_single_process(clusters, pbar, cache, gap_calculator)
        else:
            return self._find_best_gap_merge_multiprocess(clusters, pbar, cache, gap_calculator, executor, num_threads)
    
    def _find_best_gap_merge_single_process(self, clusters: List[Set[int]], pbar, cache: DistanceCache,
                                           gap_calculator: GapCalculator) -> Tuple[float, int, int, float]:
        """
        Single-process version using simple nested loops - no offset complexity needed.
        """
        n_clusters = len(clusters)
        
        if n_clusters <= 1:
            return float('-inf'), -1, -1, -1.0
        
        # Refresh global caches for current clustering state (same as workers do)
        cache.refresh_global_intra(clusters)
        cache.refresh_global_inter(clusters)
        
        best_gap = float('-inf')
        best_merge_i, best_merge_j = -1, -1
        best_merge_distance = -1.0
        processed_count = 0
        
        # Calculate total pairs for progress tracking
        total_pairs = n_clusters * (n_clusters - 1) // 2
        update_interval = 200  # Update every 200 pairs (~1 second at 200 pairs/sec)
        
        # Simple nested loop approach - natural for single process
        for i in range(n_clusters):
            for j in range(i + 1, n_clusters):
                # Check if merge would exceed max threshold
                merge_distance = gap_calculator.calculate_percentile_cluster_distance(
                    clusters[i], clusters[j], cache
                )
                
                if merge_distance <= self.max_lump:
                    # Calculate gap incrementally
                    try:
                        gap = gap_calculator.calculate_incremental_gap(
                            clusters, i, j, cache
                        )

                        # Update best if this candidate ranks higher
                        if (_merge_candidate_key(gap, merge_distance, self._resolved_tie_break_epsilon) >
                                _merge_candidate_key(best_gap, best_merge_distance, self._resolved_tie_break_epsilon)):
                            best_gap = gap
                            best_merge_i, best_merge_j = i, j
                            best_merge_distance = merge_distance

                    except Exception as e:
                        self.logger.debug(f"Gap calculation failed for merge ({i},{j}): {e}")

                processed_count += 1

                # Update progress bar frequently in single-process mode
                if pbar and processed_count % update_interval == 0:
                    pbar.update(update_interval)
        
        # Final update for any remaining pairs
        if pbar:
            remaining = processed_count % update_interval
            if remaining > 0:
                pbar.update(remaining)
        
        return best_gap, best_merge_i, best_merge_j, best_merge_distance
    
    def _find_best_gap_merge_multiprocess(self, clusters: List[Set[int]], pbar, cache: DistanceCache,
                                         gap_calculator: GapCalculator, executor: ProcessPoolExecutor, 
                                         num_threads: int) -> Tuple[float, int, int, float]:
        """
        Multi-process version using offset-based workload distribution.
        """
        n_clusters = len(clusters)
        
        if n_clusters <= 1:
            return float('-inf'), -1, -1, -1.0
        
        # Calculate total number of pairs
        total_pairs = n_clusters * (n_clusters - 1) // 2
        
        # Convert clusters to lists for serialization to processes
        clusters_list = [list(cluster) for cluster in clusters]
        
        # Distribute work using offset-based approach
        pairs_per_process = total_pairs // num_threads
        remainder_pairs = total_pairs % num_threads
        
        best_gap = float('-inf')
        best_merge_i, best_merge_j = -1, -1
        best_merge_distance = -1.0
        total_processed = 0
        
        # Submit worker tasks with offset-based distribution
        futures = []
        current_offset = 0
        for p in range(num_threads):
            # Give remainder pairs to first few processes
            chunk_size = pairs_per_process + (1 if p < remainder_pairs else 0)
            if chunk_size > 0:  # Only submit non-empty chunks
                worker_args = ('offset', current_offset, chunk_size, clusters_list)
                future = executor.submit(_evaluate_merge_pairs_multiprocess_worker, worker_args)
                futures.append(future)
            current_offset += chunk_size
        
        # Collect results from all workers
        for future in futures:
            try:
                worker_gap, worker_i, worker_j, worker_distance, processed_count = future.result()
                total_processed += processed_count
                if (_merge_candidate_key(worker_gap, worker_distance, self._resolved_tie_break_epsilon) >
                        _merge_candidate_key(best_gap, best_merge_distance, self._resolved_tie_break_epsilon)):
                    best_gap = worker_gap
                    best_merge_i, best_merge_j = worker_i, worker_j
                    best_merge_distance = worker_distance
            except Exception as e:
                self.logger.warning(f"Worker process failed: {e}")
        
        # Update progress bar
        if pbar:
            pbar.update(total_processed)
        
        return best_gap, best_merge_i, best_merge_j, best_merge_distance
    
    
