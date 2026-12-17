"""
Target mode clustering for gapHACk.

This module implements single-target clustering that focuses on growing one cluster
from a seed set of target sequences. This is algorithmically simpler than full
gap-optimized clustering since it reduces to complete linkage with gap evaluation.
"""

import logging
from typing import List, Dict, Tuple, Optional, Set, Union
import numpy as np
from tqdm import tqdm

from .core import UNDEFINED_GAP, GapCalculator
from .distance_providers import DistanceProvider, SubsetDistanceProvider

# A configuration's gap is undefined (None, metrics UNDEFINED_GAP) when it has no pairs on one
# side: the query alone (no pairs within) or every sequence taken in (no pairs between)


def ranked_gap(gap: Optional[float]) -> float:
    """The value a gap competes with when configurations are compared. An undefined gap
    competes as 0: above any negative gap, below any positive one. That is the rule of 0.8.0
    and earlier, kept until the choice on pages without a barcode gap is settled."""
    return 0.0 if gap is None else gap


def shown_gap(gap: Optional[float]) -> str:
    return "undefined" if gap is None else f"{gap:.4f}"


# Gaps closer than this are equal. Distances are mismatches over a length, and the percentiles of
# a gap interpolate in steps of 0.01 to 0.05 of a mismatch, so two different gaps differ by about
# 1e-5 or more (1 / length is 1.7e-3 at 600 bp); the same gap reached by different arithmetic
# differs by about 1e-16. Without a tolerance, rounding could decide a tie the rule gives to the
# larger cluster.
GAP_TIE_TOLERANCE = 1e-12


def widest_gap(gaps: List[float], tolerance: float = GAP_TIE_TOLERANCE) -> int:
    """The position of the widest gap, ties (within ``tolerance``) to the last."""
    best = 0
    for i in range(1, len(gaps)):
        if gaps[i] >= gaps[best] - tolerance:
            best = i
    return best


def prominent_peaks(gaps: List[float], min_gap: float, tolerance: float = GAP_TIE_TOLERANCE) -> List[int]:
    """The positions in ``gaps`` (a gap per candidate, in growth order) of the peaks that make a
    grouping worth showing: a gap of at least ``min_gap``, at least that of the candidate before
    and more than that of the one after (on a plateau, its last), and rising at least ``min_gap``
    above the lowest gap between it and the nearest higher gap on either side (no higher gap on a
    side sets no limit there). As members of one group join, the gap rises until the last of them
    joins; the sizes around the peak repeat the same boundary. Gaps within ``tolerance`` of each
    other are equal."""
    n = len(gaps)
    found = []
    for i, g in enumerate(gaps):
        left = gaps[i - 1] if i > 0 else float('-inf')
        right = gaps[i + 1] if i + 1 < n else float('-inf')
        if not (g >= min_gap and g >= left - tolerance and g > right + tolerance):
            continue
        cols = []
        for step in (-1, 1):
            j, low = i + step, float('inf')
            while 0 <= j < n and gaps[j] <= g + tolerance:
                low = min(low, gaps[j])
                j += step
            if 0 <= j < n:
                cols.append(low)
        if not cols or g - max(cols) >= min_gap:
            found.append(i)
    return found


class TargetModeClustering:
    """
    Target-focused hierarchical agglomerative clustering.
    
    This algorithm grows a single cluster from a seed set of target sequences
    by iteratively merging the closest remaining sequences. The gap calculation
    focuses only on the target cluster vs. all remaining sequences.
    
    This simplifies the optimization problem compared to full gapHACk since
    we only need to track one cluster's growth, making it equivalent to
    complete linkage with gap-based stopping criteria.
    """
    
    def __init__(self, 
                 min_split: float = 0.01,
                 max_lump: float = 0.02,
                 target_percentile: int = 95,
                 show_progress: bool = True,
                 logger: Optional[logging.Logger] = None,
                 presumed_width: Union[float, str, None] = "half",
                 count_identical_once: bool = True,
                 alternative_min_gap: Optional[float] = None,
                 alternatives_max_lump: Optional[float] = None,
                 gap_tie_tolerance: float = GAP_TIE_TOLERANCE):
        """
        Initialize the target mode clustering algorithm.
        
        Args:
            min_split: Minimum distance to split clusters - sequences closer are lumped together
                       (default 1%; 0.5% before 0.8.0)
            max_lump: Maximum distance to lump clusters - sequences farther are kept split
            target_percentile: Which percentile to use for gap optimization and linkage decisions
            show_progress: If True, show progress bars during clustering
            logger: Optional logger instance for output; uses default logging if None
            presumed_width: No query cluster is taken as narrower than this distance, and a
                query alone is taken as this wide, as if a second record of it lay this far
                away. One record, identical records and records closer than this are then
                treated alike. "half" (default): half of min_split. None: the rule of 0.8.0
                and earlier, where a query alone has no gap (it competes as 0).
            count_identical_once: Cluster identical sequences (case ignored) as one, so that
                copies add no weight to the percentiles (default). Needs ``sequences``.
            alternative_min_gap: Also report the other groupings along the growth path that a
                barcode gap of at least this distance marks out (``alternatives`` in the
                returned history; see prominent_peaks): the peaks of the gap among the
                candidate configurations, other than the one chosen, nearest the seeds first.
                None (default): not reported. One mismatch at the median length is what
                gaphack-blast uses.
            alternatives_max_lump: Look for alternatives up to this distance, beyond max_lump
                (default: max_lump). The choice itself never goes beyond max_lump.
            gap_tie_tolerance: Gaps closer than this are equal, so a tie goes to the larger
                cluster as the rule says, not to rounding (default GAP_TIE_TOLERANCE; 0 compares
                them exactly, as before 0.8.1).
        """
        self.min_split = min_split
        self.max_lump = max_lump
        self.target_percentile = target_percentile
        self.show_progress = show_progress
        self.logger = logger or logging.getLogger(__name__)
        if presumed_width == "half":
            presumed_width = min_split / 2
        elif presumed_width is not None and not (isinstance(presumed_width, (int, float))
                                                 and 0 <= presumed_width < float("inf")):
            raise ValueError(f'presumed_width must be a distance >= 0, "half" or None, got {presumed_width!r}')
        self.presumed_width = None if presumed_width is None else float(presumed_width)
        self.count_identical_once = count_identical_once
        if alternative_min_gap is not None and not 0 < alternative_min_gap < float("inf"):
            raise ValueError(f"alternative_min_gap must be a distance > 0, got {alternative_min_gap!r}")
        if alternatives_max_lump is not None and not max_lump <= alternatives_max_lump < float("inf"):
            raise ValueError(f"alternatives_max_lump ({alternatives_max_lump!r}) must be at least max_lump ({max_lump:g})")
        self.alternative_min_gap = alternative_min_gap
        self.alternatives_max_lump = alternatives_max_lump
        if not 0 <= gap_tie_tolerance < float("inf"):
            raise ValueError(f"gap_tie_tolerance must be >= 0, got {gap_tie_tolerance!r}")
        self.gap_tie_tolerance = gap_tie_tolerance
        if min_split > max_lump:
            # Easy to do by lowering max_lump alone: the default min_split is 0.01
            self.logger.warning(f"min_split ({min_split:g}) is above max_lump ({max_lump:g}): every "
                                f"merge within max_lump is then mandatory, with no gap optimization")
        
    def cluster(self, 
               distance_provider: Union[np.ndarray, DistanceProvider], 
               target_indices: List[int],
               sequences: Optional[List[str]] = None) -> Tuple[List[int], List[int], Dict]:
        """
        Perform target mode clustering.
        
        Args:
            distance_provider: Either a distance matrix (np.ndarray) or DistanceProvider instance
            target_indices: List of sequence indices that form the initial seed cluster
            sequences: List of sequences (required if distance_provider is not a DistanceProvider)
        
        The cluster grows one sequence at a time, closest first, until the closest
        remaining sequence is farther than max_lump. The result is the configuration with
        the widest gap (ties to the larger cluster) among those that leave no sequence within
        min_split outside: a configuration is not a candidate when the merge that follows it
        is within min_split. Until 0.8.1 every configuration before the last such merge was
        excluded, including some that left nothing within min_split outside.

        Returns:
            Tuple of (target_cluster, remaining_sequences, clustering_history) where:
            - target_cluster is List[int] of indices in the final target cluster
            - remaining_sequences is List[int] of indices not merged into target cluster
            - clustering_history is Dict containing optimization metrics and history
        """
        # Validate distance provider
        if not isinstance(distance_provider, DistanceProvider):
            raise TypeError(f"distance_provider must be DistanceProvider, got {type(distance_provider)}")

        provider = distance_provider
        if hasattr(provider, 'n'):
            n = provider.n
        elif sequences is not None:
            n = len(sequences)
        else:
            # Determine n from target indices (assumes they represent valid range)
            n = max(target_indices) + 1
        self.logger.debug("Using distance provider for on-demand computation")
        
        # Validate target indices
        for idx in target_indices:
            if idx < 0 or idx >= n:
                raise ValueError(f"Target index {idx} is out of range for distance matrix of size {n}")

        if self.count_identical_once and sequences is not None:
            groups: Dict[str, List[int]] = {}
            for i, sequence in enumerate(sequences[:n]):
                groups.setdefault(sequence.upper(), []).append(i)
            if len(groups) < n:
                return self._cluster_distinct(provider, target_indices, sequences, list(groups.values()), n)
        return self._grow(provider, target_indices, sequences, n)

    def _cluster_distinct(self, provider: DistanceProvider, target_indices: List[int],
                          sequences: List[str], groups: List[List[int]], n: int) -> Tuple[List[int], List[int], Dict]:
        """Cluster one representative of each group of identical sequences (the first, groups in
        order of first appearance), then give each group the place of its representative."""
        representatives = [group[0] for group in groups]
        slot_of = {i: slot for slot, group in enumerate(groups) for i in group}
        seeds = sorted({slot_of[i] for i in target_indices})
        chosen, _, info = self._grow(SubsetDistanceProvider(provider, representatives), seeds,
                                     [sequences[r] for r in representatives], len(groups))
        members = [i for slot in chosen for i in groups[slot]]
        chosen_set = set(members)
        size = sum(len(groups[slot]) for slot in seeds)
        for step in info['gap_history']:
            group = groups[step['merged_sequence']]
            size += len(group)
            step.update(merged_sequence=group[0], merged_group=list(group), target_cluster_size=size,
                        remaining_count=n - size)
        if 'target_cluster' in info['best_config']:
            info['best_config']['target_cluster'] = members
        for alternative in info.get('alternatives', []):
            alternative['target_cluster'] = [i for slot in alternative['target_cluster'] for i in groups[slot]]
        info['distinct_sequences'] = len(groups)
        return members, [i for i in range(n) if i not in chosen_set], info

    def _grow(self, provider: DistanceProvider, target_indices: List[int],
              sequences: Optional[List[str]], n: int) -> Tuple[List[int], List[int], Dict]:
        """The growth path from the seeds and the choice among its configurations."""
        # Initialize target cluster and remaining sequences
        target_cluster = set(target_indices)
        remaining = set(range(n)) - target_cluster
        
        if not remaining:
            self.logger.debug("All sequences are in target set - no clustering needed")
            info = {'best_config': {}, 'gap_history': []}
            if self.alternative_min_gap is not None:
                info['alternatives'] = []
            return list(target_cluster), [], info
        
        # Note: we don't need to ensure all pairwise distances in target cluster are precomputed
        # since target clustering uses lazy distance calculation and gets distances on-demand
        
        # Initialize gap calculation (we'll create DistanceCache on-demand when needed)
        gap_calculator = GapCalculator(self.target_percentile)

        # Configurations along the growth path, as the number of merges after the seeds. Growth
        # stops at max_lump, or at alternatives_max_lump when alternatives are looked for farther;
        # the configurations after the first merge beyond max_lump are only alternatives.
        order: List[int] = []
        configs: List[Dict] = []
        ceiling = max(self.max_lump, self.alternatives_max_lump or self.max_lump)
        within_last = None          # the last configuration before the first merge beyond max_lump

        def configuration(merges, gap, merge_distance, metrics):
            return {'merges': merges, 'gap_size': gap, 'merge_distance': merge_distance,
                    'gap_metrics': metrics}

        # Calculate initial gap
        initial_gap_metrics = self._calculate_target_gap_metrics(
            target_cluster, remaining, provider, gap_calculator
        )
        current_gap = initial_gap_metrics[f'p{self.target_percentile}']['gap_size']
        configs.append(configuration(0, current_gap, 0.0, initial_gap_metrics))

        self.logger.debug(f"Target mode clustering: initial cluster size {len(target_cluster)}, "
                        f"remaining {len(remaining)} sequences")

        gap_history = []
        step = 0

        # Create progress bar for merging phase
        pbar = None
        if self.show_progress:
            pbar = tqdm(total=len(remaining),
                       desc="Target clustering",
                       unit=" merges")
            pbar.set_postfix({
                "target_size": len(target_cluster),
                "remaining": len(remaining),
                "gap": shown_gap(current_gap)
            })

        # Main clustering loop: grow target cluster by adding closest sequences
        try:
            while remaining:
                # Find closest sequence to target cluster
                closest_seq, closest_distance = self._find_closest_to_target(
                    target_cluster, remaining, provider
                )
                if sequences is not None:
                    sequence = sequences[closest_seq]
                    self.logger.debug(f"Target sequence: {sequence[:20]}..{len(sequence)-40}..{sequence[-20:]}")

                if closest_distance > self.max_lump and within_last is None:
                    within_last = len(configs) - 1
                # Stop if closest sequence exceeds the ceiling (beyond clustering range)
                if closest_distance > ceiling:
                    self.logger.debug(f"Stopping: closest distance {closest_distance:.4f} exceeds max_lump {ceiling}")
                    break

                if closest_distance <= self.min_split:
                    merge_reason = f"mandatory (distance {closest_distance:.4f} <= min_split {self.min_split})"
                    self.logger.debug(f"Not a candidate: the configuration of {len(target_cluster)} "
                                      f"sequences leaves out a sequence within min_split")
                elif within_last is None:
                    merge_reason = f"gap-optimized exploration (distance {closest_distance:.4f} between min_split {self.min_split} and max_lump {self.max_lump})"
                else:
                    merge_reason = f"alternatives only (distance {closest_distance:.4f} beyond max_lump {self.max_lump})"

                self.logger.debug(f"Merge decision for distance {closest_distance:.4f}: {merge_reason}")

                # Add sequence to target cluster
                target_cluster.add(closest_seq)
                remaining.remove(closest_seq)
                order.append(closest_seq)

                # Calculate gap for this configuration
                if remaining:  # Only calculate gap if there are still remaining sequences
                    gap_metrics = self._calculate_target_gap_metrics(
                        target_cluster, remaining, provider, gap_calculator
                    )
                    current_gap = gap_metrics[f'p{self.target_percentile}']['gap_size']
                    gap_data = gap_metrics[f'p{self.target_percentile}']
                    if current_gap is not None:
                        self.logger.debug(f"Gap: {current_gap:.4f} (intra_p{self.target_percentile}={gap_data['intra_upper']:.4f}, "
                                        f"inter_p{100-self.target_percentile}={gap_data['inter_lower']:.4f})")
                else:
                    # No remaining sequences - gap is undefined
                    gap_metrics = {f'p{p}': dict(UNDEFINED_GAP) for p in (self.target_percentile, 100, 95, 90)}
                    current_gap = None

                # Record history
                entry = {
                    'step': step,
                    'target_cluster_size': len(target_cluster),
                    'remaining_count': len(remaining),
                    'merge_distance': float(closest_distance),
                    'gap_size': None if current_gap is None else float(current_gap),
                    'gap_exists': current_gap is not None and current_gap > GAP_TIE_TOLERANCE,
                    'merged_sequence': int(closest_seq),
                    'merge_reason': merge_reason
                }
                if within_last is not None:
                    entry['beyond_max_lump'] = True
                gap_history.append(entry)
                configs.append(configuration(len(order), current_gap, float(closest_distance), gap_metrics))

                step += 1

                # Update progress bar
                if pbar:
                    pbar.update(1)
                    pbar.set_postfix({
                        "target_size": len(target_cluster),
                        "remaining": len(remaining),
                        "gap": shown_gap(current_gap)
                    })

        finally:
            if pbar:
                pbar.close()

        if within_last is None:
            within_last = len(configs) - 1
        # A configuration is a candidate unless the merge that follows it is within min_split:
        # growth always takes the closest remaining sequence, so that merge is the nearest
        # sequence left outside, and sequences within min_split always belong together. Full
        # gapHACk gives the same guarantee by making every merge within min_split first. When
        # growth ends nothing within min_split of the last configuration is left outside.
        last = len(configs) - 1
        candidates = [k for k in range(last + 1)
                      if k == last or configs[k + 1]['merge_distance'] > self.min_split]
        # Among the candidates within max_lump the widest gap wins, ties to the larger cluster
        within = [k for k in candidates if k <= within_last]
        chosen_k = within[widest_gap([ranked_gap(configs[k]['gap_size']) for k in within],
                                     self.gap_tie_tolerance)]
        best_config = configs[chosen_k]
        members_of = lambda k: list(set(target_indices) | set(order[:configs[k]['merges']]))
        chosen = set(members_of(chosen_k))

        # Report results
        self.logger.debug(f"Target clustering complete. Best gap: {shown_gap(best_config['gap_size'])}")
        self.logger.debug(f"Final target cluster: {len(chosen)} sequences, "
                        f"remaining: {n - len(chosen)} sequences")

        # Convert to lists for return
        final_target_cluster = list(chosen)
        final_remaining_sequences = [i for i in range(n) if i not in chosen]

        info = {
            'best_config': {
                'target_cluster': final_target_cluster,
                # None when the chosen configuration's gap is undefined (see UNDEFINED_GAP)
                'gap_size': None if best_config['gap_size'] is None else float(best_config['gap_size']),
                'merge_distance': float(best_config['merge_distance']),
                'gap_percentile': int(self.target_percentile),
                'gap_metrics': best_config['gap_metrics']
            },
            'gap_history': gap_history
        }
        if self.alternative_min_gap is not None:
            gaps = [ranked_gap(configs[k]['gap_size']) for k in candidates]
            alternatives = []
            for i in prominent_peaks(gaps, self.alternative_min_gap, self.gap_tie_tolerance):
                k = candidates[i]
                if k == chosen_k:
                    continue
                config = configs[k]
                alternatives.append({
                    'target_cluster': members_of(k),
                    'gap_size': None if config['gap_size'] is None else float(config['gap_size']),
                    'gap_metrics': config['gap_metrics'],
                    'merge_distance': float(config['merge_distance']),
                    'relation': 'inside' if k < chosen_k else 'around',
                    'beyond_max_lump': k > within_last,
                })
            info['alternatives'] = alternatives
        return final_target_cluster, final_remaining_sequences, info

    def _find_closest_to_target(self, target_cluster: Set[int], remaining: Set[int],
                               distance_provider: DistanceProvider) -> Tuple[int, float]:
        """
        Find the sequence in remaining that is closest to the target cluster.
        Uses target_percentile linkage distance (consistent with gap calculation percentiles).

        Args:
            target_cluster: Set of indices in current target cluster
            remaining: Set of indices of remaining sequences
            distance_provider: Provider for distance calculations

        Returns:
            Tuple of (closest_sequence_index, linkage_distance_to_cluster)
        """
        closest_seq = -1
        min_distance = float('inf')

        for seq_idx in remaining:
            # Get distances from this sequence to all target cluster members
            distances_to_cluster = distance_provider.get_distances_from_sequence(seq_idx, target_cluster)

            # Calculate linkage distance to target cluster using configured percentile
            import numpy as np

            cluster_distances = list(distances_to_cluster.values())
            linkage_distance = np.percentile(cluster_distances, self.target_percentile)

            # Track minimum linkage distance
            if linkage_distance < min_distance:
                min_distance = linkage_distance
                closest_seq = seq_idx
        
        return closest_seq, min_distance
    
    def _calculate_target_gap_metrics(self, target_cluster: Set[int], remaining: Set[int],
                                     distance_provider: DistanceProvider, gap_calculator: GapCalculator) -> Dict:
        """
        Calculate gap metrics for target cluster vs remaining sequences.

        Args:
            target_cluster: Set of indices in target cluster
            remaining: Set of indices of remaining sequences
            distance_provider: Provider for distance calculations
            gap_calculator: Gap calculation utility

        Returns:
            Dict with gap metrics at different percentiles
        """
        if not remaining:
            # No remaining sequences - gap is undefined
            return {f'p{p}': dict(UNDEFINED_GAP) for p in (self.target_percentile, 100, 95, 90)}

        # Get intra-cluster distances (within target cluster)
        intra_distances = []
        target_list = list(target_cluster)

        for i in range(len(target_list)):
            for j in range(i + 1, len(target_list)):
                distance = distance_provider.get_distance(target_list[i], target_list[j])
                intra_distances.append(distance)

        # Get inter-cluster distances (from target cluster to remaining sequences)
        inter_distances = []
        remaining_list = list(remaining)
        for target_idx in target_list:
            for remaining_idx in remaining_list:
                distance = distance_provider.get_distance(target_idx, remaining_idx)
                inter_distances.append(distance)

        # Sort distances for gap calculation
        sorted_intra = sorted(intra_distances) if intra_distances else []
        sorted_inter = sorted(inter_distances) if inter_distances else []

        # Debug: Log distance distributions when inter_p5 might be 0
        if sorted_inter and len(target_cluster) >= 2:
            zero_inter_count = sum(1 for d in sorted_inter if d == 0.0)
            if zero_inter_count > 0:
                self.logger.debug(f"Distance debug: {zero_inter_count}/{len(sorted_inter)} inter-cluster distances = 0.0")
                self.logger.debug(f"Inter distances range: min={min(sorted_inter):.4f}, max={max(sorted_inter):.4f}")
                if len(sorted_intra) > 0:
                    self.logger.debug(f"Intra distances range: min={min(sorted_intra):.4f}, max={max(sorted_intra):.4f}")

# Detailed distance debugging removed - issue identified as complete vs average linkage

        if self.presumed_width is not None and sorted_inter:
            # No cluster narrower than the presumed width; a lone sequence is exactly that wide
            w = self.presumed_width
            result = {}
            for p in sorted({100, 95, 90, self.target_percentile}):
                metrics = gap_calculator._calculate_single_percentile_gap(sorted_intra or [0.0], sorted_inter, p)
                upper = max(metrics['intra_upper'], w) if sorted_intra else w
                lower = metrics['inter_lower']
                gap = lower - upper
                result[f'p{p}'] = {'gap_exists': bool(gap > GAP_TIE_TOLERANCE), 'gap_size': float(gap),
                                   'intra_upper': float(upper), 'inter_lower': float(lower)}
            return result

        # Handle edge cases where we don't have enough distances
        if not sorted_intra or not sorted_inter:
            # A single-sequence cluster, or no remaining sequences: the gap is undefined
            result = {f'p{p}': dict(UNDEFINED_GAP) for p in (100, 95, 90, self.target_percentile)}
        else:
            # Calculate gap metrics at different percentiles
            percentiles = [100, 95, 90, self.target_percentile]
            result = {}

            for p in percentiles:
                gap_metrics = gap_calculator._calculate_single_percentile_gap(sorted_intra, sorted_inter, p)
                result[f'p{p}'] = gap_metrics

        return result

