"""
Cluster refinement algorithms for iterative neighborhood-based refinement.

This module implements scope-limited refinement using full gapHACk to optimize
cluster boundaries through iterative refinement of local neighborhoods.
"""

import logging
import copy
import warnings
import json
import datetime
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Tuple, Set, Optional, Union
import numpy as np
from sklearn.metrics import adjusted_mutual_info_score

from .cluster_graph import ClusterGraph
from .core import PREVIOUS_GAP_RULES
from .distance_providers import DistanceProvider
from .gap_histogram import HistogramGapClustering
from .refinement_types import ProcessingStageInfo, ClusterIDGenerator
from .utils import calculate_distance_matrix

logger = logging.getLogger("gaphack.refine")


# Convergence metrics configuration
# Number of nearest neighbor clusters to use for inter-cluster distance calculation
# Higher K provides more robust estimates but increases computation
CONVERGENCE_METRICS_K_NEIGHBORS = 3

# Cache for per-cluster gap computations used in convergence tracking
# Key: (frozenset(cluster_headers), tuple(sorted(frozenset(neighbor_headers))), target_percentile)
# Value: gap value (float)
_convergence_metrics_cache: Dict[Tuple[frozenset, Tuple[frozenset, ...], int], float] = {}


# A scope's best global gap at or below this counts as no barcode gap (distances are
# mismatches / length, so a real gap is at least thousands of times larger)
NO_GAP_TOLERANCE = 1e-12


def content_ranks(headers: List[str], sequences: List[str]) -> Dict[str, int]:
    """Rank every header by its sequence, then by its name.

    Refinement settles every ordering choice with these ranks (scope row order, the numbering
    of new clusters, which seed or neighbour goes first), so its result depends on what the
    sequences are and not on what they are called, how the input is ordered or how its
    clusters are numbered. The name decides only between identical sequences, which are
    interchangeable.
    """
    order = sorted(range(len(headers)), key=lambda i: (sequences[i].upper(), headers[i]))
    return {headers[i]: rank for rank, i in enumerate(order)}


def cluster_ranks(clusters: Dict[str, List[str]], header_order: Dict[str, int]) -> Dict[str, int]:
    """Each cluster's place in content order: the lowest rank among its members."""
    return {cid: min((header_order[h] for h in members), default=len(header_order))
            for cid, members in clusters.items()}


def compute_convergence_metrics(
    clusters: Dict[str, List[str]],
    proximity_graph: 'ClusterGraph',
    sequences: List[str],
    headers: List[str],
    target_percentile: int = 95,
    show_progress: bool = True
) -> Dict[str, float]:
    """Compute convergence metrics across all clusters for refinement tracking.

    Calculates per-cluster barcode gaps using K nearest neighbor clusters for
    inter-cluster distances, then aggregates into summary metrics. This provides
    a quality metric for tracking refinement convergence.

    Creates MSA-based distance providers for each cluster's minimal scope
    (cluster + K neighbors) to avoid cost-prohibitive global MSA.

    Note: This is different from --gap-method global vs local. This function
    computes per-cluster gaps (similar to local method) and aggregates them
    for convergence tracking across the entire clustering.

    Args:
        clusters: Dict mapping cluster_id -> list of sequence headers
        proximity_graph: K-NN graph for finding nearest neighbor clusters
        sequences: Full sequence list
        headers: Full header list (indices must match sequences)
        target_percentile: Percentile for gap calculation (default: 95)
        show_progress: Show progress bar during computation (default: True)

    Returns:
        Dict with convergence metrics:
        - 'mean_gap': Mean gap across all clusters (unweighted)
        - 'weighted_gap': Mean gap weighted by cluster size
        - 'gap_coverage': Fraction of clusters with positive gap
        - 'gap_coverage_sequences': Fraction of sequences in positive-gap clusters
    """
    from .distance_providers import MSACachedDistanceProvider
    from tqdm import tqdm

    # Map headers to indices
    header_to_idx = {h: i for i, h in enumerate(headers)}

    # Track per-cluster gaps and sizes
    per_cluster_gaps = []
    per_cluster_sizes = []
    positive_gap_clusters = 0
    positive_gap_sequences = 0
    total_sequences = 0

    # Track clusters with issues for debugging
    nan_gap_count = 0
    skipped_no_neighbors = 0
    cache_hits = 0
    cache_misses = 0

    cluster_iter = tqdm(clusters.items(), desc="Computing convergence metrics", unit="cluster", disable=not show_progress)

    for cluster_id, cluster_headers in cluster_iter:
        cluster_size = len(cluster_headers)
        total_sequences += cluster_size

        # Get K nearest neighbor clusters
        k_nearest = proximity_graph.get_k_nearest_neighbors(cluster_id, CONVERGENCE_METRICS_K_NEIGHBORS)

        # Build minimal scope: cluster + K neighbors
        scope_headers = list(cluster_headers)  # Start with current cluster
        neighbor_cluster_ids = []

        for neighbor_id, _ in k_nearest:
            if neighbor_id in clusters:
                neighbor_cluster_ids.append(neighbor_id)
                scope_headers.extend(clusters[neighbor_id])

        # Skip if no neighbors found
        if not neighbor_cluster_ids:
            skipped_no_neighbors += 1
            logger.debug(f"Cluster {cluster_id} has no neighbors for gap calculation")
            continue

        # Check cache before expensive MSA computation
        cache_key = (
            frozenset(cluster_headers),
            tuple(sorted(frozenset(clusters[nid]) for nid in neighbor_cluster_ids)),
            target_percentile
        )

        if cache_key in _convergence_metrics_cache:
            # Cache hit - reuse computed gap
            gap = _convergence_metrics_cache[cache_key]
            cache_hits += 1

            # Track statistics
            per_cluster_gaps.append(gap)
            per_cluster_sizes.append(cluster_size)

            if gap > 0:
                positive_gap_clusters += 1
                positive_gap_sequences += cluster_size

            continue  # Skip expensive computation

        # Cache miss - need to compute gap
        cache_misses += 1

        # Create scoped MSA-based distance provider for this cluster + neighbors
        scope_sequences = [sequences[header_to_idx[h]] for h in scope_headers]
        scope_distance_provider = MSACachedDistanceProvider(scope_sequences, scope_headers)

        # Build local header-to-scope-index mapping
        scope_header_to_idx = {h: i for i, h in enumerate(scope_headers)}

        # 1. Compute intra-cluster distances
        intra_distances = []
        if cluster_size > 1:
            # All pairwise distances within cluster
            for i in range(len(cluster_headers)):
                for j in range(i + 1, len(cluster_headers)):
                    scope_i = scope_header_to_idx[cluster_headers[i]]
                    scope_j = scope_header_to_idx[cluster_headers[j]]
                    dist = scope_distance_provider.get_distance(scope_i, scope_j)
                    # Filter out NaN distances
                    if not np.isnan(dist):
                        intra_distances.append(dist)

        # Singleton case: intra = 0 (perfect cohesion)
        if not intra_distances:
            intra_upper = 0.0
        else:
            intra_upper = np.percentile(intra_distances, target_percentile)
            # Check for NaN in percentile result
            if np.isnan(intra_upper):
                logger.warning(f"Cluster {cluster_id}: NaN intra_upper from {len(intra_distances)} distances")
                intra_upper = 0.0

        # 2. Compute inter-cluster distances to K nearest neighbors
        inter_distances = []

        for neighbor_id in neighbor_cluster_ids:
            neighbor_headers = clusters[neighbor_id]

            # All pairwise distances between clusters
            for cluster_h in cluster_headers:
                for neighbor_h in neighbor_headers:
                    scope_i = scope_header_to_idx[cluster_h]
                    scope_j = scope_header_to_idx[neighbor_h]
                    dist = scope_distance_provider.get_distance(scope_i, scope_j)
                    # Filter out NaN distances
                    if not np.isnan(dist):
                        inter_distances.append(dist)

        # Compute inter-cluster lower bound
        if not inter_distances:
            logger.debug(f"Cluster {cluster_id} has no valid inter-cluster distances")
            continue

        inter_lower = np.percentile(inter_distances, 100 - target_percentile)

        # Check for NaN in percentile result
        if np.isnan(inter_lower):
            logger.warning(f"Cluster {cluster_id}: NaN inter_lower from {len(inter_distances)} distances")
            continue

        # 3. Compute gap for this cluster
        gap = inter_lower - intra_upper

        # Final NaN check
        if np.isnan(gap):
            nan_gap_count += 1
            logger.warning(f"Cluster {cluster_id}: NaN gap (intra={intra_upper:.4f}, inter={inter_lower:.4f})")
            continue

        # Store in cache for future iterations
        _convergence_metrics_cache[cache_key] = gap

        per_cluster_gaps.append(gap)
        per_cluster_sizes.append(cluster_size)

        if gap > 0:
            positive_gap_clusters += 1
            positive_gap_sequences += cluster_size

    # Log debug statistics if there were issues
    if nan_gap_count > 0 or skipped_no_neighbors > 0:
        logger.info(f"Convergence metrics computation: skipped {skipped_no_neighbors} clusters (no neighbors), "
                   f"{nan_gap_count} clusters (NaN gaps)")

    # Aggregate into global metrics
    if not per_cluster_gaps:
        # No gaps computed - return zeros
        logger.warning("No valid gaps computed - all clusters skipped")
        return {
            'mean_gap': 0.0,
            'weighted_gap': 0.0,
            'gap_coverage': 0.0,
            'gap_coverage_sequences': 0.0
        }

    mean_gap = np.mean(per_cluster_gaps)
    weighted_gap = np.average(per_cluster_gaps, weights=per_cluster_sizes)
    gap_coverage = positive_gap_clusters / len(per_cluster_gaps)
    gap_coverage_sequences = positive_gap_sequences / total_sequences if total_sequences > 0 else 0.0

    # Final sanity check for NaN in aggregated metrics
    if np.isnan(mean_gap) or np.isnan(weighted_gap):
        logger.error(f"NaN in final metrics! mean_gap={mean_gap}, weighted_gap={weighted_gap}, "
                    f"gaps computed: {len(per_cluster_gaps)}")

    return {
        'mean_gap': float(mean_gap),
        'weighted_gap': float(weighted_gap),
        'gap_coverage': float(gap_coverage),
        'gap_coverage_sequences': float(gap_coverage_sequences)
    }


def compute_scope_convergence_metrics(
    output_clusters: Dict[str, List[str]],
    scope_cluster_ids: List[str],
    distance_matrix: np.ndarray,
    scope_headers: List[str],
    target_percentile: int = 95,
    max_neighbors: int = 3,
    max_lump: Optional[float] = None
) -> Dict[str, Dict[str, float]]:
    """Compute convergence metrics for output clusters using precomputed distance matrix.

    This function reuses the distance matrix already computed during refinement to
    calculate per-cluster gaps without requiring additional MSA computations.

    Finds K nearest neighbors within the scope using the distance matrix directly,
    since output clusters have new IDs that don't exist in the proximity graph yet.

    Args:
        output_clusters: Clusters produced by refinement (cluster_id -> headers)
        scope_cluster_ids: All cluster IDs in the refinement scope (not used, kept for compatibility)
        distance_matrix: Precomputed distance matrix for scope sequences
        scope_headers: Headers for sequences in scope (indices match distance_matrix)
        target_percentile: Percentile for gap calculation (default: 95)
        max_neighbors: Maximum number of neighbor clusters to use (default: 3)
        max_lump: Maximum lump threshold, used as inter-cluster estimate when no neighbors exist (default: None)

    Returns:
        Dict mapping cluster_id -> {gap, intra_upper, inter_lower, cluster_size, num_neighbors}
    """
    header_to_scope_idx = {h: i for i, h in enumerate(scope_headers)}
    per_cluster_metrics = {}

    # Build mapping of output clusters in scope
    output_cluster_headers_in_scope = {}
    for cluster_id, cluster_headers in output_clusters.items():
        headers_in_scope = [h for h in cluster_headers if h in header_to_scope_idx]
        if headers_in_scope:
            output_cluster_headers_in_scope[cluster_id] = headers_in_scope

    for cluster_id, cluster_headers in output_cluster_headers_in_scope.items():
        cluster_size = len(cluster_headers)

        # Get indices in distance matrix for this cluster
        cluster_indices = [header_to_scope_idx[h] for h in cluster_headers]

        # 1. Compute intra-cluster distances
        intra_distances = []
        if len(cluster_indices) > 1:
            for i in range(len(cluster_indices)):
                for j in range(i + 1, len(cluster_indices)):
                    idx1, idx2 = cluster_indices[i], cluster_indices[j]
                    dist = distance_matrix[idx1, idx2]
                    if not np.isnan(dist):
                        intra_distances.append(dist)

        # Singleton case: intra = 0 (perfect cohesion)
        if not intra_distances:
            intra_upper = 0.0
        else:
            intra_upper = np.percentile(intra_distances, target_percentile)
            if np.isnan(intra_upper):
                intra_upper = 0.0

        # 2. Find neighbor clusters within scope
        # Since output clusters have new IDs that don't exist in proximity graph yet,
        # we use distance matrix to find K nearest neighbors within the scope

        # Compute distances from this cluster to all other clusters in scope
        cluster_to_other_distances = []
        for other_id in output_cluster_headers_in_scope.keys():
            if other_id == cluster_id:
                continue  # Skip self

            other_headers = output_cluster_headers_in_scope[other_id]
            other_indices = [header_to_scope_idx[h] for h in other_headers]

            # Compute minimum distance between this cluster and other cluster
            min_dist = float('inf')
            for cluster_idx in cluster_indices:
                for other_idx in other_indices:
                    dist = distance_matrix[cluster_idx, other_idx]
                    if not np.isnan(dist) and dist < min_dist:
                        min_dist = dist

            if min_dist != float('inf'):
                cluster_to_other_distances.append((other_id, min_dist))

        # Sort by distance and select K nearest
        cluster_to_other_distances.sort(key=lambda x: x[1])
        neighbor_cluster_ids = [
            other_id for other_id, _ in cluster_to_other_distances[:max_neighbors]
        ]

        if not neighbor_cluster_ids:
            # No neighbors available - use max_lump as conservative estimate if provided
            if max_lump is not None:
                inter_lower = max_lump
                logger.debug(f"Cluster {cluster_id}: no neighbors in scope, using max_lump={max_lump:.4f} as inter-cluster estimate")
            else:
                # No max_lump provided - skip this cluster
                logger.debug(f"Cluster {cluster_id}: no neighbors in scope and no max_lump provided, skipping")
                continue
        else:
            # 3. Compute inter-cluster distances to selected neighbors
            inter_distances = []
            for neighbor_id in neighbor_cluster_ids:
                neighbor_headers = output_cluster_headers_in_scope[neighbor_id]
                neighbor_indices = [header_to_scope_idx[h] for h in neighbor_headers]

                for cluster_idx in cluster_indices:
                    for neighbor_idx in neighbor_indices:
                        dist = distance_matrix[cluster_idx, neighbor_idx]
                        if not np.isnan(dist):
                            inter_distances.append(dist)

            if not inter_distances:
                logger.debug(f"Cluster {cluster_id}: no valid inter-cluster distances")
                continue

            inter_lower = np.percentile(inter_distances, 100 - target_percentile)
            if np.isnan(inter_lower):
                logger.debug(f"Cluster {cluster_id}: NaN inter_lower")
                continue

        # 4. Compute gap
        gap = inter_lower - intra_upper

        per_cluster_metrics[cluster_id] = {
            'gap': float(gap),
            'intra_upper': float(intra_upper),
            'inter_lower': float(inter_lower),
            'cluster_size': cluster_size,
            'num_neighbors': len(neighbor_cluster_ids)
        }

    return per_cluster_metrics


def aggregate_convergence_metrics(
    per_cluster_metrics: Dict[str, Dict[str, float]]
) -> Dict[str, float]:
    """Aggregate per-cluster metrics into summary statistics.

    Args:
        per_cluster_metrics: Dict mapping cluster_id -> metric dict with keys:
            - gap: barcode gap value
            - cluster_size: number of sequences in cluster
            - (other fields ignored for aggregation)

    Returns:
        Summary metrics:
        - mean_gap: Unweighted mean gap across clusters
        - weighted_gap: Mean gap weighted by cluster size
        - gap_coverage: Fraction of clusters with positive gap
        - gap_coverage_sequences: Fraction of sequences in positive-gap clusters
        - clusters_with_metrics: Number of clusters with computed metrics
    """
    if not per_cluster_metrics:
        logger.warning("No cluster metrics to aggregate")
        return {
            'mean_gap': 0.0,
            'weighted_gap': 0.0,
            'gap_coverage': 0.0,
            'gap_coverage_sequences': 0.0,
            'clusters_with_metrics': 0
        }

    gaps = []
    sizes = []
    positive_gap_clusters = 0
    positive_gap_sequences = 0
    total_sequences = 0

    for cluster_id, metrics in per_cluster_metrics.items():
        gap = metrics['gap']
        size = metrics['cluster_size']

        gaps.append(gap)
        sizes.append(size)
        total_sequences += size

        if gap > 0:
            positive_gap_clusters += 1
            positive_gap_sequences += size

    mean_gap = np.mean(gaps)
    weighted_gap = np.average(gaps, weights=sizes)
    gap_coverage = positive_gap_clusters / len(gaps)
    gap_coverage_sequences = positive_gap_sequences / total_sequences if total_sequences > 0 else 0.0

    return {
        'mean_gap': float(mean_gap),
        'weighted_gap': float(weighted_gap),
        'gap_coverage': float(gap_coverage),
        'gap_coverage_sequences': float(gap_coverage_sequences),
        'clusters_with_metrics': len(per_cluster_metrics)
    }


def compute_ami_for_refinement(input_clusters: Set[str], output_clusters: Dict[str, List[str]],
                                all_clusters: Dict[str, List[str]]) -> float:
    """Compute adjusted mutual information between input and output clusters.

    Args:
        input_clusters: Set of input cluster IDs
        output_clusters: Dict of output cluster_id -> headers
        all_clusters: Dict containing all clusters (for looking up input clusters)

    Returns:
        AMI score (0-1, where 1 is perfect agreement)
    """
    # Collect all headers involved
    all_headers = set()
    input_members = 0
    for cid in input_clusters:
        if cid in all_clusters:
            all_headers.update(all_clusters[cid])
            input_members += len(all_clusters[cid])

    # Input clusters that share a sequence are not a partition. They agree with the output only
    # if the output is the same clusters; any partition of them is a change, and has to be
    # applied to resolve the conflict. Labels cannot express the overlap: the shared sequence
    # would take the label of whichever cluster was visited last, an arbitrary order
    if input_members != len(all_headers):
        before = {frozenset(all_clusters[cid]) for cid in input_clusters if cid in all_clusters}
        after = {frozenset(headers) for headers in output_clusters.values()}
        return 1.0 if before == after else 0.0

    for headers in output_clusters.values():
        all_headers.update(headers)

    if len(all_headers) < 2:
        return 1.0  # Perfect agreement for trivial cases

    # Create sorted header list for consistent indexing
    header_list = sorted(all_headers)
    header_to_idx = {h: i for i, h in enumerate(header_list)}

    # Create label arrays
    input_labels = np.full(len(header_list), -1, dtype=int)
    output_labels = np.full(len(header_list), -1, dtype=int)

    # Assign input cluster labels
    for cluster_idx, cid in enumerate(sorted(input_clusters)):
        if cid in all_clusters:
            for header in all_clusters[cid]:
                if header in header_to_idx:
                    input_labels[header_to_idx[header]] = cluster_idx

    # Assign output cluster labels
    for cluster_idx, (_, headers) in enumerate(output_clusters.items()):
        for header in headers:
            if header in header_to_idx:
                output_labels[header_to_idx[header]] = cluster_idx

    # Only compute AMI for sequences present in both
    valid_mask = (input_labels >= 0) & (output_labels >= 0)
    if valid_mask.sum() < 2:
        return 1.0  # Perfect agreement if too few sequences

    valid_input = input_labels[valid_mask]
    valid_output = output_labels[valid_mask]

    # Identical partitions are reported as exactly 1.0. sklearn's AMI is not guaranteed
    # to return exactly 1.0 for them (it can return e.g. 1.0000000000000002), and the
    # refinement loop tests for == 1.0 to decide that clustering has converged.
    # Two labelings describe the same partition iff every input label maps to exactly
    # one output label and vice versa.
    n_pairs = len(set(zip(valid_input.tolist(), valid_output.tolist())))
    if n_pairs == len(set(valid_input.tolist())) == len(set(valid_output.tolist())):
        return 1.0

    # Suppress sklearn warning about many clusters looking like regression
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
        return adjusted_mutual_info_score(valid_input, valid_output)


def checkpoint_iteration(
    iteration: int,
    current_clusters: Dict[str, List[str]],
    sequences: List[str],
    headers: List[str],
    header_mapping: Dict[str, str],
    sequence_recluster_count: Dict[str, int],
    converged_scopes: Set[frozenset],
    iteration_stats: Dict,
    timing: Dict,
    base_output_dir: Path
) -> Path:
    """Checkpoint current iteration state to timestamped directory.

    Creates a complete snapshot of the current iteration that can be:
    - Loaded for post-mortem analysis
    - Used as input for resuming refinement

    Args:
        iteration: Current iteration number
        current_clusters: Current cluster assignments
        sequences: Full sequence list
        headers: Full header list
        header_mapping: Dict mapping sequence ID to full header (ID + description)
        sequence_recluster_count: Per-sequence reclustering counts
        converged_scopes: Set of converged scope signatures
        iteration_stats: Summary statistics for this iteration
        timing: Timing information for this iteration
        base_output_dir: Base output directory (parent of timestamped directories)

    Returns:
        Path to checkpoint directory
    """
    # Import here to avoid circular dependency
    from .refine_cli import write_output_clusters

    # Create timestamped directory with iteration suffix
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_dir = base_output_dir / f"{timestamp}_iter{iteration:03d}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Write cluster FASTA files (reuse existing function)
    write_output_clusters(
        clusters=current_clusters,
        sequences=sequences,
        headers=headers,
        unassigned_headers=[],  # Don't checkpoint unassigned
        output_dir=checkpoint_dir,
        header_mapping=header_mapping,
        renumber=False  # Keep IDs stable across iterations
    )

    # Write iteration state
    state = {
        "iteration": iteration,
        "timestamp": timestamp,
        "summary": iteration_stats,
        "reclustering_counts": dict(sequence_recluster_count),
        # Note: converged_scopes omitted - they're a performance optimization
        # that gets rebuilt on resume. Can't reconstruct frozensets from hashes.
        "timing": timing
    }

    state_file = checkpoint_dir / "state.json"
    with open(state_file, 'w') as f:
        json.dump(state, f, indent=2)

    logger.info(f"Checkpointed iteration {iteration} to {checkpoint_dir.name}")
    return checkpoint_dir


class RefinementConfig:
    """Configuration for iterative cluster refinement.

    Controls parameters for neighborhood-based iterative refinement that
    continues until convergence or iteration limit is reached.

    The defaults are those of the gaphack-refine command: context-free pairwise distances, a
    vsearch proximity graph, the hybrid:3 acceptance rule, the fallback cut with its merge,
    the split pass and singleton placement, and scopes of up to 1,000 sequences. They need
    vsearch. ``RefinementConfig.previous_algorithm()`` gives the configuration of releases
    before 0.8.0, which was the default here until then.
    """

    # What the defaults were before 0.8.0, and what previous_algorithm() returns
    PREVIOUS_ALGORITHM = dict(max_full_gaphack_size=300, search_method="blast", distance_method="spoa",
                              accept="all", split_pass=False, placement=False, fallback_cut=False,
                              fallback_merge=False, split_max_size=None, max_iterations=10,
                              presumed_width=False, gap_tie_tolerance=False)

    @classmethod
    def previous_algorithm(cls, **settings) -> "RefinementConfig":
        """The configuration of releases before 0.8.0, with ``settings`` applied on top.

        Per-scope SPOA distances, a BLAST proximity graph, every scope result applied, no
        fallback cut, no final stages, scopes of up to 300 sequences and 10 iterations. It
        takes fractional min_split and max_lump, and needs SPOA and BLAST+, not vsearch.
        """
        return cls(**{**cls.PREVIOUS_ALGORITHM, **settings})

    def __init__(self,
                 max_full_gaphack_size: int = 1000,
                 close_threshold: Optional[float] = None,
                 max_iterations: Optional[int] = None,
                 k_neighbors: int = 20,
                 search_method: str = "vsearch",
                 random_seed: Optional[int] = None,
                 distance_method: str = "affine",
                 accept: str = "hybrid:3",
                 split_pass: bool = True,
                 placement: bool = True,
                 distance_cache: Optional[Path] = None,
                 partial_fraction: Optional[float] = None,
                 fallback_cut: bool = True,
                 split_max_size: Optional[int] = 300,
                 fallback_merge: Optional[bool] = None,
                 num_threads: Optional[int] = None,
                 presumed_width: bool = True,
                 gap_tie_tolerance: bool = True):
        """Initialize refinement configuration.

        Args:
            max_full_gaphack_size: Hard limit for gapHACk input size (default: 1000)
            close_threshold: Distance threshold for finding nearby clusters (default: max_lump)
            max_iterations: Maximum refinement iterations. Default: 100, or 10 with
                accept="all". A run with an acceptance rule settles, but needs the iterations
                to do it (5 to 45 on the ITS test sets), and a run stopped by the limit is not
                near its settled result; without a rule a run may never settle.
            k_neighbors: K-NN graph parameter (default: 20)
            search_method: "vsearch" (default) or "blast" for proximity graph
            random_seed: Ignored. Seeds are taken in a fixed order (fewest reclusterings first,
                then larger clusters, then sequence content), so there is nothing to randomize
            distance_method: Distances inside scopes: "affine" (context-free pairwise, the
                default; see refine_distances) or "spoa" (an MSA per scope)
            accept: Which scope results to keep: "hybrid:N" (default hybrid:3), "improve" or
                "all" (see refine_acceptance)
            split_pass: Run the gap-checked split pass after refinement (see refine_final;
                default on)
            placement: Place singletons after refinement (see refine_final; default on)
            distance_cache: Directory for saved pairwise distances (default: not saved)
            partial_fraction: If set, sequences shorter than this fraction of the median length
                are left out of refinement and placed afterwards (see refine_partials)
            fallback_cut: Cut a scope at the thresholds' fallback cut when no way of splitting
                it shows a barcode gap, instead of keeping the least negative gap (default on).
                Needs mismatch thresholds, and is applied with the global gap only.
            split_max_size: Largest cluster the split pass re-clusters (default 300; None:
                max_full_gaphack_size). The split pass uses the local gap, whose cost grows
                steeply with cluster size.
            fallback_merge: After the fallback cut, merge the scope's clusters that no barcode
                gap separates (see refine_nogap), and report what the cut makes of each final
                cluster (its pieces). Needs fallback_cut, and is on by default whenever the
                cut is.
            num_threads: Worker processes for the pairwise alignments, and threads for the
                searches (default: every core). 0 aligns in this process and searches on one
                thread. Results do not depend on it.
            presumed_width: Take no cluster as narrower than the thresholds' presumed width
                (default on, since 0.8.1; its value is MismatchThresholds.presumed_width): a
                singleton is placed only if no barcode gap separates it from its nearest
                cluster, the split pass tests a lone record like any other part, and the merge
                of clusters without a gap floors their widths. Not applied with fractional
                thresholds. False: the rules of 0.8.0.
            gap_tie_tolerance: Scopes and the split pass take gaps within
                core.GAP_TIE_TOLERANCE as equal, keeping the earlier configuration (default on,
                since 0.8.1), so rounding does not decide a tie. Not applied with fractional
                thresholds. False: gaps compared exactly, the rules of 0.8.0.
        """
        if fallback_merge and not fallback_cut:
            raise ValueError("fallback_merge needs fallback_cut")
        # Left unset, the merge goes with the cut it follows
        self.fallback_merge = fallback_cut if fallback_merge is None else fallback_merge
        if num_threads is not None and num_threads < 0:
            raise ValueError(f"num_threads must be 0 or more, got {num_threads}")
        self.num_threads = num_threads
        self.presumed_width = presumed_width
        self.gap_tie_tolerance = gap_tie_tolerance
        if split_max_size is not None and split_max_size < 1:
            raise ValueError(f"split_max_size must be at least 1, got {split_max_size}")
        self.split_max_size = split_max_size
        if distance_method not in ("spoa", "affine"):
            raise ValueError(f"Unknown distance method {distance_method!r}")
        self.distance_method = distance_method
        self.accept = accept
        self.split_pass = split_pass
        self.placement = placement
        self.distance_cache = distance_cache
        self.partial_fraction = partial_fraction
        self.fallback_cut = fallback_cut
        self.max_full_gaphack_size = max_full_gaphack_size
        self.close_threshold = close_threshold
        if max_iterations is None:
            max_iterations = 10 if accept == "all" else 100
        self.max_iterations = max_iterations
        self.k_neighbors = k_neighbors
        self.search_method = search_method
        self.random_seed = random_seed


# ============================================================================
# Helper Functions for Iterative Refinement
# ============================================================================


def build_refinement_scope(
    seed_clusters: List[str],
    all_clusters: Dict[str, List[str]],
    proximity_graph: ClusterGraph,
    sequences: List[str],
    headers: List[str],
    max_lump: float,
    close_threshold: float,
    config: RefinementConfig,
    header_order: Optional[Dict[str, int]] = None,
    cluster_order: Optional[Dict[str, int]] = None,
    header_index: Optional[Dict[str, int]] = None
) -> Tuple[List[str], List[str], List[str]]:
    """Build refinement scope with distance-based thresholds (not sequence counts).

    Constructs a refinement scope with three components:
    1. Seed clusters (core)
    2. Core scope clusters within max_lump (merge candidates)
    3. Context clusters between max_lump and close_threshold (for inter-cluster distances in gap calculation)

    Uses distance-based thresholds rather than sequence counts to ensure
    density-independent behavior that remains stable as datasets grow.

    Args:
        seed_clusters: Initial cluster(s) to refine (usually 1, could be multiple)
        all_clusters: All available clusters
        proximity_graph: Graph for finding neighbors
        sequences: Full sequence list
        headers: Full header list (indices must match sequences)
        max_lump: Distance threshold for core scope (merge candidates)
        close_threshold: Outer distance threshold for context
        config: Contains max_full_gaphack_size
        header_order: Optional content rank per header (see content_ranks). Scope rows follow
            it; without it they follow the header names
        cluster_order: Optional content rank per cluster (see cluster_ranks), used to order
            neighbours at equal distance
        header_index: Optional header -> position in headers, to avoid rebuilding it per scope

    Returns:
        Tuple of (scope_cluster_ids, core_cluster_ids, scope_sequences, scope_headers)
        where core_cluster_ids excludes context-only clusters.
    """
    max_scope_size = config.max_full_gaphack_size

    # Step 1: Start with seed cluster(s)
    scope_cluster_ids = list(seed_clusters)
    current_size = sum(len(all_clusters[cid]) for cid in scope_cluster_ids if cid in all_clusters)

    if current_size > max_scope_size:
        logger.warning(f"Seed cluster(s) {seed_clusters} have {current_size} sequences, "
                       f"exceeding max_full_gaphack_size ({max_scope_size}). "
                       f"Proceeding without adding neighbors.")

    # Step 2: Collect all neighbors within max_lump from all seeds (core scope - merge candidates)
    core_neighbors = []
    for seed_id in seed_clusters:
        neighbors = proximity_graph.get_neighbors_within_distance(seed_id, max_lump)
        for neighbor_id, distance in neighbors:
            if neighbor_id not in scope_cluster_ids:
                core_neighbors.append((neighbor_id, distance))

    # Deduplicate and sort by distance
    neighbor_dict = {}
    for neighbor_id, distance in core_neighbors:
        if neighbor_id not in neighbor_dict or distance < neighbor_dict[neighbor_id]:
            neighbor_dict[neighbor_id] = distance

    def nearest_first(item):
        # Equal distances are ordered by content, never by cluster id
        neighbor_id, distance = item
        return (distance, cluster_order.get(neighbor_id, 0)) if cluster_order else (distance,)

    neighbors_sorted = sorted(neighbor_dict.items(), key=nearest_first)

    # Step 3: Add core neighbors within max_lump (closest first) up to max_scope_size
    for neighbor_id, distance in neighbors_sorted:
        if neighbor_id not in all_clusters:
            continue
        neighbor_size = len(all_clusters[neighbor_id])
        if current_size + neighbor_size <= max_scope_size:
            scope_cluster_ids.append(neighbor_id)
            current_size += neighbor_size
        else:
            # Can't fit this neighbor - stop adding neighbors
            logger.debug(f"Scope size limit reached while adding core neighbors at distance {distance:.4f}")
            break

    core_cluster_ids = list(scope_cluster_ids)

    # Step 4: Add context clusters between max_lump and close_threshold (for gap calculation)
    context_candidates = []
    for seed_id in seed_clusters:
        # Get all neighbors within close_threshold
        all_neighbors = proximity_graph.get_neighbors_within_distance(seed_id, close_threshold)
        for neighbor_id, distance in all_neighbors:
            # Keep only those beyond max_lump (context zone)
            if (distance > max_lump and
                neighbor_id not in scope_cluster_ids and
                neighbor_id in all_clusters):
                context_candidates.append((neighbor_id, distance))

    # Deduplicate and sort by distance
    context_dict = {}
    for neighbor_id, distance in context_candidates:
        if neighbor_id not in context_dict or distance < context_dict[neighbor_id]:
            context_dict[neighbor_id] = distance

    context_sorted = sorted(context_dict.items(), key=nearest_first)

    # Add context clusters (closest first) up to max_scope_size
    context_added = 0
    for context_id, distance in context_sorted:
        if context_id not in all_clusters:
            continue
        context_size = len(all_clusters[context_id])
        if current_size + context_size <= max_scope_size:
            scope_cluster_ids.append(context_id)
            current_size += context_size
            context_added += 1
        else:
            # Would exceed max size - stop adding context
            break

    # Step 5: Extract sequences and headers for scope
    scope_headers_set = set()
    for cluster_id in scope_cluster_ids:
        if cluster_id in all_clusters:
            scope_headers_set.update(all_clusters[cluster_id])

    # Rows in content order, so the scope's clustering does not depend on header names
    scope_headers = (sorted(scope_headers_set, key=header_order.__getitem__) if header_order
                     else sorted(scope_headers_set))
    header_to_idx = header_index if header_index is not None else {h: i for i, h in enumerate(headers)}
    scope_sequences = [sequences[header_to_idx[h]] for h in scope_headers]

    logger.debug(f"Built scope: {len(scope_cluster_ids)} clusters, "
                f"{len(scope_headers)} sequences, "
                f"seeds={seed_clusters}, "
                f"core_neighbors={len(neighbors_sorted)}, "
                f"context_added={context_added}, "
                f"size={current_size}")

    return scope_cluster_ids, core_cluster_ids, scope_sequences, scope_headers


def apply_full_gaphack_to_scope_with_metadata(scope_sequences: List[str], scope_headers: List[str],
                                              min_split: float = 0.005, max_lump: float = 0.02,
                                              target_percentile: int = 95, cluster_id_generator=None,
                                              quiet: bool = True, gap_method: str = 'global',
                                              alpha: float = 0.0,
                                              return_distance_data: bool = False,
                                              hp_normalize_min_length: int = 6,
                                              tie_break_epsilon: Union[float, str] = "auto",
                                              distance_store=None,
                                              thresholds=None
                                              ) -> Tuple[Dict[str, List[str]], Dict]:
    """Apply full gapHACk clustering to a scope of sequences, returning clusters and metadata.

    Args:
        scope_sequences: Sequences to cluster (in scope order)
        scope_headers: Headers for scope sequences
        min_split: Minimum distance to split clusters
        max_lump: Maximum distance to lump clusters
        target_percentile: Percentile for gap optimization
        cluster_id_generator: Optional cluster ID generator
        quiet: If True, suppress verbose logging (default: True)
        gap_method: Gap calculation method ('global' or 'local')
        alpha: Parsimony parameter for local gap (default: 0.0)
        return_distance_data: If True, include distance matrix in metadata for reuse (default: False)
        distance_store: Optional PairwiseDistanceStore; if given, the scope's distances come
            from it instead of a per-scope SPOA MSA
        thresholds: Optional ResolvedThresholds. If given, its mismatch counts replace
            min_split and max_lump at the scope's normalization length, and its fallback
            cut (if any) applies when the global gap finds no barcode gap in the scope

    Returns:
        Tuple of (cluster_dict, metadata_dict) where metadata includes gap_size, fallback_cut
        (whether the fallback cut decided the result), fallback_merges (how many merges
        followed that cut) and optionally distance_matrix and scope_headers if
        return_distance_data=True
    """
    if distance_store is not None:
        msa_provider = distance_store.scope_provider(scope_headers)
    else:
        # MSA-based provider: one consistent alignment across all sequences in the scope
        from .distance_providers import MSACachedDistanceProvider
        msa_provider = MSACachedDistanceProvider(scope_sequences, scope_headers,
                                                 hp_normalize_min_length=hp_normalize_min_length)

    if thresholds is not None:
        min_split, max_lump = thresholds.scope_cutoffs(msa_provider.normalization_length)
    # Fractional thresholds (RefinementConfig.previous_algorithm()) keep the rules of 0.8.0
    gap_rules = thresholds.gap_rules if thresholds is not None else PREVIOUS_GAP_RULES

    # Build distance matrix from MSA
    distance_matrix = msa_provider.build_distance_matrix()

    # Create a custom logger that suppresses INFO logs if quiet mode is enabled
    if quiet:
        quiet_logger = logging.getLogger(__name__ + ".quiet")
        quiet_logger.setLevel(logging.WARNING)
    else:
        quiet_logger = logger

    # Apply full gapHACk clustering. Scopes are small (at most max_full_gaphack_size, typically
    # tens of sequences), so a process pool per scope costs far more than it saves: each
    # worker re-imports numpy and gaphack under macOS spawn (~0.8 s per scope, vs ~1 ms of
    # clustering for 10 sequences and 0.5 s for 100). Single-process gives identical results.
    # HistogramGapClustering is GapOptimizedClustering with the global gap read from counts of
    # each distinct distance: the same result, without the steep cost of a large scope.
    clusterer = HistogramGapClustering(
        min_split=min_split,
        max_lump=max_lump,
        target_percentile=target_percentile,
        show_progress=False,  # Disable progress for scope-limited clustering
        logger=quiet_logger,
        gap_method=gap_method,
        alpha=alpha,
        tie_break_epsilon=tie_break_epsilon,
        **gap_rules,
        single_process=True
    )

    # Get clustering result with metadata; the scope provider's normalization
    # length lets tie_break_epsilon="auto" derive each scope's own lattice quantum
    final_clusters, singletons, metadata = clusterer.cluster(
        distance_matrix, normalization_length=msa_provider.normalization_length)

    # Without a positive gap, nothing separates the clusters of any partition on the merge path,
    # and gapHACk's choice among them (the least negative gap) is in practice the fast-merge
    # partition: a cut at min_split, which shatters a species wider than that. Cut such a scope
    # at the fallback distance instead. A scope that merged into one cluster stays whole.
    used_fallback = False
    fallback_merges = 0
    fallback_cutoff = (thresholds.scope_fallback_cutoff(msa_provider.normalization_length)
                       if thresholds is not None else None)
    if fallback_cutoff is not None and gap_method == 'global':
        best = metadata.get('best_config', {})
        best_gap = best.get('gap_size', 1.0)
        # An undefined gap (None: all singletons) is no gap either
        if len(best.get('clusters', [])) > 1 and (best_gap is None or best_gap <= NO_GAP_TOLERANCE):
            # With no room between the thresholds, gapHACk is its fast merge run to the cut
            final_clusters, singletons, metadata = HistogramGapClustering(
                min_split=fallback_cutoff, max_lump=fallback_cutoff,
                target_percentile=target_percentile, show_progress=False, logger=quiet_logger,
                gap_method='global', tie_break_epsilon=tie_break_epsilon, single_process=True,
                **gap_rules
            ).cluster(distance_matrix, normalization_length=msa_provider.normalization_length)
            used_fallback = True
            # A cut that keeps close species apart breaks a species wider than the cut, so
            # clusters of this scope that no barcode gap separates are merged again
            merge_gap = thresholds.scope_merge_gap(msa_provider.normalization_length)
            if merge_gap is not None:
                from .refine_nogap import merge_without_gap
                cut = [list(cluster) for cluster in final_clusters] + [[index] for index in singletons]
                floor = thresholds.scope_presumed_width(msa_provider.normalization_length)
                merged = merge_without_gap(cut, distance_matrix, max_lump, merge_gap, target_percentile,
                                           width_floor=floor or 0.0)
                fallback_merges = len(cut) - len(merged)
                final_clusters = [part for part in merged if len(part) > 1]
                singletons = [part[0] for part in merged if len(part) == 1]

    # Convert result to cluster dictionary format
    clusters = {}

    # Import here to avoid circular imports
    from .refinement_types import ClusterIDGenerator

    # Use provided generator or create a temporary one
    if cluster_id_generator is None:
        # For internal refinement, use "refined" stage with no specific count
        cluster_id_generator = ClusterIDGenerator(stage_name="refined", refinement_count=0)

    # Number the outputs by size, then by their first member in scope order. The clustering
    # lists equal-sized clusters in an order that follows its internal state, and ids taken
    # from that order would carry it into later seed and neighbour choices
    groups = [sorted(indices) for indices in final_clusters] + [[index] for index in singletons]
    groups.sort(key=lambda group: (-len(group), group[0]))
    for group in groups:
        clusters[cluster_id_generator.next_id()] = [scope_headers[index] for index in group]

    # Extract gap size from metadata. gapHACk reports an undefined gap (one cluster, or all
    # singletons) as None; refinement's statistics count it as 0.0, as they always have
    gap_size = metadata.get('best_config', {}).get('gap_size', float('-inf'))
    if gap_size is None:
        gap_size = 0.0

    logger.debug(f"Classic gapHACk on scope: {len(scope_sequences)} sequences → {len(clusters)} clusters, gap={gap_size:.4f}")

    # Build metadata dict
    result_metadata = {'gap_size': gap_size, 'metadata': metadata, 'fallback_cut': used_fallback,
                       'fallback_merges': fallback_merges}

    # Include distance data if requested
    if return_distance_data:
        result_metadata['distance_matrix'] = distance_matrix
        result_metadata['scope_headers'] = scope_headers

    return clusters, result_metadata


def apply_full_gaphack_to_scope(scope_sequences: List[str], scope_headers: List[str], min_split: float = 0.005,
                                max_lump: float = 0.02, target_percentile: int = 95, cluster_id_generator=None,
                                quiet: bool = True, gap_method: str = 'global',
                                alpha: float = 0.0,
                                hp_normalize_min_length: int = 6,
                                tie_break_epsilon: Union[float, str] = "auto") -> Dict[str, List[str]]:
    """Apply full gapHACk clustering to a scope of sequences.

    Args:
        scope_sequences: Sequences to cluster (in scope order)
        scope_headers: Headers for scope sequences
        min_split: Minimum distance to split clusters
        max_lump: Maximum distance to lump clusters
        target_percentile: Percentile for gap optimization
        cluster_id_generator: Optional cluster ID generator
        quiet: If True, suppress verbose logging (default: True)
        gap_method: Gap calculation method ('global' or 'local')
        alpha: Parsimony parameter for local gap (default: 0.0)
        hp_normalize_min_length: Minimum HP run length for normalization (default: 6)
        tie_break_epsilon: Gap-score quantum for merge tie-breaking (default: 0.0 = off);
            near-tied candidate merges are ranked by smaller merge distance

    Returns:
        Dict mapping cluster_id -> list of sequence headers
    """
    clusters, _ = apply_full_gaphack_to_scope_with_metadata(scope_sequences, scope_headers, min_split, max_lump,
                                                            target_percentile, cluster_id_generator, quiet, gap_method,
                                                            alpha, hp_normalize_min_length=hp_normalize_min_length,
                                                            tie_break_epsilon=tie_break_epsilon)
    return clusters


# ============================================================================
# Iterative Refinement with Neighborhood-Based Seeding
# ============================================================================

def _scope_state_signature(clusters: Dict[str, List[str]], cluster_ids) -> Tuple[frozenset, frozenset]:
    """The state of a scope as the convergence cache keys it: its sequences and their grouping."""
    members = [clusters[cid] for cid in cluster_ids if clusters.get(cid)]
    return (frozenset(h for group in members for h in group),
            frozenset(frozenset(group) for group in members))


def execute_refinement_operations(
    current_clusters: Dict[str, List[str]],
    operations: List[Dict],
    acceptance=None,
    independent: bool = False
) -> Tuple[Dict[str, List[str]], bool, Set[frozenset]]:
    """Execute all refinement operations, handling overlaps and tracking changes.

    Args:
        current_clusters: Current cluster state
        operations: List of refinement operations to apply
        acceptance: Optional AcceptanceRule deciding which results to keep (default: all).
            A rejected scope's current state is marked converged, so it is not retried unchanged.
        independent: The operations' scopes may overlap (a confirming iteration examines every
            remaining seed on the same clusters). A result is then applied only if no cluster of
            its scope ("scope_cluster_ids") belongs to a scope already changed in this call, so
            each applied result was still computed on the neighbourhood it is applied to.

    Returns:
        Tuple of (next_clusters, changes_made, new_converged_scopes)
    """
    next_clusters = current_clusters.copy()
    changes_made = False
    new_converged_scopes = set()
    changed_scope_clusters: Set[str] = set()

    for op in operations:
        seed_id = op['seed_id']
        input_cluster_ids = op['input_cluster_ids']
        output_clusters = op['output_clusters']
        scope_signature = op['scope_signature']  # POST-refinement signature
        ami = op['ami']

        # Check if all input clusters still exist (not consumed by earlier op)
        inputs_still_exist = all(cid in next_clusters for cid in input_cluster_ids)

        if not inputs_still_exist:
            logger.info(f"Skipping operation for seed {seed_id} - inputs already consumed")
            continue

        # Check if any changes needed: AMI == 1.0 means perfect agreement (no changes)
        if ami == 1.0:
            # No changes - clustering is already in stable state
            new_converged_scopes.add(scope_signature)
            seq_set, cluster_pattern = scope_signature
            logger.debug(f"Scope stable (AMI=1.0): {len(seq_set)} sequences, {len(cluster_pattern)} clusters")
            if acceptance is not None:
                acceptance.note_unchanged()
            continue

        # Outputs, excluding context headers
        context_headers = op.get('context_headers', set())
        outputs = {}
        for output_id, output_headers in output_clusters.items():
            if context_headers:
                filtered = [h for h in output_headers if h not in context_headers]
                if filtered:
                    outputs[output_id] = filtered
            else:
                outputs[output_id] = output_headers

        # The scope as the convergence cache will look it up: core and context clusters
        scope_cluster_ids = op.get('scope_cluster_ids', input_cluster_ids)

        # A result that leaves the core clusters as they are changes nothing. With context
        # clusters in the scope, AMI can be below 1 because only the context was grouped
        # differently, and context never moves. Applying such a result would only reissue the
        # cluster ids, which made the loop take an unchanged neighbourhood for a changed one
        if ({frozenset(members) for members in outputs.values()}
                == {frozenset(next_clusters[cid]) for cid in input_cluster_ids}):
            new_converged_scopes.add(_scope_state_signature(current_clusters, scope_cluster_ids))
            if acceptance is not None:
                acceptance.note_unchanged()
            continue

        if independent and changed_scope_clusters.intersection(op['scope_cluster_ids']):
            logger.info(f"Skipping operation for seed {seed_id} - its neighbourhood changed in this iteration")
            continue

        if acceptance is not None and not acceptance.decide(next_clusters, set(input_cluster_ids), outputs):
            new_converged_scopes.add(_scope_state_signature(current_clusters, scope_cluster_ids))
            continue

        # Cache the POST-refinement signature
        # This optimization is valid because gapHACk is deterministic on sequences
        # Cache semantics: "Refining these sequences produces this clustering"
        # Confirmed empirically through extensive testing
        new_converged_scopes.add(scope_signature)

        # A new cluster must never take the id of a live one: it would replace it, and that
        # cluster's sequences would vanish from the result
        clash = sorted(oid for oid in outputs if oid in next_clusters and oid not in input_cluster_ids)
        if clash:
            raise RuntimeError(
                f"Refinement issued {len(clash)} cluster id(s) already in use (for example {clash[0]}). "
                "Stopping before any cluster is overwritten; please report this.")

        # Apply refinement: remove core inputs, add outputs
        for input_id in input_cluster_ids:
            if input_id in next_clusters:
                del next_clusters[input_id]
        next_clusters.update(outputs)
        if independent:
            changed_scope_clusters.update(op['scope_cluster_ids'])

        changes_made = True

    return next_clusters, changes_made, new_converged_scopes


def iterative_refinement(
    all_clusters: Dict[str, List[str]],
    sequences: List[str],
    headers: List[str],
    min_split: Optional[float],
    max_lump: float,
    target_percentile: int,
    close_threshold: float,
    max_iterations: int,
    config: RefinementConfig,
    cluster_id_generator=None,
    show_progress: bool = False,
    checkpoint_frequency: int = 0,
    checkpoint_output_dir: Optional[Path] = None,
    header_mapping: Optional[Dict[str, str]] = None,
    resume_state: Optional[Dict] = None,
    gap_method: str = 'global',
    alpha: float = 0.0,
    hp_normalize_min_length: int = 6,
    tie_break_epsilon: Union[float, str] = "auto",
    distance_store=None,
    acceptance=None,
    thresholds=None
) -> Tuple[Dict[str, List[str]], 'ProcessingStageInfo']:
    """Iteratively refine clusters using neighborhood-based seeding.

    Continues until convergence (no changes) or iteration limit reached.
    Every cluster serves as a seed in each iteration.

    Args:
        all_clusters: Current cluster dictionary
        sequences: Full sequence list
        headers: Full header list (indices must match sequences)
        min_split: Minimum distance to split clusters
        max_lump: Maximum distance to lump clusters
        target_percentile: Percentile for gap optimization
        close_threshold: Distance threshold for "close" clusters (typically max_lump)
        max_iterations: Maximum refinement iterations
        config: Configuration for refinement parameters
        cluster_id_generator: Optional cluster ID generator
        show_progress: Show progress bar for each iteration
        checkpoint_frequency: Checkpoint every N iterations (0=disabled, default: 0)
        checkpoint_output_dir: Base output directory for checkpoints
        header_mapping: Mapping of sequence IDs to full headers (for checkpointing)
        resume_state: Optional state to resume from (loaded from state.json)
        gap_method: Gap calculation method ('global' or 'local')
        alpha: Parsimony parameter for local gap method (default: 0.0)
              Score = local_gap / (num_clusters^alpha)
        distance_store: Optional PairwiseDistanceStore for scope distances (default: SPOA MSAs)
        acceptance: Optional AcceptanceRule deciding which scope results to keep (default: all)
        thresholds: Optional ResolvedThresholds, passed on to each scope (its mismatch counts
              replace min_split and max_lump there, and its fallback cut applies if set)

    Returns:
        Tuple of (refined_clusters, tracking_info)
    """
    import time
    from tqdm import tqdm
    from .refinement_types import ProcessingStageInfo, ClusterIDGenerator

    # Initialize cluster ID generator if not provided
    if cluster_id_generator is None:
        cluster_id_generator = ClusterIDGenerator(stage_name="refined", refinement_count=0)
    cluster_id_generator.reserve(all_clusters)

    tracking_info = ProcessingStageInfo(
        stage_name="Iterative Refinement",
        clusters_before=all_clusters.copy()
    )

    logger.info(f"=== Iterative Refinement ===")
    logger.info(f"Starting with {len(all_clusters)} clusters")
    logger.info(f"Close threshold: {close_threshold:.4f}, Max iterations: {max_iterations}")
    logger.info(f"Seed prioritization: per-sequence reclustering counts (deterministic)")

    refinement_start_time = time.time()
    timing = {
        'iterations': [],  # Per-iteration timing
        'proximity_graphs': [],  # Per-graph timing
        'refinements': []  # Per-iteration refinement timing
    }

    current_clusters = all_clusters.copy()
    scopes_cut_without_gap = 0  # scope results decided by the fallback cut, over all iterations
    scopes_merged_without_gap = 0  # of those, the ones where clusters were merged after the cut

    # Initialize or resume iteration state
    if resume_state:
        global_iteration = resume_state.get('iteration', 0)
        logger.info(f"Resuming from iteration {global_iteration}")
        # Restore reclustering counts
        sequence_recluster_count = defaultdict(int, resume_state.get('reclustering_counts', {}))
        # Restore converged scopes (convert hashes back to set, though we don't have full signatures)
        # For now, start fresh with converged scopes on resume
        converged_scopes = set()
        logger.info(f"Restored {len(sequence_recluster_count)} reclustering counts")
    else:
        global_iteration = 0
        sequence_recluster_count = defaultdict(int)  # sequence_id -> count
        converged_scopes = set()  # Set[frozenset[sequence_id]]

    # Initialize convergence metrics cache (persists across iterations)
    # Maps cluster_id -> metrics dict for reuse in skipped seeds
    convergence_metrics_cache = {}

    # Cluster medoids found so far, keyed by cluster membership. The proximity graph is
    # rebuilt every iteration, but most clusters are unchanged from one iteration to the
    # next (all of them in the final, confirming iteration), so their medoids are reused.
    medoid_computation_cache: Dict[frozenset, int] = {}

    # Every ordering choice below is settled by sequence content (see content_ranks)
    header_order = content_ranks(headers, sequences)
    header_index = {h: i for i, h in enumerate(headers)}

    converged = False

    # An iteration skips a seed when another scope already holds one of its clusters, and leaves
    # it for the next iteration. If the iteration then changes nothing, those seeds' own scopes
    # have still not been examined on the final clusters. So a run is not called converged until
    # one more iteration has examined them (a confirming iteration; None in an ordinary one).
    # A confirming iteration holds no seed back: the clusters have not changed, so every
    # remaining scope can be examined as it is, and overlapping results are sorted out when
    # they are applied (execute_refinement_operations, independent=True).
    # This needs an acceptance rule. Without one every result is applied, so a change found
    # while confirming restarts the cycling that the rule exists to stop (a 334-sequence set
    # that used to stop after 3 iterations then ran to the limit of 20). There the first
    # unchanged iteration still ends the run, as it always did.
    unconfirmed_seeds: Optional[Set[str]] = None
    confirming_iterations = 0
    seeds_confirmed = 0

    while global_iteration < max_iterations:
        iteration_start = time.time()
        global_iteration += 1
        confirming = unconfirmed_seeds is not None
        if confirming:
            confirming_iterations += 1
            logger.info(f"Refinement iteration {global_iteration}: {len(current_clusters)} clusters, unchanged; "
                        f"examining the {len(unconfirmed_seeds)} seeds the last iteration skipped")
        else:
            logger.info(f"Refinement iteration {global_iteration}: {len(current_clusters)} clusters")
        cluster_order = cluster_ranks(current_clusters, header_order)

        # Build proximity graph for current cluster state
        graph_start = time.time()
        proximity_graph = ClusterGraph(
            current_clusters, sequences, headers,
            k_neighbors=config.k_neighbors,
            search_method=config.search_method,
            show_progress=show_progress,
            close_threshold=close_threshold,  # Include all neighbors within close_threshold
            medoid_computation_cache=medoid_computation_cache,
            hp_normalize_min_length=hp_normalize_min_length,
            distance_store=distance_store,
            cluster_order=cluster_order,
            num_threads=config.num_threads
        )
        graph_time = time.time() - graph_start
        timing['proximity_graphs'].append(graph_time)

        # Initialize incremental convergence metrics accumulator for this iteration
        convergence_metrics_accumulator = {}

        # Track which clusters have been processed this iteration
        processed_this_iteration = set()
        # Seeds skipped because another scope held one of their clusters
        blocked_seeds: Set[str] = set()

        # Collect all refinement operations for this iteration
        refinement_operations = []

        # Track statistics for iteration summary
        iteration_stats = {
            'best_gap': float('-inf'),
            'best_gap_info': None,
            'seeds_processed': 0,
            'seeds_skipped_already_processed': 0,  # Seed was in a processed scope
            'seeds_skipped_neighborhood_changed': 0,  # Neighborhood modified this iteration
            'seeds_skipped_convergence': 0,
            'seeds_skipped_already_examined': 0,  # confirming iteration: examined in the last one
            'seeds_skipped_other': 0,
            'confirming': confirming,
            'scopes_cut_without_gap': 0  # no barcode gap in the scope: cut at the fallback distance
        }

        # Track unique clusters and sequences in each category
        # These are sets to avoid double-counting
        unique_clusters_processed = set()
        unique_sequences_processed = set()
        unique_sequences_converged = set()
        unique_sequences_neighborhood_changed = set()
        unique_sequences_already_examined = set()

        # Calculate cluster priorities based on minimum per-sequence reclustering count
        refinement_start = time.time()
        cluster_priorities = {}
        for cluster_id, cluster_headers in current_clusters.items():
            if cluster_headers:
                # Priority = minimum reclustering count across all sequences in cluster
                min_count = min(sequence_recluster_count[h] for h in cluster_headers)
                cluster_priorities[cluster_id] = min_count
            else:
                cluster_priorities[cluster_id] = 0

        # Sort seeds by priority (lowest count first), then larger clusters first, then content
        # order, so the seed order never falls back on cluster ids or dictionary order
        seed_list = sorted(
            current_clusters.keys(),
            key=lambda cid: (
                cluster_priorities[cid],
                -len(current_clusters[cid]),  # Larger clusters first for ties
                cluster_order[cid],
                cid  # only clusters sharing a sequence can reach this
            )
        )

        # Log priority distribution for diagnostics
        priority_counts = defaultdict(int)
        for priority in cluster_priorities.values():
            priority_counts[priority] += 1
        priority_dist = ", ".join(f"{k}:{v}" for k, v in sorted(priority_counts.items())[:10])
        logger.debug(f"Priority distribution (count:clusters): {priority_dist}")

        total_clusters = len(seed_list)  # Total for progress counter
        seeds_processed = 0  # Track seeds processed (1 per seed, whether executed or skipped)

        for seed_id in seed_list:
            seeds_processed += 1  # Increment for every seed

            if confirming and seed_id not in unconfirmed_seeds:
                # Its scope was examined in the last iteration, and nothing has changed since
                iteration_stats['seeds_skipped_already_examined'] += 1
                unique_sequences_already_examined.update(current_clusters[seed_id])
                continue

            if seed_id in processed_this_iteration:
                blocked_seeds.add(seed_id)
                iteration_stats['seeds_skipped_already_processed'] += 1
                # Note: sequences from this seed are already in unique_sequences_processed
                # from when the seed was processed as part of another scope
                logger.info(f"Refinement Iter {global_iteration} ({seeds_processed} of {total_clusters}): "
                          f"Skipping seed {seed_id} - seed already processed")
                continue  # Already processed as part of another seed's scope

            # Build refinement scope (seed + neighbors + context) using COMPLETE neighborhood
            scope_cluster_ids, core_cluster_ids, scope_sequences, scope_headers = build_refinement_scope(
                seed_clusters=[seed_id],
                all_clusters=current_clusters,
                proximity_graph=proximity_graph,
                sequences=sequences,
                headers=headers,
                max_lump=max_lump,
                close_threshold=close_threshold,
                config=config,
                header_order=header_order,
                cluster_order=cluster_order,
                header_index=header_index
            )

            # Check if ANY cluster in the scope has been processed this iteration
            # If so, skip because the proximity graph is stale for this neighborhood
            scope_has_processed_clusters = any(cid in processed_this_iteration for cid in scope_cluster_ids)
            if scope_has_processed_clusters:
                blocked_seeds.add(seed_id)
                iteration_stats['seeds_skipped_neighborhood_changed'] += 1
                # Track sequences in this scope (will be deduplicated against processed later)
                unique_sequences_neighborhood_changed.update(scope_headers)
                # Reuse cached convergence metrics for the seed only (neighbors will be seeds later)
                if seed_id in convergence_metrics_cache:
                    convergence_metrics_accumulator[seed_id] = convergence_metrics_cache[seed_id]
                logger.info(f"Refinement Iter {global_iteration} ({seeds_processed} of {total_clusters}): "
                          f"Skipping seed {seed_id} - neighborhood changed")
                continue

            # Check if this scope has already converged
            # Pre-refinement signature is used for lookup to determine if current state
            # matches a previously observed stable output (post-refinement clustering)
            # Signature includes both sequence set AND current clustering pattern to handle
            # cases where overlapping scopes change the clustering between iterations
            pre_refinement_clustering_pattern = set()
            for cluster_id in scope_cluster_ids:
                if cluster_id in current_clusters:
                    # Add frozenset of headers for this cluster to capture the grouping
                    cluster_headers_in_scope = current_clusters[cluster_id]
                    if cluster_headers_in_scope:  # Only add non-empty clusters
                        pre_refinement_clustering_pattern.add(frozenset(cluster_headers_in_scope))

            # Combined signature: (sequences, clustering_pattern)
            pre_refinement_signature = (
                frozenset(scope_headers),
                frozenset(pre_refinement_clustering_pattern)
            )

            if pre_refinement_signature in converged_scopes:
                iteration_stats['seeds_skipped_convergence'] += 1
                # Track sequences in this converged scope
                unique_sequences_converged.update(scope_headers)
                # Reuse cached convergence metrics for the seed only (neighbors will be seeds later)
                if seed_id in convergence_metrics_cache:
                    convergence_metrics_accumulator[seed_id] = convergence_metrics_cache[seed_id]
                logger.info(f"Refinement Iter {global_iteration} ({seeds_processed} of {total_clusters}): "
                          f"Skipping seed {seed_id} - scope converged ({len(scope_headers)} sequences, "
                          f"{len(pre_refinement_clustering_pattern)} clusters)")
                # Don't mark as processed - we didn't actually process anything
                continue

            # Apply full gapHACk to scope and get metadata (including distance matrix for metrics)
            refined_clusters, metadata = apply_full_gaphack_to_scope_with_metadata(
                scope_sequences, scope_headers,
                min_split, max_lump, target_percentile,
                cluster_id_generator=cluster_id_generator,
                quiet=True,
                gap_method=gap_method,
                alpha=alpha,
                return_distance_data=True,
                hp_normalize_min_length=hp_normalize_min_length,
                tie_break_epsilon=tie_break_epsilon,
                distance_store=distance_store,
                thresholds=thresholds
            )

            # Compute convergence metrics for output clusters using scope distance matrix
            if 'distance_matrix' in metadata and 'scope_headers' in metadata:
                scope_convergence_metrics = compute_scope_convergence_metrics(
                    output_clusters=refined_clusters,
                    scope_cluster_ids=scope_cluster_ids,
                    distance_matrix=metadata['distance_matrix'],
                    scope_headers=metadata['scope_headers'],
                    target_percentile=target_percentile,
                    max_neighbors=CONVERGENCE_METRICS_K_NEIGHBORS,  # Use K=3 limit
                    max_lump=max_lump  # For estimating inter-cluster distance when no neighbors
                )
                # Accumulate metrics (overwrites if cluster was seen before)
                convergence_metrics_accumulator.update(scope_convergence_metrics)
                # Update cache with fresh metrics for future iterations
                convergence_metrics_cache.update(scope_convergence_metrics)

            # Create POST-refinement signature for caching
            # This represents the stable output produced by gapHACk for these sequences
            # Cache semantics: "Refining these sequences produces this clustering"
            post_refinement_clustering_pattern = set()
            for cluster_headers_list in refined_clusters.values():
                if cluster_headers_list:  # Only add non-empty clusters
                    post_refinement_clustering_pattern.add(frozenset(cluster_headers_list))

            post_refinement_signature = (
                frozenset(scope_headers),
                frozenset(post_refinement_clustering_pattern)
            )

            # Track statistics for this refinement
            num_input = len(scope_cluster_ids)
            num_output = len(refined_clusters)
            gap_size = metadata.get('gap_size', float('-inf'))
            if metadata.get('fallback_cut'):
                iteration_stats['scopes_cut_without_gap'] += 1
                scopes_cut_without_gap += 1
                if metadata.get('fallback_merges'):
                    scopes_merged_without_gap += 1

            # Compute AMI between input and output
            ami = compute_ami_for_refinement(set(scope_cluster_ids), refined_clusters, current_clusters)

            # Extract gap details from metadata
            gap_info_str = ""
            best_config = metadata.get('metadata', {}).get('best_config', {})
            gap_metrics = best_config.get('gap_metrics')
            # gap_metrics can be a dict (global method) or float (total method)
            if gap_metrics and isinstance(gap_metrics, dict):
                target_key = f'p{target_percentile}'
                if target_key in gap_metrics and gap_metrics[target_key].get('gap_size') is None:
                    gap_info_str = "Gap undefined"
                elif target_key in gap_metrics:
                    intra = gap_metrics[target_key].get('intra_upper', 0.0)
                    inter = gap_metrics[target_key].get('inter_lower', 0.0)
                    gap_info_str = f"Gap {gap_size:.4f} (intra≤{intra:.4f}, inter≥{inter:.4f})"
            elif gap_size > float('-inf'):
                gap_info_str = f"Gap {gap_size:.4f}"
            if metadata.get('fallback_cut'):
                gap_info_str += " (no barcode gap: fallback cut"
                if metadata.get('fallback_merges'):
                    gap_info_str += f", then {metadata['fallback_merges']} merges"
                gap_info_str += ")"

            # Track best gap for this iteration
            if gap_size > iteration_stats['best_gap']:
                iteration_stats['best_gap'] = gap_size
                if gap_metrics and isinstance(gap_metrics, dict):
                    target_key = f'p{target_percentile}'
                    if target_key in gap_metrics:
                        iteration_stats['best_gap_info'] = {
                            'intra_upper': gap_metrics[target_key].get('intra_upper', 0.0),
                            'inter_lower': gap_metrics[target_key].get('inter_lower', 0.0)
                        }

            # Log individual refinement
            logger.info(f"Refinement Iter {global_iteration} ({seeds_processed} of {total_clusters}): "
                       f"{num_input} -> {num_output} clusters.  {gap_info_str}.  AMI {ami:.3f}")

            # Collect context headers (sequences that should not move from their original clusters)
            context_cluster_ids = set(scope_cluster_ids) - set(core_cluster_ids)
            context_headers = set()
            for cid in context_cluster_ids:
                if cid in current_clusters:
                    context_headers.update(current_clusters[cid])

            # Store operation for batch execution
            # Note: scope_signature is the POST-refinement signature (deterministic output)
            refinement_operations.append({
                'seed_id': seed_id,
                'input_cluster_ids': set(core_cluster_ids),
                'scope_cluster_ids': set(scope_cluster_ids),
                'output_clusters': refined_clusters,
                'context_headers': context_headers,
                'scope_signature': post_refinement_signature,
                'ami': ami
            })

            # Update reclustering counts for all sequences in this scope
            for header in scope_headers:
                sequence_recluster_count[header] += 1

            # Mark all input clusters as processed: their neighbourhoods wait for the next
            # iteration. A confirming iteration holds nothing back
            if confirming:
                seeds_confirmed += 1
            else:
                processed_this_iteration.update(scope_cluster_ids)

            # Track unique clusters and sequences in processed scopes
            unique_clusters_processed.update(scope_cluster_ids)
            unique_sequences_processed.update(scope_headers)

            # Increment seed counter
            iteration_stats['seeds_processed'] += 1

        refinement_time = time.time() - refinement_start
        timing['refinements'].append(refinement_time)

        # Aggregate convergence metrics from all processed scopes
        convergence_metrics = aggregate_convergence_metrics(convergence_metrics_accumulator)

        # Store convergence metrics in iteration stats for checkpointing
        iteration_stats['convergence_metrics'] = convergence_metrics

        # Log reclustering count statistics for diagnostics
        if sequence_recluster_count:
            counts = list(sequence_recluster_count.values())
            min_count = min(counts)
            max_count = max(counts)
            mean_count = sum(counts) / len(counts)
            logger.info(f"Refinement Iter {global_iteration} Reclustering stats: "
                       f"min={min_count}, max={max_count}, mean={mean_count:.1f}")

        # Execute all refinement operations and track changes
        if acceptance is not None:
            acceptance.begin_iteration(global_iteration, current_clusters)
            next_clusters, changes_made, new_converged = execute_refinement_operations(
                current_clusters=current_clusters,
                operations=refinement_operations,
                acceptance=acceptance,
                independent=confirming
            )
        else:
            next_clusters, changes_made, new_converged = execute_refinement_operations(
                current_clusters=current_clusters,
                operations=refinement_operations,
                independent=confirming
            )

        # Update converged scopes
        converged_scopes.update(new_converged)

        iteration_time = time.time() - iteration_start
        timing['iterations'].append(iteration_time)

        # Compute AMI between clusters before and after this iteration
        iteration_ami = compute_ami_for_refinement(
            set(current_clusters.keys()),
            next_clusters,
            current_clusters
        )

        # Validate tracking counts
        total_seeds = total_clusters
        accounted_seeds = (iteration_stats['seeds_processed'] +
                          iteration_stats['seeds_skipped_already_processed'] +
                          iteration_stats['seeds_skipped_neighborhood_changed'] +
                          iteration_stats['seeds_skipped_convergence'] +
                          iteration_stats['seeds_skipped_already_examined'])
        iteration_stats['seeds_skipped_other'] = total_seeds - accounted_seeds

        # Compute unique counts with precedence: processed > converged > neighborhood_changed
        # Remove sequences that appear in higher-priority categories
        unique_sequences_converged_only = unique_sequences_converged - unique_sequences_processed
        unique_sequences_neighborhood_changed_only = (unique_sequences_neighborhood_changed -
                                                      unique_sequences_processed -
                                                      unique_sequences_converged)
        unique_sequences_already_examined_only = (unique_sequences_already_examined -
                                                  unique_sequences_processed -
                                                  unique_sequences_converged -
                                                  unique_sequences_neighborhood_changed)

        # Store final counts in iteration_stats
        iteration_stats['clusters_processed'] = len(unique_clusters_processed)
        iteration_stats['clusters_skipped_already_processed'] = iteration_stats['seeds_skipped_already_processed']
        iteration_stats['clusters_skipped_neighborhood_changed'] = iteration_stats['seeds_skipped_neighborhood_changed']
        iteration_stats['clusters_skipped_convergence'] = iteration_stats['seeds_skipped_convergence']
        iteration_stats['sequences_processed'] = len(unique_sequences_processed)
        iteration_stats['sequences_skipped_convergence'] = len(unique_sequences_converged_only)
        iteration_stats['sequences_skipped_neighborhood_changed'] = len(unique_sequences_neighborhood_changed_only)
        # Note: sequences_skipped_already_processed is always 0 (those sequences are in processed)
        iteration_stats['sequences_skipped_already_processed'] = 0
        iteration_stats['sequences_skipped_already_examined'] = len(unique_sequences_already_examined_only)

        # Verify all sequences are accounted for
        total_sequences_in_clusters = sum(len(headers) for headers in current_clusters.values())
        accounted_sequences = (iteration_stats['sequences_processed'] +
                              iteration_stats['sequences_skipped_convergence'] +
                              iteration_stats['sequences_skipped_neighborhood_changed'] +
                              iteration_stats['sequences_skipped_already_processed'] +
                              iteration_stats['sequences_skipped_already_examined'])
        if accounted_sequences != total_sequences_in_clusters:
            logger.warning(f"Sequence accounting mismatch: {accounted_sequences} accounted, "
                          f"{total_sequences_in_clusters} total in clusters")

        # Log comprehensive iteration summary
        logger.info(f"Refinement Iter {global_iteration} Summary:")
        logger.info(f"  Clusters: {len(current_clusters)} -> {len(next_clusters)} "
                   f"({len(next_clusters) - len(current_clusters):+d})")
        logger.info(f"  AMI: {iteration_ami:.3f}")
        logger.info(f"  Seeds: {total_seeds} total")
        logger.info(f"    - Processed: {iteration_stats['seeds_processed']} seeds, "
                   f"{iteration_stats['clusters_processed']} clusters, "
                   f"{iteration_stats['sequences_processed']} sequences")
        logger.info(f"    - Skipped (already processed): {iteration_stats['seeds_skipped_already_processed']} seeds, "
                   f"{iteration_stats['clusters_skipped_already_processed']} clusters, "
                   f"{iteration_stats['sequences_skipped_already_processed']} sequences")
        logger.info(f"    - Skipped (neighborhood changed): {iteration_stats['seeds_skipped_neighborhood_changed']} seeds, "
                   f"{iteration_stats['clusters_skipped_neighborhood_changed']} clusters, "
                   f"{iteration_stats['sequences_skipped_neighborhood_changed']} sequences")
        logger.info(f"    - Skipped (convergence): {iteration_stats['seeds_skipped_convergence']} seeds, "
                   f"{iteration_stats['clusters_skipped_convergence']} clusters, "
                   f"{iteration_stats['sequences_skipped_convergence']} sequences")
        if confirming:
            logger.info(f"    - Skipped (examined in the last iteration): "
                       f"{iteration_stats['seeds_skipped_already_examined']} seeds, "
                       f"{iteration_stats['sequences_skipped_already_examined']} sequences")
        if iteration_stats['seeds_skipped_other'] != 0:
            logger.warning(f"    - Skipped (other/ERROR): {iteration_stats['seeds_skipped_other']}")

        # Log convergence metrics (incremental, post-refinement)
        mean_gap = convergence_metrics['mean_gap']
        weighted_gap = convergence_metrics['weighted_gap']
        gap_coverage = convergence_metrics['gap_coverage']
        gap_coverage_sequences = convergence_metrics['gap_coverage_sequences']
        clusters_with_metrics = convergence_metrics['clusters_with_metrics']
        # Use next_clusters (post-refinement) as denominator since metrics are for output clusters
        coverage_pct = (clusters_with_metrics / len(next_clusters) * 100) if next_clusters else 0

        logger.info(f"  Convergence metrics (incremental):")
        logger.info(f"    - Mean gap: {mean_gap:.4f}, Weighted gap: {weighted_gap:.4f}")
        logger.info(f"    - Cluster coverage: {gap_coverage*100:.1f}%, Sequence coverage: {gap_coverage_sequences*100:.1f}%")
        logger.info(f"    - Computed for: {clusters_with_metrics}/{len(next_clusters)} clusters ({coverage_pct:.1f}%)")

        # Check if metrics are stabilized (all sequences processed at least once)
        if sequence_recluster_count:
            counts = list(sequence_recluster_count.values())
            min_recluster_count = min(counts)
            if min_recluster_count == 0:
                # Some sequences haven't been processed yet
                sequences_never_processed = sum(1 for c in counts if c == 0)
                logger.info(f"    - NOTE: Metrics not yet stabilized - {sequences_never_processed} sequences not yet processed in any refinement scope")

        # Checkpoint if enabled and at checkpoint interval
        if checkpoint_frequency > 0 and global_iteration % checkpoint_frequency == 0:
            if checkpoint_output_dir and header_mapping:
                # Add summary stats for checkpointing
                iteration_stats['clusters_before'] = len(current_clusters)
                iteration_stats['clusters_after'] = len(next_clusters)
                iteration_stats['ami'] = iteration_ami

                checkpoint_timing = {
                    'graph_build': graph_time,
                    'refinement': refinement_time,
                    'total': iteration_time
                }

                checkpoint_iteration(
                    iteration=global_iteration,
                    current_clusters=next_clusters,  # Checkpoint the NEW state
                    sequences=sequences,
                    headers=headers,
                    header_mapping=header_mapping,
                    sequence_recluster_count=sequence_recluster_count,
                    converged_scopes=converged_scopes,
                    iteration_stats=iteration_stats,
                    timing=checkpoint_timing,
                    base_output_dir=checkpoint_output_dir
                )

        # Check convergence: AMI = 1.0 means perfect agreement (identical clustering), and it is
        # convergence once no seed's own scope is left unexamined on these clusters
        if iteration_ami == 1.0:
            if not blocked_seeds or acceptance is None:
                logger.info(f"Convergence achieved at iteration {global_iteration} (AMI = 1.0)")
                tracking_info.summary_stats = {'convergence_reason': 'ami_convergence'}
                converged = True
                break
            unconfirmed_seeds = blocked_seeds
            logger.info(f"Iteration {global_iteration} changed nothing, with {len(blocked_seeds)} seeds "
                        f"skipped behind other scopes: one more iteration examines them")
        else:
            unconfirmed_seeds = None

        current_clusters = next_clusters

    # Converging on the last allowed iteration is still convergence
    if not converged and global_iteration >= max_iterations:
        logger.warning(f"Reached iteration limit ({max_iterations}) without convergence")
        tracking_info.summary_stats = {'convergence_reason': 'iteration_limit'}

    timing['total'] = time.time() - refinement_start_time
    timing['avg_iteration'] = sum(timing['iterations']) / len(timing['iterations']) if timing['iterations'] else 0.0
    timing['avg_graph'] = sum(timing['proximity_graphs']) / len(timing['proximity_graphs']) if timing['proximity_graphs'] else 0.0
    timing['avg_refinement'] = sum(timing['refinements']) / len(timing['refinements']) if timing['refinements'] else 0.0

    logger.info(f"Iterative refinement complete: {len(all_clusters)} clusters → {len(current_clusters)} clusters "
               f"({len(current_clusters) - len(all_clusters):+d})")
    logger.info(f"Refinement timing: total={timing['total']:.1f}s, "
               f"avg_iteration={timing['avg_iteration']:.1f}s, "
               f"avg_graph={timing['avg_graph']:.1f}s, "
               f"avg_refinement={timing['avg_refinement']:.1f}s")

    tracking_info.clusters_after = current_clusters
    if tracking_info.summary_stats is None:
        tracking_info.summary_stats = {}
    tracking_info.summary_stats.update({
        'clusters_before': len(all_clusters),
        'clusters_after': len(current_clusters),
        'cluster_count_change': len(current_clusters) - len(all_clusters),
        'iterations': global_iteration,
        'converged_scopes_count': len(converged_scopes),
        'confirming_iterations': confirming_iterations,
        'seeds_confirmed': seeds_confirmed,
        'scopes_cut_without_gap': scopes_cut_without_gap,
        'scopes_merged_without_gap': scopes_merged_without_gap,
        'timing': timing
    })

    return current_clusters, tracking_info


def refine_clusters(
    all_clusters: Dict[str, List[str]],
    sequences: List[str],
    headers: List[str],
    min_split: Optional[float] = None,
    max_lump: Optional[float] = None,
    target_percentile: int = 95,
    config: Optional[RefinementConfig] = None,
    cluster_id_generator=None,
    show_progress: bool = False,
    checkpoint_frequency: int = 0,
    checkpoint_output_dir: Optional[Path] = None,
    header_mapping: Optional[Dict[str, str]] = None,
    resume_state: Optional[Dict] = None,
    gap_method: str = 'global',
    alpha: float = 0.0,
    hp_normalize_min_length: int = 6,
    tie_break_epsilon: Union[float, str] = "auto",
    distance_store=None,
    thresholds=None
) -> Tuple[Dict[str, List[str]], 'ProcessingStageInfo']:
    """Iteratively refine clusters using neighborhood-based approach.

    Main entry point for cluster refinement.

    Args:
        all_clusters: Current cluster dictionary
        sequences: Full sequence list
        headers: Full header list (indices must match sequences)
        min_split: Minimum distance to split clusters, as a fraction (None with thresholds)
        max_lump: Maximum distance to lump clusters, as a fraction (None with thresholds)
        target_percentile: Percentile for gap optimization
        config: Configuration for refinement parameters
        cluster_id_generator: Optional cluster ID generator
        show_progress: Show progress bars during iterations
        checkpoint_frequency: Checkpoint every N iterations (0=disabled)
        checkpoint_output_dir: Base output directory for checkpoints
        header_mapping: Mapping of sequence IDs to full headers (for checkpointing)
        resume_state: Optional state to resume from (loaded from state.json)
        gap_method: Gap calculation method ('global' or 'local')
        alpha: Parsimony parameter for local gap method (default: 0.0)
              Score = local_gap / (num_clusters^alpha)
        distance_store: Optional ready PairwiseDistanceStore (with near lists). If omitted and
              the config needs one, it is built here and closed afterwards.
        thresholds: Optional MismatchThresholds (see refine_thresholds). Replaces min_split,
              max_lump and config.close_threshold with whole mismatch counts.

    Returns:
        Tuple of (refined_clusters, tracking_info)
    """
    if config is None:
        config = RefinementConfig()
    close_carried = False
    if thresholds is None and min_split is None and max_lump is None:
        # The command's defaults: whole mismatches (4, 12, margin 4, cut 8 on full ITS).
        # config.close_threshold, a fraction, is carried as the command carries its
        # deprecated --close-threshold: rounded to mismatches, never below max-lump
        from .refine_thresholds import MismatchThresholds
        thresholds = MismatchThresholds(legacy_close_fraction=config.close_threshold)
        close_carried = True
    if thresholds is None:
        if min_split is None or max_lump is None:
            raise ValueError("Give thresholds, or both min_split and max_lump")
        if config.fallback_cut:
            raise ValueError("Fractional min_split and max_lump cannot be used with the fallback cut, "
                             "which is a count of mismatches. Leave them out for the default counts, "
                             "give thresholds=MismatchThresholds(...), or use "
                             "RefinementConfig.previous_algorithm() or fallback_cut=False")
    elif (min_split is not None or max_lump is not None
          or (config.close_threshold is not None and not close_carried)):
        raise ValueError("Give thresholds or fractional cutoffs, not both")

    from .refinement_types import ClusterIDGenerator
    if cluster_id_generator is None:
        cluster_id_generator = ClusterIDGenerator(stage_name="refined", refinement_count=0)
    cluster_id_generator.reserve(all_clusters)
    # For the check at the end that nothing went missing (partials set aside included)
    input_headers = {h for members in all_clusters.values() for h in members}

    logger.info("=" * 80)
    logger.info("ITERATIVE CLUSTER REFINEMENT")
    logger.info("=" * 80)
    logger.info(f"Initial clusters: {len(all_clusters)}")
    logger.info(f"Config: max_scope={config.max_full_gaphack_size}, "
               f"max_iterations={config.max_iterations}")

    # Partials stay out of refinement and are placed at the end
    partial_headers: List[str] = []
    sequence_of = dict(zip(headers, sequences))
    if config.partial_fraction is not None:
        from .refine_partials import split_partials
        full_headers, partial_headers, threshold = split_partials(headers, sequences, config.partial_fraction)
        if not full_headers:
            raise ValueError("No full-length sequences to refine")
        logger.info(f"Setting aside {len(partial_headers)} partial sequences (shorter than {threshold:.0f} bp)")
        if partial_headers:
            set_aside = set(partial_headers)
            all_clusters = {cid: kept for cid, kept in
                            ((cid, [h for h in members if h not in set_aside])
                             for cid, members in all_clusters.items()) if kept}
            headers = [h for h in headers if h not in set_aside]
            sequences = [sequence_of[h] for h in headers]

    from .refine_final import PLACEMENT_MARGIN
    by_header = dict(zip(headers, sequences))  # input clusters may share a sequence
    resolved = None
    if thresholds is not None:
        length = (distance_store.length if distance_store is not None
                  else int(np.median([len(s) for s in by_header.values()])))
        with_fallback = config.fallback_cut and gap_method == 'global'
        resolved = thresholds.for_length(length, with_fallback=with_fallback,
                                         with_merge=with_fallback and config.fallback_merge,
                                         with_presumed_width=config.presumed_width,
                                         with_tie_tolerance=config.gap_tie_tolerance)
        if resolved.scaled_defaults:
            logger.warning(f"Median length {length} bp is outside the full-ITS range the default "
                           f"thresholds are set for, so they were scaled with length. Set the "
                           f"mismatch counts for this locus explicitly.")
        logger.info(f"Thresholds in mismatches at median length {length}: "
                    f"min_split {resolved.min_split}, max_lump {resolved.max_lump}, "
                    f"close {resolved.close}, placement margin {resolved.placement_margin}, "
                    f"fallback cut {'off' if resolved.fallback_cut is None else resolved.fallback_cut}"
                    f"{', then merging without a gap' if resolved.fallback_merge else ''}, presumed width "
                    f"{'off' if resolved.presumed_width is None else f'{resolved.presumed_width:g}'}"
                    f"{', gap ties within tolerance' if resolved.gap_tie_tolerance else ''}")
        min_split, max_lump = resolved.min_split_cutoff, resolved.max_lump_cutoff
        close_threshold = resolved.close_cutoff
        placement_margin, gap_cap = resolved.placement_margin_cutoff, resolved.gap_cap
        near_radius = resolved.near_radius
    else:
        close_threshold = config.close_threshold if config.close_threshold is not None else max_lump
        placement_margin, gap_cap = PLACEMENT_MARGIN, max_lump
        near_radius = max_lump + PLACEMENT_MARGIN

    # Whole-set distances, needed by every stage except plain SPOA refinement
    store = distance_store
    needs_store = (config.distance_method == "affine" or config.accept != "all"
                   or config.split_pass or config.placement)
    owns_store = store is None and needs_store
    if owns_store:
        from .refine_distances import build_distance_store
        # The objective ignores neighbours beyond max_lump; placement looks a margin further
        store = build_distance_store(list(by_header), list(by_header.values()),
                                     radius=near_radius,
                                     hp_normalize_min_length=hp_normalize_min_length,
                                     cache_directory=config.distance_cache,
                                     workers=config.num_threads or None,
                                     in_process=config.num_threads == 0)
    # Store distances are whole mismatches / length, so a fractional min_split is rounded to one
    store_min_split = min_split
    fast_merge_mismatches = resolved.min_split if resolved is not None else None
    if store is not None and resolved is None:
        from .refine_distances import fast_merge_threshold
        store_min_split, fast_merge_mismatches = fast_merge_threshold(min_split, store.length)
        logger.info(f"Fast merge up to {fast_merge_mismatches} mismatches "
                    f"(min_split {min_split}, length {store.length})")
    acceptance = None
    if config.accept != "all":
        from .refine_acceptance import AcceptanceRule
        acceptance = AcceptanceRule(config.accept, store, gap_cap=gap_cap)

    try:
        # Run iterative refinement
        final_clusters, tracking_info = iterative_refinement(
            all_clusters=all_clusters,
            sequences=sequences,
            headers=headers,
            min_split=store_min_split if config.distance_method == "affine" else min_split,
            max_lump=max_lump,
            target_percentile=target_percentile,
            close_threshold=close_threshold,
            max_iterations=config.max_iterations,
            config=config,
            cluster_id_generator=cluster_id_generator,
            show_progress=show_progress,
            checkpoint_frequency=checkpoint_frequency,
            checkpoint_output_dir=checkpoint_output_dir,
            header_mapping=header_mapping,
            resume_state=resume_state,
            gap_method=gap_method,
            alpha=alpha,
            hp_normalize_min_length=hp_normalize_min_length,
            tie_break_epsilon=tie_break_epsilon,
            distance_store=store if config.distance_method == "affine" else None,
            acceptance=acceptance,
            thresholds=resolved
        )
        if acceptance is not None:
            tracking_info.summary_stats["acceptance"] = {"rule": acceptance.spec, "per_iteration": acceptance.stats}
        if fast_merge_mismatches is not None:
            tracking_info.summary_stats["fast_merge_mismatches"] = fast_merge_mismatches
        if resolved is not None:
            tracking_info.summary_stats["thresholds"] = resolved.as_dict()

        # The presumed width as a distance (None: not used)
        width_floor = resolved.presumed_width_cutoff if resolved is not None else None
        if config.split_pass or config.placement:
            from .refine_final import gap_checked_split, place_singletons
            final_stats: Dict[str, object] = {"clusters_refined": len(final_clusters)}
            if config.split_pass:
                final_clusters, final_stats["split_pass"] = gap_checked_split(
                    final_clusters, store, store_min_split, max_lump, target_percentile, tie_break_epsilon,
                    cluster_id_generator,
                    max_size=(config.split_max_size if config.split_max_size is not None
                              else config.max_full_gaphack_size),
                    width_floor=width_floor,
                    gap_rules=resolved.gap_rules if resolved is not None else None)
                logger.info(f"Split pass: {final_stats['split_pass']}")
            if config.placement:
                final_clusters, final_stats["singletons_placed"] = place_singletons(
                    final_clusters, store, max_lump, margin=placement_margin, width_floor=width_floor)
                logger.info(f"Placed {final_stats['singletons_placed']} singletons")
            tracking_info.clusters_after = final_clusters
            tracking_info.summary_stats.update({
                "clusters_after": len(final_clusters),
                "cluster_count_change": len(final_clusters) - len(all_clusters),
                "final_stages": final_stats,
            })

        # The second level of the result: what the fallback cut makes of each finished cluster,
        # with each cluster's width and its gap to the nearest other cluster. Partials are
        # placed afterwards and belong to no piece
        if store is not None and resolved is not None and resolved.fallback_cut is not None:
            from .refine_nogap import cluster_pieces, describe_clusters
            pieces = cluster_pieces(final_clusters, store, resolved.fallback_cutoff, target_percentile,
                                    tie_break_epsilon)
            tracking_info.cluster_pieces = pieces
            tracking_info.cluster_table = describe_clusters(final_clusters, store, target_percentile, pieces,
                                                            width_floor=width_floor or 0.0)
            divided = [cid for cid, parts in pieces.items() if len(parts) > 1]
            tracking_info.summary_stats["pieces"] = {
                "cut_mismatches": resolved.fallback_cut,
                "clusters_with_pieces": len(divided),
                "sequences_in_them": sum(len(final_clusters[cid]) for cid in divided),
                "pieces": sum(len(parts) for parts in pieces.values()),
            }
            logger.info(f"Pieces at {resolved.fallback_cut} mismatches: {tracking_info.summary_stats['pieces']}")

        if config.partial_fraction is not None:
            from .refine_partials import place_partials
            # Partial distances are per aligned base, so max_lump applies here as a proportion:
            # a fixed count would allow twice the divergence on a half-length partial
            final_clusters, records = place_partials(
                final_clusters, partial_headers, sequence_of, max_lump, cluster_id_generator,
                hp_normalize_min_length=hp_normalize_min_length, workers=config.num_threads)
            status_counts: Dict[str, int] = {}
            for record in records:
                status_counts[record["status"]] = status_counts.get(record["status"], 0) + 1
            logger.info(f"Partials: {status_counts}")
            tracking_info.clusters_after = final_clusters
            tracking_info.partial_placements = records
            tracking_info.summary_stats.update({
                "clusters_after": len(final_clusters),
                "cluster_count_change": len(final_clusters) - len(all_clusters),
                "partials": {"set_aside": len(records), **status_counts},
            })

        if store is not None and config.distance_cache is not None:
            store.save_or_warn(config.distance_cache)
    finally:
        if owns_store:
            store.close()

    # Every sequence that came in must go out. Checked here because a loss is silent otherwise:
    # the clusters that remain are still a valid partition of what is left
    lost = input_headers - {h for members in final_clusters.values() for h in members}
    if lost:
        raise RuntimeError(
            f"{len(lost)} of the input sequences are missing from the refined clusters "
            f"(for example {min(lost)}). No result was written; please report this.")

    logger.info("=" * 80)
    logger.info(f"ITERATIVE REFINEMENT COMPLETE")
    logger.info(f"Final result: {len(all_clusters)} clusters → {len(final_clusters)} clusters "
               f"({len(final_clusters) - len(all_clusters):+d})")
    logger.info("=" * 80)

    return final_clusters, tracking_info


# ============================================================================
# Legacy functions removed (replaced by iterative refinement)
# ============================================================================
# - find_connected_close_components() → replaced by radius-based seeding
# - expand_context_for_gap_optimization() → replaced by build_refinement_scope()
# - refine_close_clusters() → replaced by iterative_refinement()
# - resolve_conflicts() → conflicts now handled by iterative refinement
# - find_conflict_components() → no longer needed
# - pass1_resolve_and_split() → removed (redundant with iterative refinement)
# See docs/REFINEMENT_DESIGN.md for migration details


def verify_no_conflicts(clusters: Dict[str, List[str]],
                                   original_conflicts: Optional[Dict[str, List[str]]] = None,
                                   context: str = "final") -> Dict[str, any]:
    """Perform comprehensive verification of cluster assignments for conflict-free property.

    Scans all cluster assignments to detect:
    1. Remaining conflicts (sequences in multiple clusters)
    2. Assignment coverage and consistency
    3. Comparison with original conflict set if provided

    Args:
        clusters: Dictionary mapping cluster_id -> list of sequence headers
        original_conflicts: Optional original conflicts for comparison
        context: Context string for logging (e.g., "final", "after_resolution")

    Returns:
        Dictionary with verification results:
        - 'conflicts': Dict[str, List[str]] - remaining conflicts
        - 'conflict_count': int - number of conflicted sequences
        - 'total_sequences': int - total unique sequences across all clusters
        - 'total_assignments': int - total sequence assignments (with duplicates)
        - 'no_conflicts': bool - True if conflict-free (no conflicts)
        - 'new_conflicts': Dict[str, List[str]] - conflicts not in original set
        - 'unresolved_conflicts': Dict[str, List[str]] - original conflicts still present
        - 'resolved_conflicts': Dict[str, List[str]] - original conflicts that were resolved
    """
    logger.info(f"Performing comprehensive conflict-free verification ({context})")

    # Build sequence -> cluster mapping to detect conflicts
    sequence_assignments = defaultdict(list)
    total_assignments = 0

    for cluster_id, sequence_headers in clusters.items():
        for seq_header in sequence_headers:
            sequence_assignments[seq_header].append(cluster_id)
            total_assignments += 1

    # Identify current conflicts
    current_conflicts = {}
    for seq_header, cluster_list in sequence_assignments.items():
        if len(cluster_list) > 1:
            current_conflicts[seq_header] = sorted(cluster_list)  # Sort for consistency

    # Calculate basic metrics
    total_sequences = len(sequence_assignments)
    conflict_count = len(current_conflicts)
    no_conflicts = conflict_count == 0

    # Compare with original conflicts if provided
    new_conflicts = {}
    unresolved_conflicts = {}
    resolved_conflicts = {}

    if original_conflicts:
        # Find conflicts that are new (not in original set)
        for seq_id, cluster_ids in current_conflicts.items():
            if seq_id not in original_conflicts:
                new_conflicts[seq_id] = cluster_ids

        # Check resolution status of original conflicts
        for seq_id, original_cluster_ids in original_conflicts.items():
            if seq_id in current_conflicts:
                # Conflict still exists - check if it's the same or different
                current_cluster_ids = current_conflicts[seq_id]
                unresolved_conflicts[seq_id] = {
                    'original': sorted(original_cluster_ids),
                    'current': sorted(current_cluster_ids)
                }
            else:
                # Conflict was resolved
                resolved_conflicts[seq_id] = original_cluster_ids

    # Log verification results
    logger.info(f"conflict-free Verification Results ({context}):")
    logger.info(f"  Total sequences: {total_sequences}")
    logger.info(f"  Total assignments: {total_assignments}")
    logger.info(f"  Conflicted sequences: {conflict_count}")
    logger.info(f"  conflict-free property satisfied: {no_conflicts}")

    if original_conflicts:
        original_count = len(original_conflicts)
        resolved_count = len(resolved_conflicts)
        unresolved_count = len(unresolved_conflicts)
        new_count = len(new_conflicts)

        logger.info(f"  Original conflicts: {original_count}")
        logger.info(f"  Resolved conflicts: {resolved_count}")
        logger.info(f"  Unresolved conflicts: {unresolved_count}")
        logger.info(f"  New conflicts: {new_count}")

        if resolved_count > 0:
            resolution_rate = (resolved_count / original_count) * 100
            logger.info(f"  Resolution rate: {resolution_rate:.1f}%")

    # Log detailed conflict information for debugging
    if current_conflicts:
        logger.warning(f"conflict-free property violated: {conflict_count} sequences in multiple clusters")
        if conflict_count <= 10:  # Log details for small conflict sets
            for seq_id, cluster_ids in current_conflicts.items():
                logger.warning(f"  Conflict: {seq_id} → clusters {cluster_ids}")
        else:
            # Sample of conflicts for large sets
            sample_conflicts = list(current_conflicts.items())[:5]
            for seq_id, cluster_ids in sample_conflicts:
                logger.warning(f"  Conflict: {seq_id} → clusters {cluster_ids}")
            logger.warning(f"  ... and {conflict_count - 5} more conflicts")

    if new_conflicts:
        logger.error(f"NEW conflicts detected: {len(new_conflicts)} sequences have conflicts not in original set")
        for seq_id, cluster_ids in new_conflicts.items():
            logger.error(f"  New conflict: {seq_id} → clusters {cluster_ids}")

    if unresolved_conflicts:
        logger.warning(f"UNRESOLVED conflicts: {len(unresolved_conflicts)} original conflicts remain")
        for seq_id, conflict_info in list(unresolved_conflicts.items())[:5]:  # Log first 5
            orig_clusters = conflict_info['original']
            curr_clusters = conflict_info['current']
            logger.warning(f"  Unresolved: {seq_id} → was {orig_clusters}, now {curr_clusters}")

    # Final status determination - critical for catching missed conflicts
    if context.startswith("final"):
        if no_conflicts:
            logger.info(f"✓ FINAL VERIFICATION PASSED: conflict-free property satisfied - no conflicts detected in final cluster assignments")
        else:
            logger.error(f"✗ FINAL VERIFICATION FAILED: conflict-free property violated - {conflict_count} conflicts remain in final output")
            logger.error("This indicates conflicts were missed or introduced during processing!")

        # Log summary of what was processed
        logger.info(f"Final verification summary: {total_sequences} sequences across {len(clusters)} clusters")

        # If this is truly the final verification, any conflicts are critical
        if conflict_count > 0:
            logger.error("CRITICAL: Final output contains conflicts - clustering is not conflict-free!")
            logger.error("This may indicate:")
            logger.error("  1. Conflicts exceeded MAX_FULL_GAPHACK_SIZE and were skipped")
            logger.error("  2. New conflicts were introduced during full gapHACk refinement")
            logger.error("  3. Scope expansion was insufficient to capture all related conflicts")
            logger.error("  4. Multi-cluster conflicts were not properly handled")

    # Return comprehensive results
    return {
        'conflicts': current_conflicts,
        'conflict_count': conflict_count,
        'total_sequences': total_sequences,
        'total_assignments': total_assignments,
        'no_conflicts': no_conflicts,
        'new_conflicts': new_conflicts,
        'unresolved_conflicts': unresolved_conflicts,
        'resolved_conflicts': resolved_conflicts,
        'verification_context': context,
        'critical_failure': context.startswith("final") and not no_conflicts
    }