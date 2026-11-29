"""
gapHACk: Gap-Optimized Hierarchical Agglomerative Clustering

A Python package for DNA barcode clustering that optimizes for the barcode gap
between intra-species and inter-species genetic distances.
"""

from .version import __version__

from .core import GapOptimizedClustering
from .gap_histogram import HistogramGapClustering
from .target_clustering import TargetModeClustering
from .distance_providers import (
    DistanceProvider,
    MSACachedDistanceProvider,
    PairwiseDistanceProvider,
    PrecomputedDistanceProvider,
    MSAAlignmentError
)
from .refine_thresholds import resolve_core_thresholds
from .utils import (
    calculate_distance_matrix,
    load_sequences_from_fasta,
    orient_sequences,
    save_clusters_to_file,
    format_cluster_output,
    validate_sequences
)
from .analyze import (
    calculate_intra_cluster_distances,
    calculate_inter_cluster_distances,
    calculate_percentiles,
    calculate_barcode_gap_metrics,
    create_histogram,
    create_combined_histogram,
    format_analysis_report
)

__all__ = [
    "GapOptimizedClustering",
    "HistogramGapClustering",
    "TargetModeClustering",
    "DistanceProvider",
    "MSACachedDistanceProvider",
    "PairwiseDistanceProvider",
    "PrecomputedDistanceProvider",
    "MSAAlignmentError",
    "resolve_core_thresholds",
    "calculate_distance_matrix",
    "load_sequences_from_fasta",
    "orient_sequences",
    "save_clusters_to_file",
    "format_cluster_output",
    "validate_sequences",
    "calculate_intra_cluster_distances",
    "calculate_inter_cluster_distances",
    "calculate_percentiles",
    "calculate_barcode_gap_metrics",
    "create_histogram",
    "create_combined_histogram",
    "format_analysis_report"
]