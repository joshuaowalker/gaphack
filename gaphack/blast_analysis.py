"""
BLAST result analysis for gapHACk.

This module analyzes BLAST results to identify sequences that cluster with
the query using gap-optimized clustering.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple
import numpy as np

from .target_clustering import GAP_TIE_TOLERANCE, TargetModeClustering
from .refine_nogap import MERGE_MIN_GAP
from .distance_providers import (MSACachedDistanceProvider, PairwiseDistanceProvider,
                                 SubsetDistanceProvider)
from .utils import MSAAlignmentError

logger = logging.getLogger(__name__)


@dataclass
class HistogramData:
    """Histogram data with non-empty bins only."""
    bin_width_percent: float  # Width of each bin in identity percentage points
    bin_starts: List[float]  # Starting identity % for each non-empty bin
    counts: List[int]  # Count of values in each bin
    frequencies: List[float]  # Normalized frequencies (sum to 1.0)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "bin_width_percent": self.bin_width_percent,
            "bin_starts": [round(b, 2) for b in self.bin_starts],
            "counts": self.counts,
            "frequencies": [round(f, 4) for f in self.frequencies]
        }


# Percentiles at which the query cluster is compared with the nearest cluster
GAP_PERCENTILES = (90, 95, 100)

# Named percentiles reported for every identity distribution
_SUMMARY_PERCENTILES = (("p5", 5), ("p10", 10), ("p25", 25), ("median", 50),
                        ("p75", 75), ("p90", 90), ("p95", 95))


def _round_identity(val: Optional[float]) -> Optional[float]:
    """Round identity to 2 decimal places (e.g., 99.63%)."""
    return round(val, 2) if val is not None else None


@dataclass
class IdentityDistribution:
    """Identity % (normalized, as used by clustering) of every pair in a set of pairs."""
    values: List[float]

    def summary(self) -> Dict[str, Optional[float]]:
        """count, min, p5, p10, p25, median, p75, p90, p95, max and mean (None when empty)."""
        result: Dict[str, Optional[float]] = {"count": len(self.values)}
        if not self.values:
            result.update({"min": None, **{name: None for name, _ in _SUMMARY_PERCENTILES},
                           "max": None, "mean": None})
            return result
        arr = np.asarray(self.values, dtype=float)
        result["min"] = float(arr.min())
        for name, pct in _SUMMARY_PERCENTILES:
            result[name] = float(np.percentile(arr, pct))
        result["max"] = float(arr.max())
        result["mean"] = float(arr.mean())
        return result

    def summary_dict(self) -> Dict[str, Any]:
        """summary() rounded for JSON."""
        return {k: (v if k == "count" else _round_identity(v)) for k, v in self.summary().items()}

    def histogram(self, bin_width: float = 0.5) -> Optional["HistogramData"]:
        return _build_histogram(self.values, bin_width=bin_width)


@dataclass
class PercentileGap:
    """Barcode gap at one percentile, in identity percentage points.

    At percentile P, the query cluster's within-cluster identities are cut at their
    (100-P)th percentile and the between-cluster identities at their Pth percentile, so
    P100 compares the lowest identity within the query cluster with the highest identity
    between the clusters. A positive gap means the clusters separate at that percentile.
    """
    percentile: int
    intra_lower_identity: float
    inter_upper_identity: float
    gap_size_percent: float
    gap_exists: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intra_lower_identity": _round_identity(self.intra_lower_identity),
            "inter_upper_identity": _round_identity(self.inter_upper_identity),
            "gap_size_percent": _round_identity(self.gap_size_percent),
            "gap_exists": self.gap_exists,
        }


def _percentile_gap(intra: List[float], inter: List[float], percentile: int,
                    ceiling: Optional[float] = None) -> Optional[PercentileGap]:
    """Gap between within-cluster and between-cluster identities at one percentile. With a
    ``ceiling`` (100% less the presumed width) the within-cluster side is taken as no higher,
    and a cluster of one sequence as exactly that."""
    if not inter or (not intra and ceiling is None):
        return None
    intra_lower = float(np.percentile(intra, 100 - percentile)) if intra else ceiling
    if ceiling is not None:
        intra_lower = min(intra_lower, ceiling)
    inter_upper = float(np.percentile(inter, percentile))
    gap = intra_lower - inter_upper
    return PercentileGap(percentile=percentile, intra_lower_identity=intra_lower,
                         inter_upper_identity=inter_upper, gap_size_percent=gap,
                         gap_exists=gap > 100 * GAP_TIE_TOLERANCE)


@dataclass
class NearestClusterResult:
    """The cluster nearest to the query cluster, and how the two compare.

    The seed is the sequence outside the query cluster that is closest to it (the same
    percentile linkage target mode uses to grow a cluster). The nearest cluster is then
    grown from that seed by target mode over the sequences outside the query cluster,
    with the same thresholds and the same alignment.
    """
    seed_index: int
    seed_id: str
    seed_linkage_identity: Optional[float]  # Identity % of the seed to the query cluster (linkage)
    member_indices: List[int]  # 0-based input positions, sorted
    medoid_index: int
    medoid_id: str
    nearest_pairwise: IdentityDistribution  # Pairs within the nearest cluster
    query_pairwise: IdentityDistribution  # Pairs within the query cluster
    between: IdentityDistribution  # Every query-cluster member against every nearest-cluster member
    gaps: Dict[int, Optional[PercentileGap]]  # Keyed by percentile (GAP_PERCENTILES)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed_id": self.seed_id,
            "seed_index": self.seed_index,
            "seed_linkage_identity": _round_identity(self.seed_linkage_identity),
            "size": len(self.member_indices),
            "medoid_id": self.medoid_id,
            "medoid_index": self.medoid_index,
            "pairwise_identity": self.nearest_pairwise.summary_dict(),
            "comparison": {
                "query_cluster_pairwise_identity": self.query_pairwise.summary_dict(),
                "between_clusters_identity": self.between.summary_dict(),
                "gaps": {f"p{p}": (gap.to_dict() if gap else None) for p, gap in self.gaps.items()},
            },
        }


@dataclass
class AltGap:
    """Another grouping of the query that a barcode gap marks out, besides the query cluster.

    The query's cluster grows one sequence at a time, closest first, and every size along the
    way is scored by its gap (all pairs within against all pairs across). The query cluster is
    the size with the widest gap; an alternative is another peak of the gap, of at least one
    mismatch and rising at least one mismatch above the dip that separates it from a wider gap.
    The sizes nest, so an alternative lies inside the query cluster or around it.
    """
    member_indices: List[int]  # 0-based input positions, sorted
    relation: str  # "inside" (fewer sequences than the query cluster) or "around" (more)
    beyond_max_lump: bool  # only found by looking past max-lump (alt_gaps_max_lump_mismatches)
    gap_percent: Dict[str, Optional[float]]  # the gap in identity points, "p<target>" and "p100"
    lowest_identity_to_query: Optional[float]  # normalized identity % of the farthest member

    def to_dict(self) -> Dict[str, Any]:
        return {
            "size": len(self.member_indices),
            "relation": self.relation,
            "beyond_max_lump": self.beyond_max_lump,
            "gap_percent": {k: _round_identity(v) for k, v in self.gap_percent.items()},
            "lowest_identity_to_query": _round_identity(self.lowest_identity_to_query),
            "member_indices": self.member_indices,
        }


@dataclass
class SequenceResult:
    """Result for a single sequence in the BLAST analysis."""
    index: int  # 0-based position in input (index 0 is the query)
    id: str
    in_query_cluster: bool
    identity_to_query: Optional[float]  # Pairwise identity % (comparable to BLAST)
    identity_to_query_normalized: Optional[float]  # Normalized identity % (used by clustering)
    identity_to_medoid_normalized: Optional[float]  # Identity % to query cluster medoid
    identity_to_nearest_non_member_normalized: Optional[float]  # For members: identity % to nearest non-member
    in_nearest_cluster: Optional[bool] = None  # None unless a nearest cluster was found


@dataclass
class BlastAnalysisResult:
    """Complete result from BLAST analysis."""
    # Query information
    query_id: str
    query_length: int

    # Summary statistics
    total_sequences: int
    query_cluster_size: int
    barcode_gap_found: bool
    # Gap size as percentage; None when undefined: no sequence outside the query cluster (a
    # query alone has a gap since 0.9.0, through the presumed width)
    gap_size_percent: Optional[float]

    # Query cluster medoid (most representative sequence)
    medoid_id: Optional[str]  # Header of the medoid sequence
    medoid_index: Optional[int]  # 0-based index of the medoid in input

    # Intra-cluster identity distribution (within query cluster)
    intra_cluster_identity: Dict[str, Optional[float]]  # min, p5, median, p95, max (in %)

    # Identity to nearest sequence outside query cluster
    nearest_non_member_identity: Optional[float]

    # Per-sequence results
    sequences: List[SequenceResult]

    # Diagnostic information
    method: str
    min_split: float
    max_lump: float
    normalization_length: int
    distance_metric: str
    warnings: List[str] = field(default_factory=list)

    # Histograms for visualization (in diagnostics)
    intra_cluster_histogram: Optional[HistogramData] = None
    inter_cluster_histogram: Optional[HistogramData] = None

    # Linkage/gap percentile used to grow the cluster(s)
    target_percentile: Optional[int] = None

    # How pairs were aligned: "affine" (each pair on its own) or "spoa" (one alignment of all)
    distance_method: str = "affine"

    # The thresholds in whole mismatches at normalization_length (None: they were given as
    # fractions). min_split and max_lump above are then these counts divided by that length.
    min_split_mismatches: Optional[int] = None
    max_lump_mismatches: Optional[int] = None

    # The width presumed for a query cluster too tight to show its own (a query alone, or
    # identical or near-identical records), in mismatches at normalization_length and as a
    # fraction of it. None for a result that analyzed nothing.
    presumed_width_mismatches: Optional[float] = None
    presumed_width: Optional[float] = None

    # Nearest cluster (only when requested; None if none could be formed)
    nearest_cluster_requested: bool = False
    nearest_cluster: Optional[NearestClusterResult] = None

    # Other groupings of the query with a barcode gap, nearest the query first (see AltGap)
    alt_gaps: List[AltGap] = field(default_factory=list)
    alt_gaps_max_lump_mismatches: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        round_identity = _round_identity

        # Round intra_cluster_identity values
        intra_rounded = {
            k: round_identity(v) for k, v in self.intra_cluster_identity.items()
        }

        result = {
            "query": {
                "id": self.query_id,
                "length": self.query_length
            },
            "summary": {
                "total_sequences": self.total_sequences,
                "query_cluster_size": self.query_cluster_size,
                "barcode_gap_found": self.barcode_gap_found,
                "gap_size_percent": round(self.gap_size_percent, 2) if self.gap_size_percent is not None else None,
                "medoid_id": self.medoid_id,
                "medoid_index": self.medoid_index,
                "intra_cluster_identity": intra_rounded,
                "nearest_non_member_identity": round_identity(self.nearest_non_member_identity)
            },
            "sequences": [
                {
                    "index": seq.index,
                    "id": seq.id,
                    "in_query_cluster": seq.in_query_cluster,
                    "identity_to_query": round_identity(seq.identity_to_query),
                    "identity_to_query_normalized": round_identity(seq.identity_to_query_normalized),
                    "identity_to_medoid_normalized": round_identity(seq.identity_to_medoid_normalized),
                    "identity_to_nearest_non_member_normalized": round_identity(seq.identity_to_nearest_non_member_normalized)
                }
                for seq in self.sequences
            ],
            "diagnostics": {
                "method": self.method,
                "min_split": self.min_split,
                "max_lump": self.max_lump,
                "min_split_mismatches": self.min_split_mismatches,
                "max_lump_mismatches": self.max_lump_mismatches,
                "presumed_width": self.presumed_width,
                "presumed_width_mismatches": self.presumed_width_mismatches,
                "target_percentile": self.target_percentile,
                "normalization_length": self.normalization_length,
                "distance_method": self.distance_method,
                "identity_metric": self.distance_metric,
                "warnings": self.warnings,
                "histograms": {
                    "intra_cluster": self.intra_cluster_histogram.to_dict() if self.intra_cluster_histogram else None,
                    "inter_cluster": self.inter_cluster_histogram.to_dict() if self.inter_cluster_histogram else None
                }
            }
        }

        result["alt_gaps"] = [alt.to_dict() for alt in self.alt_gaps]
        result["diagnostics"]["alt_gaps_max_lump_mismatches"] = self.alt_gaps_max_lump_mismatches

        # Nearest-cluster output appears only when it was requested, so the default
        # output is unchanged; when requested, null marks "no nearest cluster found".
        if self.nearest_cluster_requested:
            nearest = self.nearest_cluster
            result["nearest_cluster"] = nearest.to_dict() if nearest else None
            for seq_dict, seq in zip(result["sequences"], self.sequences):
                seq_dict["in_nearest_cluster"] = seq.in_nearest_cluster
            histograms = result["diagnostics"]["histograms"]
            nearest_hist = nearest.nearest_pairwise.histogram() if nearest else None
            between_hist = nearest.between.histogram() if nearest else None
            histograms["nearest_cluster_intra"] = nearest_hist.to_dict() if nearest_hist else None
            histograms["between_clusters"] = between_hist.to_dict() if between_hist else None

        return result


def _distance_to_identity(distance: Optional[float]) -> Optional[float]:
    """Convert distance (0-1) to identity percentage (0-100).

    Identity = (1 - distance) * 100
    e.g., distance 0.0037 → identity 99.63%
    """
    if distance is None or np.isnan(distance):
        return None
    return (1.0 - distance) * 100.0


def _build_histogram(values: List[float], bin_width: float = 0.5) -> Optional[HistogramData]:
    """Build a histogram from identity values, omitting empty bins.

    Args:
        values: List of identity percentages (0-100)
        bin_width: Width of each bin in percentage points (default 0.5%)

    Returns:
        HistogramData with non-empty bins, or None if no valid values
    """
    if not values:
        return None

    # Filter out invalid values
    valid_values = [v for v in values if v is not None and not np.isnan(v)]
    if not valid_values:
        return None

    # Determine bin edges based on data range
    min_val = min(valid_values)
    max_val = max(valid_values)

    # Align bin edges to bin_width boundaries
    # e.g., if min_val=98.3 and bin_width=0.5, start at 98.0
    bin_start = np.floor(min_val / bin_width) * bin_width
    bin_end = np.ceil(max_val / bin_width) * bin_width + bin_width

    # Create bin edges
    bin_edges = np.arange(bin_start, bin_end + bin_width, bin_width)

    # Compute histogram
    counts, edges = np.histogram(valid_values, bins=bin_edges)

    # Filter to non-empty bins only
    non_empty_bins = []
    non_empty_counts = []
    for i, count in enumerate(counts):
        if count > 0:
            non_empty_bins.append(float(edges[i]))
            non_empty_counts.append(int(count))

    if not non_empty_bins:
        return None

    # Compute frequencies (normalized to sum to 1.0)
    total = sum(non_empty_counts)
    frequencies = [c / total for c in non_empty_counts]

    return HistogramData(
        bin_width_percent=bin_width,
        bin_starts=non_empty_bins,
        counts=non_empty_counts,
        frequencies=frequencies
    )


class BlastAnalyzer:
    """
    Analyze BLAST results to identify sequences in the query's cluster.

    Uses gap-optimized target mode clustering to determine which sequences
    from a BLAST search cluster with the query sequence.
    """

    def __init__(self,
                 min_split: Optional[float] = None,
                 max_lump: Optional[float] = None,
                 target_percentile: int = 95,
                 show_progress: bool = True,
                 find_nearest_cluster: bool = False,
                 hp_normalize_min_length: int = 6,
                 distance_method: str = "affine",
                 min_split_mismatches: Optional[int] = None,
                 max_lump_mismatches: Optional[int] = None,
                 presumed_width_mismatches: Optional[float] = None,
                 alt_gaps_max_lump_mismatches: Optional[int] = None):
        """
        Initialize the BLAST analyzer.

        The two thresholds are whole numbers of mismatches by default, applied at the median
        length of the sequences analyzed: 6 and 12 on full ITS (medians of 500 to 699 bp),
        scaled with the length elsewhere. Counts given are used as given.

        Args:
            min_split: Deprecated: the minimum distance to split clusters as a fraction of the
                median length. If this or max_lump is given, both thresholds are fractions (the
                other at its earlier default, 0.01 and 0.02) and no count may be given.
            max_lump: Deprecated: the maximum distance to lump clusters, as a fraction
            min_split_mismatches: Sequences up to this many mismatches from the query's cluster
                always join it (default 6 on full ITS)
            max_lump_mismatches: Sequences more than this many mismatches away never join it
                (default 12 on full ITS)
            presumed_width_mismatches: No query cluster is taken as narrower than this, and a
                query alone is taken as this wide, as if a second record of it lay that far
                away: one record, identical records and records closer than this are treated
                alike (default: half of min-split, 3 mismatches on full ITS; need not be whole).
                Identical sequences are also counted once.
            alt_gaps_max_lump_mismatches: Also look for other groupings of the query with a
                barcode gap (alt_gaps) up to this many mismatches, beyond max-lump; they are
                flagged beyond_max_lump. Default: only within max-lump. The query cluster itself
                never goes beyond max-lump.
            target_percentile: Percentile for linkage and gap optimization
                (default: 95, as in gaphack --target; 100 is complete linkage, the default
                before 0.8.0)
            show_progress: Whether to show progress bars
            find_nearest_cluster: Also grow the cluster nearest to the query cluster and
                compare the two (see NearestClusterResult)
            hp_normalize_min_length: Homopolymer length differences in runs shorter than this
                count as edits (adjusted-identity's hp_normalize_min_length)
            distance_method: "affine" (default) aligns every pair on its own, in this process,
                when the analysis first needs it: a distance does not depend on the other
                sequences or on their order, and no external program is needed. "spoa" reads
                all distances from one SPOA alignment of the input, as releases before 0.8.0
                did: several times faster on a page of hits, but dependent on input order.

        Raises:
            ValueError: If the thresholds are negative, contradict each other or mix counts
                with fractions, if target_percentile is not in 1-100, or if distance_method is
                not one of the two
        """
        from .utils import check_distance_method
        from .refine_thresholds import core_threshold_mode, resolve_core_thresholds
        self.distance_method = check_distance_method(distance_method)
        if min_split is not None and min_split < 0:
            raise ValueError("min_split must be non-negative")
        if max_lump is not None and max_lump < 0:
            raise ValueError("max_lump must be non-negative")
        # Whatever does not need the median length is checked here, not at analyze()
        if core_threshold_mode(min_split_mismatches, max_lump_mismatches, min_split, max_lump) == "fractions":
            fractions = resolve_core_thresholds(600, min_split=min_split, max_lump=max_lump)
            min_split, max_lump = fractions.min_split, fractions.max_lump
        # Python ints whatever integer type was given: they are written to JSON
        self.min_split_mismatches = None if min_split_mismatches is None else int(min_split_mismatches)
        self.max_lump_mismatches = None if max_lump_mismatches is None else int(max_lump_mismatches)
        from .refine_thresholds import check_presumed_width
        self.presumed_width_mismatches = (None if presumed_width_mismatches is None
                                          else check_presumed_width(presumed_width_mismatches))
        from .refine_thresholds import _whole_count
        self.alt_gaps_max_lump_mismatches = _whole_count("alt_gaps_max_lump_mismatches",
                                                         alt_gaps_max_lump_mismatches)
        if not 1 <= target_percentile <= 100:
            raise ValueError("target_percentile must be between 1 and 100")

        self.min_split = min_split
        self.max_lump = max_lump
        self.target_percentile = target_percentile
        self.show_progress = show_progress
        self.find_nearest_cluster = find_nearest_cluster
        self.hp_normalize_min_length = hp_normalize_min_length

    def _reported_thresholds(self, length: int):
        """(min_split, max_lump, the two counts) for a result that analyzed nothing."""
        from .refine_thresholds import resolve_core_thresholds
        try:
            thresholds = resolve_core_thresholds(max(length, 1), self.min_split_mismatches,
                                                 self.max_lump_mismatches, self.min_split, self.max_lump)
        except ValueError:
            return None, None, self.min_split_mismatches, self.max_lump_mismatches
        return (*thresholds.reported, thresholds.min_split_mismatches, thresholds.max_lump_mismatches)

    def _alternatives_max_lump(self, thresholds) -> Optional[float]:
        """How far to look for alt_gaps, as a distance (None: max-lump)."""
        count = self.alt_gaps_max_lump_mismatches
        if count is None:
            return None
        from .refine_distances import mismatch_threshold
        cutoff = mismatch_threshold(count, thresholds.length)
        if cutoff < thresholds.max_lump:
            raise ValueError(f"alt_gaps_max_lump_mismatches ({count}) must be at least max-lump "
                             f"({thresholds.describe()})")
        return cutoff

    def _alt_gaps(self, metrics: Dict, identities_to_query: Dict) -> List[AltGap]:
        alternatives = []
        for alt in metrics.get('alternatives', []):
            members = sorted(alt['target_cluster'])
            identities = [identities_to_query.get(i, {}).get('normalized') for i in members if i != 0]
            identities = [x for x in identities if x is not None and not np.isnan(x)]
            gap = {}
            for p in sorted({self.target_percentile, 100}):
                value = alt['gap_metrics'].get(f'p{p}', {}).get('gap_size')
                gap[f"p{p}"] = None if value is None else 100.0 * value
            alternatives.append(AltGap(member_indices=members, relation=alt['relation'],
                                       beyond_max_lump=alt['beyond_max_lump'], gap_percent=gap,
                                       lowest_identity_to_query=min(identities) if identities else None))
        return alternatives

    def _identity_ceiling(self, thresholds) -> float:
        """100% less the presumed width: the highest identity a cluster's spread is taken at."""
        return 100.0 * (1.0 - thresholds.presumed_width_mismatches(self.presumed_width_mismatches) / thresholds.length)

    def thresholds_for(self, length: int):
        """The two thresholds for sequences of this median length (a CoreThresholds).

        Raises ValueError if they contradict each other at this length, which only default
        counts scaled to an unusual length can make them do.
        """
        from .refine_thresholds import SCALED_DEFAULTS_WARNING, resolve_core_thresholds
        thresholds = resolve_core_thresholds(length, self.min_split_mismatches, self.max_lump_mismatches,
                                             self.min_split, self.max_lump)
        if thresholds.scaled_defaults:
            logger.warning(SCALED_DEFAULTS_WARNING.format(length=length))
        return thresholds

    def analyze(self,
                sequences: List[str],
                headers: List[str]) -> BlastAnalysisResult:
        """
        Analyze sequences where the first sequence is the query.

        Args:
            sequences: List of DNA sequences (first is query)
            headers: List of sequence headers/IDs (first is query)

        Returns:
            BlastAnalysisResult with classification and metrics
        """
        if len(sequences) < 2:
            return self._create_insufficient_data_result(sequences, headers)

        query_seq = sequences[0]
        query_id = headers[0]
        query_length = len(query_seq)

        warnings = []

        if self.distance_method == "affine":
            # Each pair is aligned on its own when it is first needed; nothing can fail here
            distance_provider = PairwiseDistanceProvider(
                sequences, headers, hp_normalize_min_length=self.hp_normalize_min_length)
        else:
            # One SPOA alignment of all sequences
            try:
                logger.info(f"Creating MSA for {len(sequences)} sequences...")
                distance_provider = MSACachedDistanceProvider(sequences, headers,
                                                                 hp_normalize_min_length=self.hp_normalize_min_length)
            except MSAAlignmentError as e:
                logger.error(f"MSA alignment failed: {e}")
                return self._create_alignment_error_result(sequences, headers, str(e))

        thresholds = self.thresholds_for(distance_provider.normalization_length)

        # Run target mode clustering with query as seed
        logger.info(f"Running target mode clustering ({thresholds.describe()})...")
        clustering = TargetModeClustering(
            min_split=thresholds.min_split,
            max_lump=thresholds.max_lump,
            target_percentile=self.target_percentile,
            show_progress=self.show_progress,
            presumed_width=thresholds.presumed_width(self.presumed_width_mismatches),
            alternative_min_gap=(MERGE_MIN_GAP - 1e-6) / thresholds.length,
            alternatives_max_lump=self._alternatives_max_lump(thresholds)
        )

        target_cluster, remaining, metrics = clustering.cluster(
            distance_provider,
            target_indices=[0],  # Query is first sequence
            sequences=sequences
        )

        # Extract identities to query for all sequences
        identities_to_query = self._extract_identities_to_query(distance_provider, len(sequences))

        # Determine query cluster set (sequences in target cluster)
        query_cluster_set = set(target_cluster)

        # Find the medoid of the query cluster
        medoid_idx = self._find_query_cluster_medoid(
            distance_provider,
            list(query_cluster_set)
        )
        medoid_id = headers[medoid_idx]

        # Extract identities to medoid for all sequences
        identities_to_medoid = self._extract_identities_to_medoid(
            distance_provider,
            medoid_idx,
            len(sequences)
        )

        # Compute identities to nearest non-member for cluster members
        remaining_set = set(remaining)
        identities_to_nearest_non_member = self._compute_identities_to_nearest_non_member(
            distance_provider,
            query_cluster_set,
            remaining_set,
            len(sequences)
        )

        # Compute gap metrics
        gap_metrics = self._compute_gap_metrics(
            query_cluster_set,
            remaining_set,
            identities_to_query,
            metrics,
            identity_ceiling=self._identity_ceiling(thresholds)
        )

        # Classify each sequence
        sequence_results = self._classify_sequences(
            headers,
            query_cluster_set,
            identities_to_query,
            identities_to_medoid,
            identities_to_nearest_non_member
        )

        # Nearest cluster (optional)
        nearest = None
        if self.find_nearest_cluster:
            nearest = self._analyze_nearest_cluster(
                distance_provider, sequences, headers, sorted(query_cluster_set),
                sorted(remaining_set), warnings, thresholds
            )
            nearest_members = set(nearest.member_indices) if nearest else None
            for seq_result in sequence_results:
                seq_result.in_nearest_cluster = (seq_result.index in nearest_members
                                                 if nearest_members is not None else None)

        # Check for warnings
        if len(target_cluster) == 1:
            warnings.append("Query has no close matches")

        # Check for NaN identities (check the pairwise identity)
        nan_count = sum(1 for d in identities_to_query.values()
                        if d.get('pairwise') is None or
                        (isinstance(d.get('pairwise'), float) and np.isnan(d.get('pairwise'))))
        if nan_count > 0:
            warnings.append(f"{nan_count} sequences had insufficient overlap for distance calculation")

        # Compute histograms for visualization
        # Intra-cluster: all pairwise identities within the query cluster
        all_intra_identities = self._compute_all_intra_cluster_identities(
            distance_provider,
            list(query_cluster_set)
        )
        intra_histogram = _build_histogram(all_intra_identities, bin_width=0.5)

        # Inter-cluster: each member's identity to their nearest non-member
        inter_identities = [
            identities_to_nearest_non_member[idx]
            for idx in query_cluster_set
            if identities_to_nearest_non_member.get(idx) is not None
        ]
        inter_histogram = _build_histogram(inter_identities, bin_width=0.5)

        return BlastAnalysisResult(
            query_id=query_id,
            query_length=query_length,
            total_sequences=len(sequences),
            query_cluster_size=len(target_cluster),
            barcode_gap_found=gap_metrics['gap_found'],
            gap_size_percent=gap_metrics['gap_size_percent'],
            medoid_id=medoid_id,
            medoid_index=medoid_idx,
            intra_cluster_identity=gap_metrics['intra_cluster_identity'],
            nearest_non_member_identity=gap_metrics['nearest_non_member_identity'],
            sequences=sequence_results,
            method="gap-optimized-target-clustering",
            min_split=thresholds.reported[0],
            max_lump=thresholds.reported[1],
            min_split_mismatches=thresholds.min_split_mismatches,
            max_lump_mismatches=thresholds.max_lump_mismatches,
            presumed_width_mismatches=thresholds.presumed_width_mismatches(self.presumed_width_mismatches),
            presumed_width=thresholds.presumed_width_mismatches(self.presumed_width_mismatches) / thresholds.length,
            normalization_length=distance_provider.normalization_length,
            distance_metric="MycoBLAST-adjusted (homopolymer-normalized, indel-normalized)",
            warnings=warnings,
            intra_cluster_histogram=intra_histogram,
            inter_cluster_histogram=inter_histogram,
            target_percentile=self.target_percentile,
            nearest_cluster_requested=self.find_nearest_cluster,
            nearest_cluster=nearest,
            distance_method=self.distance_method,
            alt_gaps=self._alt_gaps(metrics, identities_to_query),
            alt_gaps_max_lump_mismatches=self.alt_gaps_max_lump_mismatches
        )

    def _closest_outsider(self,
                          distance_provider,
                          cluster_indices: List[int],
                          outsider_indices: List[int]) -> Tuple[Optional[int], Optional[float]]:
        """The outsider with the smallest percentile linkage distance to the cluster.

        Same measure target mode uses to pick the next sequence to add. An outsider with
        any distance that could not be computed (NaN) is never chosen; on a tie the
        earlier input position wins. Returns (None, None) when no outsider qualifies.
        """
        best_index, best_linkage = None, float('inf')
        for idx in outsider_indices:
            distances = [distance_provider.get_distance(idx, member) for member in cluster_indices]
            if any(np.isnan(d) for d in distances):
                continue
            linkage = float(np.percentile(distances, self.target_percentile))
            if linkage < best_linkage:
                best_index, best_linkage = idx, linkage
        if best_index is None:
            return None, None
        return best_index, best_linkage

    def _between_identities(self, distance_provider, indices_a: List[int],
                            indices_b: List[int]) -> List[float]:
        """Identity % of every pair with one sequence from each set (NaN pairs skipped)."""
        identities = []
        for a in indices_a:
            for b in indices_b:
                distance = distance_provider.get_distance(a, b)
                if not np.isnan(distance):
                    identities.append(_distance_to_identity(distance))
        return identities

    def _analyze_nearest_cluster(self,
                                 distance_provider,
                                 sequences: List[str],
                                 headers: List[str],
                                 query_cluster: List[int],
                                 outsiders: List[int],
                                 warnings: List[str], thresholds) -> Optional[NearestClusterResult]:
        """Grow the cluster nearest to the query cluster and compare the two.

        Returns None (with a warning) when there is no sequence outside the query cluster,
        or none with usable distances to it.
        """
        if not outsiders:
            warnings.append("No sequences outside the query cluster; no nearest cluster")
            return None

        seed, seed_linkage = self._closest_outsider(distance_provider, query_cluster, outsiders)
        if seed is None:
            warnings.append("No sequence outside the query cluster has usable distances to it; "
                            "no nearest cluster")
            return None

        logger.info("Running target mode clustering for the nearest cluster...")
        subset = SubsetDistanceProvider(distance_provider, outsiders)
        clustering = TargetModeClustering(
            min_split=thresholds.min_split,
            max_lump=thresholds.max_lump,
            target_percentile=self.target_percentile,
            show_progress=self.show_progress,
            presumed_width=thresholds.presumed_width(self.presumed_width_mismatches)
        )
        local_cluster, _, _ = clustering.cluster(
            subset,
            target_indices=[outsiders.index(seed)],
            sequences=[sequences[i] for i in outsiders]
        )
        members = sorted(outsiders[i] for i in local_cluster)
        medoid = self._find_query_cluster_medoid(distance_provider, members)

        query_pairwise = self._compute_all_intra_cluster_identities(distance_provider, query_cluster)
        between = self._between_identities(distance_provider, query_cluster, members)

        return NearestClusterResult(
            seed_index=seed,
            seed_id=headers[seed],
            seed_linkage_identity=_distance_to_identity(seed_linkage),
            member_indices=members,
            medoid_index=medoid,
            medoid_id=headers[medoid],
            nearest_pairwise=IdentityDistribution(self._compute_all_intra_cluster_identities(distance_provider, members)),
            query_pairwise=IdentityDistribution(query_pairwise),
            between=IdentityDistribution(between),
            gaps={p: _percentile_gap(query_pairwise, between, p, self._identity_ceiling(thresholds))
                  for p in GAP_PERCENTILES},
        )

    def _extract_identities_to_query(self,
                                      distance_provider: MSACachedDistanceProvider,
                                      n: int) -> Dict[int, Dict[str, Optional[float]]]:
        """Extract identities from all sequences to the query (index 0).

        Returns:
            Dict mapping sequence index to dict with 'pairwise' and 'normalized' identity %
        """
        identities = {}
        for i in range(n):
            if i == 0:
                identities[i] = {'pairwise': 100.0, 'normalized': 100.0}
            else:
                result = distance_provider.get_distance_detailed(0, i)
                if result.is_valid:
                    identities[i] = {
                        'pairwise': _distance_to_identity(result.distance_pairwise),
                        'normalized': _distance_to_identity(result.distance_normalized)
                    }
                else:
                    identities[i] = {'pairwise': None, 'normalized': None}
        return identities

    def _find_query_cluster_medoid(self,
                                    distance_provider: MSACachedDistanceProvider,
                                    query_cluster_indices: List[int]) -> int:
        """Find the medoid of the query cluster.

        The medoid is the sequence with minimum total distance to all other members.

        Args:
            distance_provider: MSA-based distance provider
            query_cluster_indices: List of sequence indices in the query cluster

        Returns:
            Index of the medoid sequence
        """
        if len(query_cluster_indices) == 0:
            raise ValueError("Cannot find medoid of empty cluster")

        if len(query_cluster_indices) == 1:
            return query_cluster_indices[0]

        min_total_distance = float('inf')
        medoid_idx = query_cluster_indices[0]

        for candidate_idx in query_cluster_indices:
            total_distance = 0.0
            for other_idx in query_cluster_indices:
                if candidate_idx != other_idx:
                    distance = distance_provider.get_distance(candidate_idx, other_idx)
                    if not np.isnan(distance):
                        total_distance += distance

            if total_distance < min_total_distance:
                min_total_distance = total_distance
                medoid_idx = candidate_idx

        return medoid_idx

    def _extract_identities_to_medoid(self,
                                       distance_provider: MSACachedDistanceProvider,
                                       medoid_idx: int,
                                       n: int) -> Dict[int, Optional[float]]:
        """Extract normalized identities from all sequences to the medoid.

        Args:
            distance_provider: MSA-based distance provider
            medoid_idx: Index of the medoid sequence
            n: Total number of sequences

        Returns:
            Dict mapping sequence index to normalized identity % to medoid
        """
        identities = {}
        for i in range(n):
            if i == medoid_idx:
                identities[i] = 100.0
            else:
                result = distance_provider.get_distance_detailed(medoid_idx, i)
                if result.is_valid:
                    identities[i] = _distance_to_identity(result.distance_normalized)
                else:
                    identities[i] = None
        return identities

    def _compute_identities_to_nearest_non_member(self,
                                                   distance_provider: MSACachedDistanceProvider,
                                                   query_cluster_set: set,
                                                   non_member_set: set,
                                                   n: int) -> Dict[int, Optional[float]]:
        """Compute identity to nearest non-member for each cluster member.

        Args:
            distance_provider: MSA-based distance provider
            query_cluster_set: Set of indices in the query cluster
            non_member_set: Set of indices NOT in the query cluster
            n: Total number of sequences

        Returns:
            Dict mapping sequence index to identity % to nearest non-member.
            Only cluster members have values; non-members get None.
        """
        identities = {}

        # Non-members get None
        for idx in range(n):
            if idx not in query_cluster_set:
                identities[idx] = None
                continue

            # For cluster members, find the nearest non-member (highest identity)
            if not non_member_set:
                # No non-members exist
                identities[idx] = None
                continue

            min_distance = float('inf')
            for non_member_idx in non_member_set:
                result = distance_provider.get_distance_detailed(idx, non_member_idx)
                if result.is_valid and result.distance_normalized < min_distance:
                    min_distance = result.distance_normalized

            if min_distance == float('inf'):
                identities[idx] = None
            else:
                identities[idx] = _distance_to_identity(min_distance)

        return identities

    def _compute_all_intra_cluster_identities(self,
                                               distance_provider: MSACachedDistanceProvider,
                                               query_cluster_indices: List[int]) -> List[float]:
        """Compute all pairwise identities within the query cluster.

        Args:
            distance_provider: MSA-based distance provider
            query_cluster_indices: List of sequence indices in the query cluster

        Returns:
            List of identity percentages for all pairs within the cluster
        """
        identities = []
        n = len(query_cluster_indices)

        for i in range(n):
            for j in range(i + 1, n):
                idx_i = query_cluster_indices[i]
                idx_j = query_cluster_indices[j]
                distance = distance_provider.get_distance(idx_i, idx_j)
                if not np.isnan(distance):
                    identities.append(_distance_to_identity(distance))

        return identities

    def _compute_gap_metrics(self,
                             query_cluster_set: set,
                             remaining_set: set,
                             identities_to_query: Dict[int, Dict[str, Optional[float]]],
                             clustering_metrics: Dict,
                             identity_ceiling: Optional[float] = None) -> Dict[str, Any]:
        """Compute barcode gap metrics from clustering results.

        Uses normalized identities since that's what the clustering algorithm uses.
        Gap is computed as: min intra-cluster identity - max inter-cluster identity.
        A positive gap means the lowest identity within the cluster is higher than
        the highest identity outside the cluster. With ``identity_ceiling`` (100% less the
        presumed width) the lowest identity within counts as at most that, and a query alone
        as exactly that.
        """

        # Get intra-cluster identities (query cluster members to query)
        # Use normalized identities since that's what clustering uses
        intra_identities = []
        for idx in query_cluster_set:
            if idx == 0:
                continue  # Skip query itself
            id_info = identities_to_query.get(idx, {})
            identity = id_info.get('normalized')
            if identity is not None and not np.isnan(identity):
                intra_identities.append(identity)

        # Get inter-cluster identities (sequences outside query cluster to query)
        inter_identities = []
        for idx in remaining_set:
            id_info = identities_to_query.get(idx, {})
            identity = id_info.get('normalized')
            if identity is not None and not np.isnan(identity):
                inter_identities.append(identity)

        # Compute intra-cluster statistics (in identity %)
        if intra_identities:
            intra_stats = {
                "min": float(np.min(intra_identities)),
                "p5": float(np.percentile(intra_identities, 5)),
                "median": float(np.median(intra_identities)),
                "p95": float(np.percentile(intra_identities, 95)),
                "max": float(np.max(intra_identities))
            }
            intra_min = intra_stats["min"]
        else:
            # The query alone: nothing within its cluster to measure
            intra_stats = {"min": None, "p5": None, "median": None, "p95": None, "max": None}
            intra_min = None
        # No cluster is taken as tighter than the presumed width: the lowest identity to the
        # query counts as at most 100% less it, and the query alone as exactly that
        if identity_ceiling is not None:
            intra_min = identity_ceiling if intra_min is None else min(intra_min, identity_ceiling)

        # Compute nearest identity outside query cluster (highest identity = closest)
        if inter_identities:
            nearest_non_member = float(np.max(inter_identities))
        else:
            nearest_non_member = None

        # Calculate gap (in identity percentage points)
        # Gap = min intra identity - max inter identity
        # Positive means clear separation
        if nearest_non_member is not None and intra_min is not None:
            gap_size_percent = intra_min - nearest_non_member
            # Found only if the cluster was chosen by a barcode gap at the target percentile. When
            # no size within max-lump has one, the cluster is chosen by default (the least
            # negative gap, or everything within reach), and the identities to the query can
            # still separate by chance
            chosen_gap = (clustering_metrics or {}).get('best_config', {}).get('gap_size')
            # A gap of 0 computed as 1e-15 is still 0 (GAP_TIE_TOLERANCE)
            gap_found = (gap_size_percent > 100 * GAP_TIE_TOLERANCE and chosen_gap is not None
                         and chosen_gap > GAP_TIE_TOLERANCE)
        else:
            gap_found = False
            gap_size_percent = None

        return {
            "gap_found": gap_found,
            "gap_size_percent": gap_size_percent,
            "intra_cluster_identity": intra_stats,
            "nearest_non_member_identity": nearest_non_member
        }

    def _classify_sequences(self,
                            headers: List[str],
                            query_cluster_set: set,
                            identities_to_query: Dict[int, Dict[str, Optional[float]]],
                            identities_to_medoid: Dict[int, Optional[float]],
                            identities_to_nearest_non_member: Dict[int, Optional[float]]) -> List[SequenceResult]:
        """Classify each sequence based on clustering results."""
        results = []

        for idx, header in enumerate(headers):
            in_cluster = idx in query_cluster_set
            id_info = identities_to_query.get(idx, {})

            results.append(SequenceResult(
                index=idx,
                id=header,
                in_query_cluster=in_cluster,
                identity_to_query=id_info.get('pairwise'),
                identity_to_query_normalized=id_info.get('normalized'),
                identity_to_medoid_normalized=identities_to_medoid.get(idx),
                identity_to_nearest_non_member_normalized=identities_to_nearest_non_member.get(idx)
            ))

        return results

    def _create_insufficient_data_result(self,
                                          sequences: List[str],
                                          headers: List[str]) -> BlastAnalysisResult:
        """Create result when there's insufficient data for analysis."""
        query_id = headers[0] if headers else "unknown"
        query_length = len(sequences[0]) if sequences else 0

        sequence_results = []
        if headers:
            sequence_results.append(SequenceResult(
                index=0,
                id=headers[0],
                in_query_cluster=True,
                identity_to_query=100.0,
                identity_to_query_normalized=100.0,
                identity_to_medoid_normalized=100.0,  # Query is its own medoid
                identity_to_nearest_non_member_normalized=None  # No non-members exist
            ))

        return BlastAnalysisResult(
            query_id=query_id,
            query_length=query_length,
            total_sequences=len(sequences),
            query_cluster_size=1 if sequences else 0,
            barcode_gap_found=False,
            gap_size_percent=None,
            medoid_id=query_id if headers else None,
            medoid_index=0 if headers else None,
            intra_cluster_identity={"min": None, "p5": None, "median": None, "p95": None, "max": None},
            nearest_non_member_identity=None,
            sequences=sequence_results,
            method="gap-optimized-target-clustering",
            min_split=self._reported_thresholds(query_length)[0],
            max_lump=self._reported_thresholds(query_length)[1],
            min_split_mismatches=self._reported_thresholds(query_length)[2],
            max_lump_mismatches=self._reported_thresholds(query_length)[3],
            normalization_length=query_length,
            distance_metric="MycoBLAST-adjusted (homopolymer-normalized, indel-normalized)",
            warnings=["Insufficient data - need at least 2 sequences for analysis"],
            target_percentile=self.target_percentile,
            nearest_cluster_requested=self.find_nearest_cluster,
            distance_method=self.distance_method
        )

    def _create_alignment_error_result(self,
                                        sequences: List[str],
                                        headers: List[str],
                                        error_msg: str) -> BlastAnalysisResult:
        """Create result when MSA alignment fails."""
        query_id = headers[0] if headers else "unknown"
        query_length = len(sequences[0]) if sequences else 0

        sequence_results = []
        for i, header in enumerate(headers):
            sequence_results.append(SequenceResult(
                index=i,
                id=header,
                in_query_cluster=(i == 0),  # Only query is in cluster
                identity_to_query=100.0 if i == 0 else None,
                identity_to_query_normalized=100.0 if i == 0 else None,
                identity_to_medoid_normalized=100.0 if i == 0 else None,  # Query is its own medoid
                identity_to_nearest_non_member_normalized=None  # Cannot compute without alignment
            ))

        return BlastAnalysisResult(
            query_id=query_id,
            query_length=query_length,
            total_sequences=len(sequences),
            query_cluster_size=1,
            barcode_gap_found=False,
            gap_size_percent=None,
            medoid_id=query_id if headers else None,
            medoid_index=0 if headers else None,
            intra_cluster_identity={"min": None, "p5": None, "median": None, "p95": None, "max": None},
            nearest_non_member_identity=None,
            sequences=sequence_results,
            method="gap-optimized-target-clustering",
            min_split=self._reported_thresholds(query_length)[0],
            max_lump=self._reported_thresholds(query_length)[1],
            min_split_mismatches=self._reported_thresholds(query_length)[2],
            max_lump_mismatches=self._reported_thresholds(query_length)[3],
            normalization_length=query_length,
            distance_metric="MycoBLAST-adjusted (homopolymer-normalized, indel-normalized)",
            warnings=[f"MSA alignment failed: {error_msg}"],
            target_percentile=self.target_percentile,
            nearest_cluster_requested=self.find_nearest_cluster,
            distance_method=self.distance_method
        )


def _threshold_text(name: str, mismatches: Optional[int], distance: Optional[float]) -> str:
    """One threshold of the diagnostics. A result that analyzed nothing may lack either form
    (a single sequence whose length makes the counts given contradict each other)."""
    if mismatches is not None and distance is not None:
        return f"{name}: {mismatches} mismatches ({distance:.5f})"
    if mismatches is not None:
        return f"{name}: {mismatches} mismatches"
    return f"{name}: {distance}"


def format_text_output(result: BlastAnalysisResult) -> str:
    """Format analysis result as human-readable text."""
    lines = []

    lines.append("=" * 60)
    lines.append("BLAST Analysis Results")
    lines.append("=" * 60)
    lines.append("")

    # Query info
    lines.append(f"Query: {result.query_id}")
    lines.append(f"Query length: {result.query_length} bp")
    lines.append("")

    # Summary
    lines.append("-" * 40)
    lines.append("Summary")
    lines.append("-" * 40)
    lines.append(f"Total sequences: {result.total_sequences}")
    lines.append(f"Query cluster size: {result.query_cluster_size}")
    no_gap_by_choice = (not result.barcode_gap_found and result.gap_size_percent is not None
                        and result.gap_size_percent > 0)
    lines.append(f"Barcode gap found: {'Yes' if result.barcode_gap_found else 'No'}"
                 + (f" (no cluster size within max-lump has a barcode gap at "
                    f"P{result.target_percentile})" if no_gap_by_choice else ""))

    if result.medoid_id is not None:
        medoid_is_query = " (query)" if result.medoid_index == 0 else ""
        lines.append(f"Cluster medoid: {result.medoid_id} (index {result.medoid_index}){medoid_is_query}")

    if result.gap_size_percent is not None:
        lines.append(f"Gap size: {result.gap_size_percent:.2f}%")
    else:
        lines.append("Gap size: N/A")

    if result.nearest_non_member_identity is not None:
        lines.append(f"Nearest outside cluster: {result.nearest_non_member_identity:.2f}%")

    intra = result.intra_cluster_identity
    if intra.get('median') is not None:
        lines.append(f"Intra-cluster identity: min={intra['min']:.2f}%, median={intra['median']:.2f}%, max={intra['max']:.2f}%")

    lines.append("")

    if result.alt_gaps:
        lines.append("-" * 40)
        lines.append("Alternative Groupings")
        lines.append("-" * 40)
        lines.append("Other sizes of the query's cluster with a barcode gap, nearest the query first:")
        for alt in result.alt_gaps:
            gaps = ", ".join(f"{k.upper()} {v:.2f}%" if v is not None else f"{k.upper()} N/A"
                             for k, v in alt.gap_percent.items())
            lowest = (f", lowest identity to query {alt.lowest_identity_to_query:.2f}%"
                      if alt.lowest_identity_to_query is not None else "")
            where = " (beyond max-lump)" if alt.beyond_max_lump else ""
            lines.append(f"  {alt.relation} the query cluster: {len(alt.member_indices)} sequences, "
                         f"gap {gaps}{lowest}{where}")
        lines.append("")

    # Sequence classifications
    lines.append("-" * 40)
    lines.append("Sequence Classifications")
    lines.append("-" * 40)
    lines.append(f"{'Idx':<5} {'ID':<30} {'Member':<8} {'To Query':<10} {'To Medoid':<10} {'To Non-Mem':<10}")
    lines.append("-" * 85)

    for seq in result.sequences:
        in_cluster = "Yes" if seq.in_query_cluster else ("Nearest" if seq.in_nearest_cluster else "No")
        id_query = f"{seq.identity_to_query_normalized:.2f}%" if seq.identity_to_query_normalized is not None else "N/A"
        id_medoid = f"{seq.identity_to_medoid_normalized:.2f}%" if seq.identity_to_medoid_normalized is not None else "N/A"
        id_non_mem = f"{seq.identity_to_nearest_non_member_normalized:.2f}%" if seq.identity_to_nearest_non_member_normalized is not None else "N/A"
        lines.append(f"{seq.index:<5} {seq.id:<30} {in_cluster:<8} {id_query:<10} {id_medoid:<10} {id_non_mem:<10}")

    lines.append("")

    if result.nearest_cluster_requested:
        lines.extend(_format_nearest_cluster_text(result))

    # Diagnostics
    lines.append("-" * 40)
    lines.append("Diagnostics")
    lines.append("-" * 40)
    lines.append(f"Method: {result.method}")
    lines.append(_threshold_text("min_split", result.min_split_mismatches, result.min_split))
    lines.append(_threshold_text("max_lump", result.max_lump_mismatches, result.max_lump))
    if result.presumed_width_mismatches is not None:
        lines.append(f"presumed_width: {result.presumed_width_mismatches:g} mismatches "
                     f"({result.presumed_width:.5f})")
    if result.alt_gaps_max_lump_mismatches is not None:
        lines.append(f"alt_gaps_max_lump: {result.alt_gaps_max_lump_mismatches} mismatches")
    if result.target_percentile is not None:
        lines.append(f"target_percentile: {result.target_percentile}")
    lines.append(f"Normalization length: {result.normalization_length} bp")
    lines.append("Alignment: " + ("each pair on its own (affine)" if result.distance_method == "affine"
                                  else "one SPOA alignment of all sequences"))
    lines.append(f"Identity metric: {result.distance_metric}")

    if result.warnings:
        lines.append("")
        lines.append("Warnings:")
        for warning in result.warnings:
            lines.append(f"  - {warning}")

    lines.append("")

    return "\n".join(lines)


def _format_nearest_cluster_text(result: BlastAnalysisResult) -> List[str]:
    """Text section for the nearest cluster."""
    lines = ["-" * 40, "Nearest Cluster", "-" * 40]
    nearest = result.nearest_cluster
    if nearest is None:
        lines.append("No nearest cluster (see warnings)")
        lines.append("")
        return lines

    def fmt(val: Optional[float]) -> str:
        return f"{val:.2f}%" if val is not None else "N/A"

    linkage = f"P{result.target_percentile} " if result.target_percentile is not None else ""
    lines.append(f"Seed: {nearest.seed_id} (index {nearest.seed_index}), "
                 f"{fmt(nearest.seed_linkage_identity)} identity to the query cluster ({linkage}linkage)")
    lines.append(f"Nearest cluster size: {len(nearest.member_indices)}")
    lines.append(f"Nearest cluster medoid: {nearest.medoid_id} (index {nearest.medoid_index})")
    for label, dist in (("Within query cluster", nearest.query_pairwise),
                        ("Within nearest cluster", nearest.nearest_pairwise),
                        ("Between clusters", nearest.between)):
        s = dist.summary()
        if s["count"]:
            lines.append(f"{label}: min={fmt(s['min'])}, median={fmt(s['median'])}, "
                         f"max={fmt(s['max'])} ({s['count']} pairs)")
    lines.append("Barcode gap, query cluster vs nearest cluster:")
    for pct, gap in nearest.gaps.items():
        if gap is None:
            lines.append(f"  P{pct}: N/A")
            continue
        status = "gap" if gap.gap_exists else "no gap"
        lines.append(f"  P{pct}: {gap.gap_size_percent:.2f}% ({status}; query cluster "
                     f"P{100 - pct} {fmt(gap.intra_lower_identity)} vs between P{pct} "
                     f"{fmt(gap.inter_upper_identity)})")
    lines.append("")
    return lines


def format_tsv_output(result: BlastAnalysisResult) -> str:
    """Format analysis result as TSV (tab-separated values).

    An in_nearest_cluster column is appended when the nearest cluster was requested.
    """
    lines = []
    nearest_column = result.nearest_cluster_requested

    # Header
    header = "index\tid\tin_query_cluster\tidentity_to_query\tidentity_to_query_normalized\tidentity_to_medoid_normalized\tidentity_to_nearest_non_member_normalized"
    if nearest_column:
        header += "\tin_nearest_cluster"
    lines.append(header)

    # Data rows
    for seq in result.sequences:
        in_cluster = "true" if seq.in_query_cluster else "false"
        identity = f"{seq.identity_to_query:.2f}" if seq.identity_to_query is not None else ""
        identity_norm = f"{seq.identity_to_query_normalized:.2f}" if seq.identity_to_query_normalized is not None else ""
        identity_medoid = f"{seq.identity_to_medoid_normalized:.2f}" if seq.identity_to_medoid_normalized is not None else ""
        identity_non_mem = f"{seq.identity_to_nearest_non_member_normalized:.2f}" if seq.identity_to_nearest_non_member_normalized is not None else ""
        row = f"{seq.index}\t{seq.id}\t{in_cluster}\t{identity}\t{identity_norm}\t{identity_medoid}\t{identity_non_mem}"
        if nearest_column:
            row += "\t" + ("" if seq.in_nearest_cluster is None else ("true" if seq.in_nearest_cluster else "false"))
        lines.append(row)

    return "\n".join(lines)
