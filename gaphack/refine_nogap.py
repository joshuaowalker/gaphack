"""Clusters that no barcode gap divides, and their pieces at a fixed cut.

When no way of splitting a refinement scope shows a positive gap, gapHACk has nothing to
optimize, and gaphack-refine cuts the scope at a fixed distance instead (the fallback cut).
A fixed cut cannot suit every lineage: one that keeps close species apart breaks a species
that is wider than the cut into pieces. ``merge_without_gap`` therefore joins the pieces that
no barcode gap separates. Distances alone cannot tell one wide species from several close
ones, so the result is reported at two levels: the merged cluster, and (``cluster_pieces``)
what the cut makes of it.
"""
import logging
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# Two clusters are separated when the barcode gap between them is at least this many mismatches.
# The split pass asks the same of parts it keeps apart.
MERGE_MIN_GAP = 1


def _positions(counts: np.ndarray, fraction: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where ``fraction`` of the way through sorted lists of these lengths falls: the two
    neighbouring positions and the share of the upper one (linear interpolation, as in
    ``core._percentile_from_sorted``)."""
    index = (counts - 1) * fraction
    lower = np.floor(index)
    share = index - lower
    lower = lower.astype(np.int64)
    return lower, np.minimum(lower + 1, counts - 1), share


def _pooled_percentiles(block: np.ndarray, group: np.ndarray, groups: int,
                        fractions: Sequence[float]) -> np.ndarray:
    """Percentiles of a block's columns pooled by group: result[f, g].

    ``group[c]`` is the group of column c, or -1 to leave the column out. NaN distances are
    left out. A group with no distance gets inf.
    """
    values = block.ravel()
    labels = np.broadcast_to(group, block.shape).ravel()
    keep = (labels >= 0) & ~np.isnan(values)
    values, labels = values[keep], labels[keep]
    order = np.lexsort((values, labels))
    values, labels = values[order], labels[order]
    counts = np.bincount(labels, minlength=groups)
    filled = np.flatnonzero(counts)
    starts = (np.cumsum(counts) - counts)[filled]
    result = np.full((len(fractions), groups), np.inf)
    for row, fraction in enumerate(fractions):
        lower, upper, share = _positions(counts[filled], fraction)
        low_value, high_value = values[starts + lower], values[starts + upper]
        result[row, filled] = low_value + share * (high_value - low_value)
    return result


def _width(matrix: np.ndarray, part: Sequence[int], fraction: float, floor: float = 0.0) -> float:
    """The percentile of the distances within a cluster, and at least ``floor`` (the presumed
    width); a cluster with no scored pair is ``floor`` wide."""
    if len(part) < 2:
        return max(0.0, floor)
    within = matrix[np.ix_(part, part)][np.triu_indices(len(part), 1)]
    within = np.sort(within[~np.isnan(within)])
    if not len(within):
        return max(0.0, floor)
    lower, upper, share = _positions(np.array([len(within)]), fraction)
    return max(float(within[lower[0]] + share[0] * (within[upper[0]] - within[lower[0]])), floor)


def merge_without_gap(parts: Sequence[Sequence[int]], matrix: np.ndarray, max_lump: float,
                      min_gap: float, percentile: float = 95, width_floor: float = 0.0) -> List[List[int]]:
    """Merge clusters that no barcode gap separates.

    The gap between two clusters is the low percentile of the distances between them minus the
    larger of their widths (the high percentile of the distances within each). While some pair
    has a gap below ``min_gap`` and a high-percentile linkage within ``max_lump``, the pair with
    the smallest gap is merged. A tight cluster next to a wide one has no gap by this measure,
    because the wide one's own members are as far apart as the two clusters are.

    Args:
        parts: Disjoint lists of row indices of ``matrix``
        matrix: Symmetric distance matrix; NaN marks a pair that cannot be scored
        max_lump: Largest linkage (high percentile of the distances between) a merge may have
        min_gap: A pair with a gap below this is merged
        percentile: The high percentile; the low one is its complement (default 95 and 5)
        width_floor: No cluster is taken as narrower than this (the presumed width; a lone
            sequence is exactly this wide)

    Returns:
        The merged clusters, each sorted, ordered by their first member. Equal gaps are merged
        in that order, so the result depends only on the order of the matrix rows.
    """
    parts = sorted((sorted(int(i) for i in part) for part in parts), key=lambda part: part[0])
    count = len(parts)
    if count < 2:
        return parts
    high, low = percentile / 100.0, (100 - percentile) / 100.0
    group = np.full(len(matrix), -1, dtype=np.int64)
    for slot, part in enumerate(parts):
        group[part] = slot
    near = np.full((count, count), np.inf)      # low percentile between two clusters
    far = np.full((count, count), np.inf)       # their linkage
    for slot, part in enumerate(parts):
        near[slot], far[slot] = _pooled_percentiles(matrix[part], group, count, (low, high))
    widths = np.array([_width(matrix, part, high, width_floor) for part in parts])
    live = np.ones(count, dtype=bool)
    later = np.triu(np.ones((count, count), dtype=bool), 1)

    while True:
        gaps = near - np.maximum(widths[:, None], widths[None, :])
        gaps[~(later & (far <= max_lump) & live[:, None] & live[None, :])] = np.inf
        first, second = divmod(int(np.argmin(gaps)), count)
        if not gaps[first, second] < min_gap:
            break
        # The union keeps the earlier cluster's place: its first member is still the smallest
        parts[first] = sorted(parts[first] + parts[second])
        group[parts[second]] = first
        parts[second] = []
        live[second] = False
        own = group.copy()
        own[parts[first]] = -1
        near[first], far[first] = _pooled_percentiles(matrix[parts[first]], own, count, (low, high))
        near[:, first], far[:, first] = near[first], far[first]
        widths[first] = _width(matrix, parts[first], high, width_floor)
    return [part for part in parts if part]


def cut_at(matrix: np.ndarray, cutoff: float, percentile: int = 95,
           tie_break_epsilon: Union[float, str] = "auto", normalization_length: int = None,
           logger=None) -> Tuple[List[List[int]], List[int]]:
    """Cluster by gapHACk's fast merge alone, run up to ``cutoff``: (clusters, singletons).

    With min_split = max_lump there is no room for gap optimization, so this is percentile
    complete linkage stopped at the cutoff; the gap rules (ties, presumed width) have nothing to
    decide, so the rules of 0.8.0 are kept here.
    """
    from .core import PREVIOUS_GAP_RULES
    from .gap_histogram import HistogramGapClustering
    clusters, singletons, _ = HistogramGapClustering(
        min_split=cutoff, max_lump=cutoff, target_percentile=percentile, show_progress=False,
        logger=logger, gap_method='global', tie_break_epsilon=tie_break_epsilon, single_process=True,
        **PREVIOUS_GAP_RULES
    ).cluster(matrix, normalization_length=normalization_length)
    return clusters, singletons


def cluster_pieces(clusters: Dict[str, List[str]], source, cutoff: float, percentile: int = 95,
                   tie_break_epsilon: Union[float, str] = "auto") -> Dict[str, List[List[str]]]:
    """What a cut at ``cutoff`` makes of each cluster taken alone: cluster id -> pieces.

    Pieces are listed largest first, equal sizes in content order, and a cluster the cut does
    not divide has one piece. ``source`` is the distance source (``index``, ``submatrix``,
    ``length``, and ``rank`` if it has one).
    """
    from .refine_final import _content_rank
    quiet = logging.getLogger(__name__ + ".quiet")
    quiet.setLevel(logging.WARNING)
    index, rank = source.index, _content_rank(source)
    pieces: Dict[str, List[List[str]]] = {}
    for cid, members in clusters.items():
        ordered = sorted(members, key=lambda header: rank(index[header]))
        if len(ordered) < 2:
            pieces[cid] = [ordered]
            continue
        matrix = source.submatrix([index[header] for header in ordered])
        found, singletons = cut_at(matrix, cutoff, percentile, tie_break_epsilon, source.length, quiet)
        groups = [sorted(group) for group in found] + [[i] for i in singletons]
        groups.sort(key=lambda group: (-len(group), group[0]))
        pieces[cid] = [[ordered[i] for i in group] for group in groups]
    return pieces


def describe_clusters(clusters: Dict[str, List[str]], source, percentile: int = 95,
                      pieces: Optional[Dict[str, List[List[str]]]] = None,
                      width_floor: float = 0.0) -> List[Dict]:
    """One record per cluster: size, width, nearest cluster and the barcode gap to it.

    Distances are in mismatches (``source.length`` times the stored distance). ``width`` is
    the high percentile of the distances within the cluster. The nearest cluster is the one
    with the smallest low percentile of the distances between the two, among clusters holding
    a near neighbour of a member (``source.near``); ``gap`` is that distance minus the larger
    of the two widths, so a gap of at least one mismatch means a barcode gap separates the
    pair. A cluster with no near neighbour has no nearest cluster. With ``pieces``, the record
    also counts the cluster's pieces. No width is below ``width_floor`` (the presumed width, as
    a distance), so a single sequence is reported that wide, as refinement treated it.
    """
    from .refine_final import _content_rank
    index, rank, length = source.index, _content_rank(source), source.length
    high, low = percentile / 100.0, (100 - percentile) / 100.0
    positions = {cid: sorted((index[header] for header in members), key=rank)
                 for cid, members in clusters.items()}
    cluster_at = {position: cid for cid, members in positions.items() for position in members}
    first = {cid: rank(members[0]) for cid, members in positions.items()}
    widths = {cid: _width(source.submatrix(members), range(len(members)), high, width_floor)
              for cid, members in positions.items()}
    between: Dict[Tuple[str, str], float] = {}

    def distance(a: str, b: str) -> float:
        key = (a, b) if first[a] <= first[b] else (b, a)
        if key not in between:
            block = source.submatrix(positions[key[0]], positions[key[1]])
            between[key] = float(_pooled_percentiles(block, np.zeros(block.shape[1], dtype=np.int64), 1, (low,))[0, 0])
        return between[key]

    records = []
    for cid in sorted(clusters, key=lambda c: (-len(positions[c]), first[c])):
        members = positions[cid]
        neighbours = {cluster_at[int(j)] for i in members for j in source.near[i] if int(j) in cluster_at} - {cid}
        record = {"cluster": cid, "sequences": len(members), "width": widths[cid] * length,
                  "nearest_cluster": None, "nearest_distance": None, "gap": None}
        if pieces is not None:
            record["pieces"] = len(pieces[cid])
            record["largest_piece"] = len(pieces[cid][0])
        if neighbours:
            nearest = min(neighbours, key=lambda other: (distance(cid, other), first[other]))
            if distance(cid, nearest) != float("inf"):
                record["nearest_cluster"] = nearest
                record["nearest_distance"] = distance(cid, nearest) * length
                record["gap"] = (distance(cid, nearest) - max(widths[cid], widths[nearest])) * length
        records.append(record)
    return records
