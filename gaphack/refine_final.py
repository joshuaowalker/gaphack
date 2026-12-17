"""Final stages of gaphack-refine: a gap-checked split pass, then singleton placement.

Global-gap refinement scores each scope with one threshold, so two species with a clean barcode
gap between them can stay lumped when other clusters in the scope are wider. The split pass
re-clusters each cluster alone with the local gap and keeps a split only if the parts are
separated by a real P95 barcode gap.

gapHACk's objective also tends to shed edge members as singletons. Placement returns a singleton
to its nearest cluster when it is clearly closer to that cluster than to any other and, with a
presumed width (since 0.9.0), only if no barcode gap separates the two: a single sequence is taken
to be as wide as a cluster of its own near-identical records would be, so it can stand as a
cluster of its own, as two such records can.

Both work on context-free distances (see refine_distances).
"""
import logging
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .core import PREVIOUS_GAP_RULES, GapOptimizedClustering
from .refine_nogap import MERGE_MIN_GAP

logger = logging.getLogger(__name__)

# How much closer a singleton must be to its nearest cluster than to the runner-up
PLACEMENT_MARGIN = 0.005


def _content_rank(source):
    """position -> place in content order (see PairwiseDistanceStore.rank). Every ordering
    choice in these stages uses it, so results do not depend on header names, input order or
    cluster ids. A source without ranks falls back to its positions."""
    rank = getattr(source, "rank", None)
    if rank is None:
        return lambda position: position
    return lambda position: int(rank[position])


def _floored_width(source, members: Sequence[int], floor: float) -> float:
    """The P95 of the distances within a part, and at least ``floor``; a lone record is
    ``floor`` wide."""
    if len(members) < 2:
        return floor
    within = source.submatrix(members)[np.triu_indices(len(members), 1)]
    within = within[~np.isnan(within)]
    return max(float(np.percentile(within, 95)) if len(within) else 0.0, floor)


def consolidate_parts(parts: Sequence[Sequence[int]], source, min_gap: float,
                      width_floor: Optional[float] = None) -> List[List[int]]:
    """Merge proposed parts until every multi-member part has a P95 barcode gap of at least
    ``min_gap`` to the nearest other part (inter P5 minus the larger intra P95), then return
    singletons to the nearest remaining part by median distance.

    A proposal with no multi-member part shows no structure to check, so it stays whole.

    With ``width_floor`` (the presumed width) every part is tested alike, lone records too, with
    no width below the floor: the pair with the smallest gap is merged until every gap is at
    least ``min_gap``.
    """
    rank = _content_rank(source)
    if width_floor is not None:
        parts = sorted((sorted(p, key=rank) for p in parts), key=lambda p: rank(p[0]))
        widths = [_floored_width(source, p, width_floor) for p in parts]
        while len(parts) > 1:
            worst = None
            for a in range(len(parts)):
                for b in range(a + 1, len(parts)):
                    inter = float(np.nanpercentile(source.submatrix(parts[a], parts[b]).ravel(), 5))
                    gap = inter - max(widths[a], widths[b])
                    if worst is None or gap < worst[0]:
                        worst = (gap, a, b)
            if worst[0] >= min_gap:
                break
            _, a, b = worst
            parts[a] = sorted(parts[a] + parts[b], key=rank)
            widths[a] = _floored_width(source, parts[a], width_floor)
            del parts[b], widths[b]
        return parts

    multi = sorted((sorted(p, key=rank) for p in parts if len(p) > 1), key=lambda p: rank(p[0]))
    single = sorted((p[0] for p in parts if len(p) == 1), key=rank)
    if not multi:
        return [sorted((i for p in parts for i in p), key=rank)]

    def intra_p95(members: List[int]) -> float:
        return float(np.nanpercentile(source.submatrix(members)[np.triu_indices(len(members), 1)], 95))

    while len(multi) > 1:
        worst = None
        for a in range(len(multi)):
            for b in range(a + 1, len(multi)):
                inter = float(np.nanpercentile(source.submatrix(multi[a], multi[b]).ravel(), 5))
                gap = inter - max(intra_p95(multi[a]), intra_p95(multi[b]))
                if worst is None or gap < worst[0]:
                    worst = (gap, a, b)
        if worst[0] >= min_gap:
            break
        _, a, b = worst
        multi[a] = multi[a] + multi[b]
        del multi[b]
    for i in single:
        nearest = min(range(len(multi)),
                      key=lambda k: float(np.nanmedian(source.submatrix([i], multi[k]).ravel())))
        multi[nearest].append(i)
    return multi


def gap_checked_split(clusters: Dict[str, List[str]], source, min_split: float, max_lump: float,
                      target_percentile: int, tie_break_epsilon: Union[float, str],
                      cluster_id_generator, min_size: int = 3, max_size: int = 300,
                      min_gap_quanta: float = 1.0,
                      width_floor: Optional[float] = None,
                      gap_rules: Optional[dict] = None) -> Tuple[Dict[str, List[str]], Dict[str, int]]:
    """Split clusters whose parts have a P95 gap of at least ``min_gap_quanta`` distance quanta
    (1 / normalization length). Each cluster is considered alone, so order does not matter.
    ``width_floor``: the presumed width (see consolidate_parts). ``gap_rules``: how gapHACk
    compares gaps (``ResolvedThresholds.gap_rules``; None: the rules of 0.8.0, PREVIOUS_GAP_RULES)."""
    result = dict(clusters)
    rules = PREVIOUS_GAP_RULES if gap_rules is None else gap_rules
    stats = {"tried": 0, "split": 0}
    min_gap = min_gap_quanta / source.length - 1e-9
    index = source.index
    rank = _content_rank(source)
    eligible = [(min(rank(index[h]) for h in members), cid) for cid, members in clusters.items()
                if min_size <= len(members) <= max_size]
    for _, cid in sorted(eligible):
        members = clusters[cid]
        positions = sorted((index[h] for h in members), key=rank)
        matrix = np.nan_to_num(source.submatrix(positions), nan=1.0)
        found, singletons, _ = GapOptimizedClustering(
            min_split=min_split, max_lump=max_lump, target_percentile=target_percentile,
            show_progress=False, single_process=True, gap_method="local",
            tie_break_epsilon=tie_break_epsilon, **rules,
        ).cluster(matrix, normalization_length=source.length)
        stats["tried"] += 1
        proposal = [[positions[j] for j in part] for part in found] + [[positions[j]] for j in singletons]
        parts = consolidate_parts(proposal, source, min_gap, width_floor)
        if len(parts) < 2:
            continue
        header_at = {index[h]: h for h in members}
        del result[cid]
        for part in sorted(parts, key=lambda p: (-len(p), min(rank(i) for i in p))):
            result[cluster_id_generator.next_id()] = [header_at[i] for i in sorted(part, key=rank)]
        stats["split"] += 1
    return result, stats


def place_singletons(clusters: Dict[str, List[str]], source, max_lump: float,
                     margin: float = PLACEMENT_MARGIN,
                     width_floor: Optional[float] = None) -> Tuple[Dict[str, List[str]], int]:
    """Place each singleton in its nearest cluster if the median distance to it is within
    ``max_lump`` and beats the runner-up by ``margin``. Decisions are made against the clusters
    as they stand, so placements do not chain. The source's near lists must reach
    ``max_lump + margin`` for the runner-up to be seen.

    With ``width_floor`` (the presumed width) a singleton is placed only if, besides, no barcode
    gap of MERGE_MIN_GAP mismatches or more separates it from that cluster: the P5 distance
    between them less the larger width, the cluster's P95 and the singleton's presumed one."""
    index = source.index
    rank = _content_rank(source)
    multi = {cid: [index[h] for h in m] for cid, m in clusters.items() if len(m) > 1}
    first = {cid: min(rank(i) for i in positions) for cid, positions in multi.items()}
    cluster_at = {i: cid for cid, positions in multi.items() for i in positions}
    placed: Dict[str, str] = {}
    widths: Dict[str, float] = {}
    merge_below = (MERGE_MIN_GAP - 1e-6) / source.length
    singletons = sorted((rank(index[m[0]]), cid) for cid, m in clusters.items() if len(m) == 1)
    for _, cid in singletons:
        position = index[clusters[cid][0]]
        candidates = {cluster_at[j] for j in source.near[position].tolist() if j in cluster_at}
        links = sorted((float(np.nanmedian(source.submatrix([position], multi[k]).ravel())), first[k], k)
                       for k in candidates)
        if links and links[0][0] <= max_lump and (len(links) == 1 or links[1][0] - links[0][0] >= margin):
            k = links[0][2]
            if width_floor is not None:
                if k not in widths:
                    widths[k] = _floored_width(source, multi[k], width_floor)
                between = source.submatrix([position], multi[k]).ravel()
                if float(np.nanpercentile(between, 5)) - widths[k] >= merge_below:
                    continue                     # a barcode gap: the singleton stands alone
            placed[cid] = k
    result = {cid: list(m) for cid, m in clusters.items() if cid not in placed}
    for cid, target in placed.items():
        result[target].extend(clusters[cid])
    return result, len(placed)
