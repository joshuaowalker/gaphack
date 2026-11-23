"""Which scope results gaphack-refine keeps.

Refinement tiles the data into scopes each iteration and re-clusters each one. gapHACk's answer
for a set of sequences depends on which neighbours share its scope, and consecutive iterations
alternate between tilings, so applying every result makes refinement cycle without converging.

``improve`` keeps a result only if it raises one whole-set objective, so the search is monotone
and cannot revisit a state. ``hybrid:N`` applies every result for the first N iterations and
then improves: pure improvement can lock in a lump from the initial clustering.

The objective is gapHACk's local gap, summed over clusters: the gap to the nearest neighbouring
cluster at percentiles 90, 95 and 100, with neighbours found across the whole data set on
context-free distances (see refine_distances).
"""
import math
from collections import Counter
from typing import Dict, Iterable, List, Optional, Set

import numpy as np

OBJECTIVE_PERCENTILES = (90, 95, 100)
TOLERANCE = 1e-9


class LocalGapObjective:
    """Whole-set local-gap objective over a distance source (``index``, ``near``, ``submatrix``).

    Inter-cluster distances count up to ``gap_cap`` (gapHACk's max_lump), which is also the value
    used when a cluster has no neighbour. A neighbour farther than the cap cannot change the
    objective, so the source's near lists need only reach the cap.
    """

    def __init__(self, source, gap_cap: float = 0.02):
        self.source = source
        self.gap_cap = gap_cap
        self.cluster_of: Dict[int, str] = {}

    def bind(self, clusters: Dict[str, List[str]]) -> None:
        """Set the current partition; call again only when it is replaced wholesale."""
        index = self.source.index
        self.cluster_of = {index[h]: cid for cid, members in clusters.items() for h in members}

    def commit(self, inputs: Iterable[str], outputs: Dict[str, List[str]],
               clusters_before: Dict[str, List[str]]) -> None:
        """Record that the input clusters were replaced by the output clusters."""
        index = self.source.index
        for cid in inputs:
            for h in clusters_before[cid]:
                self.cluster_of.pop(index[h], None)
        for cid, members in outputs.items():
            for h in members:
                self.cluster_of[index[h]] = cid

    def _positions(self, headers: List[str]) -> np.ndarray:
        index = self.source.index
        return np.fromiter((index[h] for h in headers), dtype=np.int64, count=len(headers))

    def _near_of(self, positions: np.ndarray) -> List[int]:
        if not len(positions):
            return []
        near = self.source.near
        return np.unique(np.concatenate([near[int(i)] for i in positions])).tolist()

    def _cluster_gap(self, cid: str, members_of, cluster_at) -> float:
        members = self._positions(members_of(cid))
        if len(members) > 1:
            intra = self.source.submatrix(members)[np.triu_indices(len(members), 1)]
            intra = intra[~np.isnan(intra)]
        else:
            intra = np.empty(0)
        neighbours = {cluster_at(j) for j in self._near_of(members)} - {None, cid}
        inter = []
        for other in neighbours:
            distances = self.source.submatrix(members, self._positions(members_of(other))).ravel()
            distances = distances[~np.isnan(distances)]
            if distances.size:
                inter.append(distances)
        total = 0.0
        for p in OBJECTIVE_PERCENTILES:
            intra_upper = float(np.percentile(intra, p)) if intra.size else 0.0
            inter_lower = min((float(np.percentile(d, 100 - p)) for d in inter), default=self.gap_cap)
            total += min(inter_lower, self.gap_cap) - intra_upper
        return total

    def delta(self, clusters: Dict[str, List[str]], inputs: Set[str],
              outputs: Dict[str, List[str]]) -> float:
        """Objective change from replacing the input clusters by the output clusters."""
        index = self.source.index
        moved: Dict[int, Optional[str]] = {index[h]: None for cid in inputs for h in clusters[cid]}
        for cid, members in outputs.items():
            for h in members:
                moved[index[h]] = cid
        base = self.cluster_of

        def before_at(j):
            return base.get(j)

        def after_at(j):
            return moved[j] if j in moved else base.get(j)

        def members_before(cid):
            return clusters[cid]

        def members_after(cid):
            return outputs[cid] if cid in outputs else clusters[cid]

        neighbours: Set[Optional[str]] = set()
        for cid in inputs:
            neighbours |= {base.get(j) for j in self._near_of(self._positions(clusters[cid]))}
        neighbours -= {None} | set(inputs)
        # fsum is exact, so the result does not depend on the order the clusters are visited in
        before = math.fsum(self._cluster_gap(c, members_before, before_at) for c in set(inputs) | neighbours)
        after = math.fsum(self._cluster_gap(c, members_after, after_at) for c in set(outputs) | neighbours)
        return after - before


class AcceptanceRule:
    """``all``, ``improve`` or ``hybrid:N``."""

    def __init__(self, spec: str, source=None, gap_cap: float = 0.02):
        self.spec = spec
        self.explore_iterations = 0
        if spec == "all":
            self.improve = False
        elif spec == "improve":
            self.improve = True
        elif spec.startswith("hybrid:") and spec.split(":", 1)[1].isdigit():
            self.improve = True
            self.explore_iterations = int(spec.split(":", 1)[1])
        else:
            raise ValueError(f"Unknown acceptance rule {spec!r} (use all, improve or hybrid:N)")
        if self.improve and source is None:
            raise ValueError(f"Acceptance rule {spec!r} needs a whole-set distance source")
        self.objective = LocalGapObjective(source, gap_cap) if self.improve else None
        self.iteration = 0
        self.conflicted: Set[str] = set()
        self.stats: Dict[int, Dict[str, int]] = {}

    @staticmethod
    def parse_check(spec: str) -> str:
        """Validate a rule without building it (for argument parsing)."""
        if spec in ("all", "improve") or (spec.startswith("hybrid:") and spec.split(":", 1)[1].isdigit()):
            return spec
        raise ValueError(f"Unknown acceptance rule {spec!r} (use all, improve or hybrid:N)")

    def begin_iteration(self, iteration: int, clusters: Dict[str, List[str]]) -> None:
        self.iteration = iteration
        self.stats[iteration] = {"accepted": 0, "rejected": 0, "unchanged": 0}
        if self.objective is not None and iteration > self.explore_iterations:
            self.objective.bind(clusters)
            counts = Counter(h for members in clusters.values() for h in members)
            self.conflicted = {h for h, n in counts.items() if n > 1}

    def note_unchanged(self) -> None:
        self.stats[self.iteration]["unchanged"] += 1

    def decide(self, clusters: Dict[str, List[str]], inputs: Set[str],
               outputs: Dict[str, List[str]]) -> bool:
        """Whether to replace the inputs by the outputs, given the sequentially updated state."""
        keep = True
        if self.objective is not None and self.iteration > self.explore_iterations:
            # Input clusters may share a sequence; only re-clustering them resolves that
            resolves_conflict = bool(self.conflicted) and any(
                h in self.conflicted for cid in inputs for h in clusters[cid])
            keep = resolves_conflict or self.objective.delta(clusters, inputs, outputs) > TOLERANCE
            if keep:
                self.objective.commit(inputs, outputs, clusters)
        self.stats[self.iteration]["accepted" if keep else "rejected"] += 1
        return keep
