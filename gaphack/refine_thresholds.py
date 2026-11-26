"""gaphack-refine's distance thresholds, as whole numbers of mismatches.

Refinement distances are adjusted mismatches divided by the whole-set median length, so they
fall on steps of 1/L. A fractional threshold lands on a different count at nearby lengths: 0.02
allows 11 mismatches at a median of 582 bp but 12 at 600. Counts do not have that problem.

A count does not scale with length, so the defaults are calibrated for full ITS. At median
lengths outside that range the defaults scale with the length, which keeps the proportion they
stand for. Counts given explicitly are always used as given.
"""
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .refine_distances import mismatch_threshold

# Median lengths where the defaults apply as they are
FULL_ITS_LENGTHS = (500, 699)
# The length the default counts are scaled from at other median lengths
REFERENCE_LENGTH = 600
DEFAULT_MIN_SPLIT = 4
DEFAULT_MAX_LUMP = 12
DEFAULT_PLACEMENT_MARGIN = 4
# Where a scope is cut when no way of splitting it shows a barcode gap. On ITS test sets of
# 4,610 to 21,839 sequences, a cut at 8 split fewer supertree clades than keeping the least
# negative gap, with equal or better agreement with curated names. 9 was not clearly different,
# and a cut near 10 lumped close species in one family.
DEFAULT_FALLBACK_CUT = 8
# After the fallback cut, clusters of the scope are merged unless a barcode gap of at least this
# many mismatches separates them (the split pass asks the same of the parts it keeps apart)
MERGE_MIN_GAP = 1


def _default_count(count: int, length: int) -> int:
    if FULL_ITS_LENGTHS[0] <= length <= FULL_ITS_LENGTHS[1]:
        return count
    return int(count * length / REFERENCE_LENGTH + 0.5)


class ThresholdError(ValueError):
    """Thresholds that cannot be used together. The message is for the user; no traceback needed."""


@dataclass(frozen=True)
class ResolvedThresholds:
    """Whole-mismatch thresholds for one run, with the distances that implement them."""
    length: int
    min_split: int
    max_lump: int
    close: int
    placement_margin: int
    scaled_defaults: bool = False
    # A scope in which no partition has a barcode gap is cut here: clusters up to this many
    # mismatches apart merge, the rest stay apart. None keeps gapHACk's own choice.
    fallback_cut: Optional[int] = None
    # After that cut, merge the scope's clusters that no barcode gap separates
    fallback_merge: bool = False

    @property
    def min_split_cutoff(self) -> float:
        """gapHACk fast-merges strictly below this."""
        return mismatch_threshold(self.min_split, self.length)

    @property
    def max_lump_cutoff(self) -> float:
        """Compared with <=, and sits just above the count so rounding cannot exclude it."""
        return mismatch_threshold(self.max_lump, self.length)

    @property
    def close_cutoff(self) -> float:
        return mismatch_threshold(self.close, self.length)

    @property
    def placement_margin_cutoff(self) -> float:
        """Compared with >= on a difference of distances, so it sits just below the count."""
        return (self.placement_margin - 1e-6) / self.length

    @property
    def gap_cap(self) -> float:
        """The exact value the local-gap objective uses for a cluster with no near neighbour."""
        return self.max_lump / self.length

    @property
    def near_radius(self) -> float:
        """How far near lists must reach: the cap, plus a margin to see placement runners-up."""
        return (self.max_lump + self.placement_margin) / self.length

    def scope_cutoffs(self, length: int) -> Tuple[float, float]:
        """(min_split, max_lump) for a scope whose distances are normalized by ``length``."""
        return mismatch_threshold(self.min_split, length), mismatch_threshold(self.max_lump, length)

    def scope_fallback_cutoff(self, length: int) -> Optional[float]:
        """The fallback cut for a scope whose distances are normalized by ``length``."""
        return None if self.fallback_cut is None else mismatch_threshold(self.fallback_cut, length)

    @property
    def fallback_cutoff(self) -> Optional[float]:
        """The fallback cut at the whole-set length, for cutting a finished cluster into pieces."""
        return self.scope_fallback_cutoff(self.length)

    def scope_merge_gap(self, length: int) -> Optional[float]:
        """After the fallback cut, two clusters with a barcode gap below this are merged
        (None: no merging). Compared with < on a difference of distances, so it sits just below
        the count."""
        return (MERGE_MIN_GAP - 1e-6) / length if self.fallback_merge else None

    def as_dict(self) -> Dict[str, Optional[int]]:
        return {"median_length": self.length, "min_split_mismatches": self.min_split,
                "max_lump_mismatches": self.max_lump, "close_mismatches": self.close,
                "placement_margin_mismatches": self.placement_margin,
                "fallback_cut_mismatches": self.fallback_cut,
                "fallback_merge": self.fallback_merge}


@dataclass(frozen=True)
class MismatchThresholds:
    """Thresholds in whole mismatches. None means the default for the data's median length.

    ``close`` defaults to ``max_lump``. ``legacy_close_fraction`` carries the deprecated
    ``--close-threshold``: it is rounded to mismatches and never falls below ``max_lump``.
    ``fallback_cut`` must lie from ``min_split`` to ``max_lump``; its default is moved into
    that range if other counts are set around it.
    """
    min_split: Optional[int] = None
    max_lump: Optional[int] = None
    close: Optional[int] = None
    placement_margin: Optional[int] = None
    legacy_close_fraction: Optional[float] = None
    fallback_cut: Optional[int] = None

    def __post_init__(self):
        for name in ("min_split", "max_lump", "close", "placement_margin", "fallback_cut"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or value < 0):
                raise ThresholdError(f"{name} must be a whole number of mismatches >= 0, got {value!r}")
        if self.close is not None and self.legacy_close_fraction is not None:
            raise ThresholdError("Give close or legacy_close_fraction, not both")

    def for_length(self, length: int, with_fallback: bool = True,
                   with_merge: bool = False) -> ResolvedThresholds:
        """The counts for a data set with this median length.

        ``with_fallback=False`` leaves the fallback cut out (``fallback_cut`` is None).
        ``with_merge`` turns on the merge that follows the fallback cut; it needs the cut.
        """
        if with_merge and not with_fallback:
            raise ValueError("The merge of clusters without a barcode gap follows the fallback cut: "
                             "it cannot be used without it")
        min_split = _default_count(DEFAULT_MIN_SPLIT, length) if self.min_split is None else self.min_split
        max_lump = _default_count(DEFAULT_MAX_LUMP, length) if self.max_lump is None else self.max_lump
        margin = (_default_count(DEFAULT_PLACEMENT_MARGIN, length)
                  if self.placement_margin is None else self.placement_margin)
        if self.legacy_close_fraction is not None:
            close = max(int(self.legacy_close_fraction * length + 0.5), max_lump)
        else:
            close = max_lump if self.close is None else self.close

        if min_split >= max_lump and not (min_split == 0 and max_lump == 0):
            raise ThresholdError(f"min_split ({min_split} mismatches) must be below max_lump "
                             f"({max_lump} mismatches) at median length {length}")
        if close < max_lump:
            raise ThresholdError(f"close ({close} mismatches) must be at least max_lump ({max_lump} mismatches)")

        fallback_cut = None
        if with_fallback and self.fallback_cut is None:
            fallback_cut = min(max(_default_count(DEFAULT_FALLBACK_CUT, length), min_split), max_lump)
        elif with_fallback:
            fallback_cut = self.fallback_cut
            if not min_split <= fallback_cut <= max_lump:
                raise ThresholdError(f"fallback_cut ({fallback_cut} mismatches) must lie from min_split "
                                 f"({min_split}) to max_lump ({max_lump}) at median length {length}")

        uses_default = (None in (self.min_split, self.max_lump, self.placement_margin)
                        or (with_fallback and self.fallback_cut is None))
        in_range = FULL_ITS_LENGTHS[0] <= length <= FULL_ITS_LENGTHS[1]
        return ResolvedThresholds(length, min_split, max_lump, close, margin,
                                  scaled_defaults=uses_default and not in_range,
                                  fallback_cut=fallback_cut, fallback_merge=with_merge)
