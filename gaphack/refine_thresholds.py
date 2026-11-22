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
DEFAULT_PLACEMENT_MARGIN = 3


def _default_count(count: int, length: int) -> int:
    if FULL_ITS_LENGTHS[0] <= length <= FULL_ITS_LENGTHS[1]:
        return count
    return int(count * length / REFERENCE_LENGTH + 0.5)


@dataclass(frozen=True)
class ResolvedThresholds:
    """Whole-mismatch thresholds for one run, with the distances that implement them."""
    length: int
    min_split: int
    max_lump: int
    close: int
    placement_margin: int
    scaled_defaults: bool = False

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

    def as_dict(self) -> Dict[str, int]:
        return {"median_length": self.length, "min_split_mismatches": self.min_split,
                "max_lump_mismatches": self.max_lump, "close_mismatches": self.close,
                "placement_margin_mismatches": self.placement_margin}


@dataclass(frozen=True)
class MismatchThresholds:
    """Thresholds in whole mismatches. None means the default for the data's median length.

    ``close`` defaults to ``max_lump``. ``legacy_close_fraction`` carries the deprecated
    ``--close-threshold``: it is rounded to mismatches and never falls below ``max_lump``.
    """
    min_split: Optional[int] = None
    max_lump: Optional[int] = None
    close: Optional[int] = None
    placement_margin: Optional[int] = None
    legacy_close_fraction: Optional[float] = None

    def __post_init__(self):
        for name in ("min_split", "max_lump", "close", "placement_margin"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or value < 0):
                raise ValueError(f"{name} must be a whole number of mismatches >= 0, got {value!r}")
        if self.close is not None and self.legacy_close_fraction is not None:
            raise ValueError("Give close or legacy_close_fraction, not both")

    def for_length(self, length: int) -> ResolvedThresholds:
        """The counts for a data set with this median length."""
        min_split = _default_count(DEFAULT_MIN_SPLIT, length) if self.min_split is None else self.min_split
        max_lump = _default_count(DEFAULT_MAX_LUMP, length) if self.max_lump is None else self.max_lump
        margin = (_default_count(DEFAULT_PLACEMENT_MARGIN, length)
                  if self.placement_margin is None else self.placement_margin)
        if self.legacy_close_fraction is not None:
            close = max(int(self.legacy_close_fraction * length + 0.5), max_lump)
        else:
            close = max_lump if self.close is None else self.close

        if min_split >= max_lump and not (min_split == 0 and max_lump == 0):
            raise ValueError(f"min_split ({min_split} mismatches) must be below max_lump "
                             f"({max_lump} mismatches) at median length {length}")
        if close < max_lump:
            raise ValueError(f"close ({close} mismatches) must be at least max_lump ({max_lump} mismatches)")

        uses_default = None in (self.min_split, self.max_lump, self.placement_margin)
        in_range = FULL_ITS_LENGTHS[0] <= length <= FULL_ITS_LENGTHS[1]
        return ResolvedThresholds(length, min_split, max_lump, close, margin,
                                  scaled_defaults=uses_default and not in_range)
