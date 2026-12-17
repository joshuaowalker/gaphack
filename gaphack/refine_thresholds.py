"""Distance thresholds as whole numbers of mismatches, for every gapHACk command.

Distances are adjusted mismatches divided by the median length of the run, so they fall on
steps of 1/L. A fractional threshold lands on a different count at nearby lengths: 0.02
allows 11 mismatches at a median of 582 bp but 12 at 600. Counts do not have that problem.

A count does not scale with length, so the defaults are calibrated for full ITS. At median
lengths outside that range the defaults scale with the length, which keeps the proportion they
stand for. Counts given explicitly are always used as given.

``MismatchThresholds`` holds gaphack-refine's five counts. ``resolve_core_thresholds`` gives
the two of gaphack and gaphack-blast, whose defaults differ (min-split 6, not 5).
"""
import numbers
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .core import PREVIOUS_GAP_RULES, REFINE_GAP_RULES
from .refine_distances import mismatch_threshold

# Median lengths where the defaults apply as they are
FULL_ITS_LENGTHS = (500, 699)
# The length the default counts are scaled from at other median lengths
REFERENCE_LENGTH = 600
# 4 until 0.8.1. With the presumed width and gap ties of 0.8.1, agreement with curated names fell at
# min-split 2 to 4 and held from 5 up, and 5 then beat 4 on both halves of the family sweep's 85 ITS
# sets (per-name F1 +0.003, about 60-80 fewer supertree clades cut per half)
DEFAULT_MIN_SPLIT = 5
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


# gaphack and gaphack-blast. Nothing follows their fast merge (gaphack-refine cuts gapless
# neighborhoods at 8 and merges what no gap separates), so they want a higher min-split than
# its 5: on 17 ITS test groups results were steady from 5 to 8, and two close species merged at 9
CORE_DEFAULT_MIN_SPLIT = 6
CORE_DEFAULT_MAX_LUMP = 12
# The fractions these counts replaced. Used for a threshold left out when the other is given
# as a fraction, so that a command written for the fractions runs as it did
CORE_FRACTION_MIN_SPLIT = 0.01
CORE_FRACTION_MAX_LUMP = 0.02


@dataclass(frozen=True)
class CoreThresholds:
    """The two thresholds of gaphack and gaphack-blast for one run.

    ``min_split`` and ``max_lump`` are the distances to give the clustering. From counts they
    sit just above the count (``mismatch_threshold``), so full mode, which fast-merges strictly
    below min-split, and target mode, which merges at or below it, both merge pairs of up to
    that many mismatches. The count fields are None when the thresholds were given as fractions.
    """
    min_split: float
    max_lump: float
    length: Optional[int] = None
    min_split_mismatches: Optional[int] = None
    max_lump_mismatches: Optional[int] = None
    scaled_defaults: bool = False

    @property
    def in_mismatches(self) -> bool:
        return self.min_split_mismatches is not None

    @property
    def reported(self) -> Tuple[float, float]:
        """(min_split, max_lump) as plain fractions of the length, for reports."""
        if not self.in_mismatches:
            return self.min_split, self.max_lump
        return self.min_split_mismatches / self.length, self.max_lump_mismatches / self.length

    def presumed_width_mismatches(self, given: Optional[float] = None) -> float:
        """The width presumed for a query cluster too tight to show its own (target mode), in
        mismatches at the median length: ``given``, or half of min-split."""
        if given is not None:
            return check_presumed_width(given)
        if self.in_mismatches:
            return self.min_split_mismatches / 2
        return self.min_split / 2 * self.length

    def presumed_width(self, given: Optional[float] = None) -> float:
        """The same as a distance, for TargetModeClustering."""
        if given is None and not self.in_mismatches:
            return self.min_split / 2
        return self.presumed_width_mismatches(given) / self.length

    def describe(self) -> str:
        if not self.in_mismatches:
            return f"min-split {self.min_split:g}, max-lump {self.max_lump:g} (fractions of the median length)"
        return (f"min-split {self.min_split_mismatches} mismatches, max-lump {self.max_lump_mismatches} "
                f"mismatches, at a median length of {self.length} bp")


def check_presumed_width(value) -> float:
    """A presumed width in mismatches: a finite number >= 0 (it need not be whole)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not 0 <= value < float("inf"):
        raise ThresholdError(f"The presumed width must be a number of mismatches >= 0, got {value!r}")
    return float(value)


def _whole_count(name: str, value) -> Optional[int]:
    """``value`` as a Python int, or None. Any integer type will do (numpy's too), not a bool."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 0:
        raise ThresholdError(f"{name} must be a whole number of mismatches >= 0, got {value!r}")
    return int(value)


def core_threshold_mode(min_split_mismatches: Optional[int] = None,
                        max_lump_mismatches: Optional[int] = None,
                        min_split: Optional[float] = None,
                        max_lump: Optional[float] = None) -> str:
    """"mismatches" or "fractions", checking what can be checked before the length is known."""
    counts = (min_split_mismatches, max_lump_mismatches)
    if min_split is None and max_lump is None:
        for name, value in zip(("min-split", "max-lump"), counts):
            _whole_count(name, value)
        if None not in counts and min_split_mismatches >= max_lump_mismatches:
            raise ThresholdError(f"min-split ({min_split_mismatches} mismatches) must be below max-lump "
                                 f"({max_lump_mismatches} mismatches)")
        return "mismatches"
    if any(value is not None for value in counts):
        raise ThresholdError("Give the thresholds as whole mismatches (min-split-mismatches, "
                             "max-lump-mismatches) or as fractions (min-split, max-lump), not both")
    return "fractions"


def resolve_core_thresholds(length: int, min_split_mismatches: Optional[int] = None,
                            max_lump_mismatches: Optional[int] = None,
                            min_split: Optional[float] = None,
                            max_lump: Optional[float] = None) -> CoreThresholds:
    """The thresholds of gaphack and gaphack-blast for a run whose median length is ``length``.

    In whole mismatches by default: 6 and 12 on full ITS, scaled with the length elsewhere,
    and counts given are used as given. ``min_split`` and ``max_lump`` are the earlier
    fractions of the median length, still accepted: if either is given both thresholds are
    fractions, the other at its earlier default (0.01, 0.02), and no count may be given.
    """
    if core_threshold_mode(min_split_mismatches, max_lump_mismatches, min_split, max_lump) == "fractions":
        low = CORE_FRACTION_MIN_SPLIT if min_split is None else min_split
        high = CORE_FRACTION_MAX_LUMP if max_lump is None else max_lump
        if low < 0 or high <= 0 or low >= high:
            raise ThresholdError(f"min_split must be less than max_lump (got min_split {low:g}, "
                                 f"max_lump {high:g}). The default min_split is "
                                 f"{CORE_FRACTION_MIN_SPLIT:g}, so give a smaller one together with a "
                                 f"max_lump at or below it.")
        return CoreThresholds(low, high, length)
    min_split_mismatches = _whole_count("min-split", min_split_mismatches)
    max_lump_mismatches = _whole_count("max-lump", max_lump_mismatches)
    low = (_default_count(CORE_DEFAULT_MIN_SPLIT, length) if min_split_mismatches is None
           else min_split_mismatches)
    high = (_default_count(CORE_DEFAULT_MAX_LUMP, length) if max_lump_mismatches is None
            else max_lump_mismatches)
    # Both defaults scaled to a very short length can meet (0 and 0 at 17 bp): the run is then
    # a plain cut at that count, which is what the proportion stands for there
    both_default = min_split_mismatches is None and max_lump_mismatches is None
    if low > high or (low == high and not both_default):
        raise ThresholdError(f"min-split ({low} mismatches) must be below max-lump ({high} mismatches) "
                             f"at a median length of {length} bp")
    uses_default = min_split_mismatches is None or max_lump_mismatches is None
    in_range = FULL_ITS_LENGTHS[0] <= length <= FULL_ITS_LENGTHS[1]
    return CoreThresholds(mismatch_threshold(low, length), mismatch_threshold(high, length), length,
                          low, high, scaled_defaults=uses_default and not in_range)


SCALED_DEFAULTS_WARNING = ("Median length {length} bp is outside the full-ITS range the default "
                           "thresholds are set for, so they were scaled with length. Set the "
                           "mismatch counts for this locus explicitly.")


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
    # No cluster is taken as narrower than this many mismatches (it need not be whole): a
    # singleton is placed only if no barcode gap separates it from its nearest cluster, and the
    # split pass tests lone records like other parts. None keeps the rules of 0.8.0
    presumed_width: Optional[float] = None
    # Scopes and the split pass compare gaps within core.GAP_TIE_TOLERANCE (since 0.8.1); False
    # compares them exactly, as 0.8.0 did
    gap_tie_tolerance: bool = False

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

    @property
    def presumed_width_cutoff(self) -> Optional[float]:
        """The presumed width at the whole-set length (None: not used)."""
        return self.scope_presumed_width(self.length)

    def scope_presumed_width(self, length: int) -> Optional[float]:
        """The presumed width for distances normalized by ``length`` (None: not used)."""
        return None if self.presumed_width is None else self.presumed_width / length

    @property
    def gap_rules(self) -> Dict[str, object]:
        """The gap rules for GapOptimizedClustering in scopes and the split pass."""
        return dict(REFINE_GAP_RULES if self.gap_tie_tolerance else PREVIOUS_GAP_RULES)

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
                "fallback_merge": self.fallback_merge,
                "presumed_width_mismatches": self.presumed_width,
                "gap_tie_tolerance": self.gap_tie_tolerance}


@dataclass(frozen=True)
class MismatchThresholds:
    """Thresholds in whole mismatches. None means the default for the data's median length.

    ``close`` defaults to ``max_lump``. ``legacy_close_fraction`` carries the deprecated
    ``--close-threshold``: it is rounded to mismatches and never falls below ``max_lump``.
    ``fallback_cut`` must lie from ``min_split`` to ``max_lump``; its default is moved into
    that range if other counts are set around it. ``presumed_width`` (mismatches, need not be
    whole) defaults to ``min_split`` less half a mismatch.
    """
    min_split: Optional[int] = None
    max_lump: Optional[int] = None
    close: Optional[int] = None
    placement_margin: Optional[int] = None
    legacy_close_fraction: Optional[float] = None
    fallback_cut: Optional[int] = None
    presumed_width: Optional[float] = None

    def __post_init__(self):
        for name in ("min_split", "max_lump", "close", "placement_margin", "fallback_cut"):
            # frozen: stored as Python ints whatever integer type was given
            object.__setattr__(self, name, _whole_count(name, getattr(self, name)))
        if self.presumed_width is not None:
            object.__setattr__(self, "presumed_width", check_presumed_width(self.presumed_width))
        if self.close is not None and self.legacy_close_fraction is not None:
            raise ThresholdError("Give close or legacy_close_fraction, not both")

    def for_length(self, length: int, with_fallback: bool = True,
                   with_merge: bool = False, with_presumed_width: bool = True,
                   with_tie_tolerance: bool = True) -> ResolvedThresholds:
        """The counts for a data set with this median length.

        ``with_fallback=False`` leaves the fallback cut out (``fallback_cut`` is None).
        ``with_merge`` turns on the merge that follows the fallback cut; it needs the cut.
        ``with_presumed_width=False`` leaves the presumed width out (the rules of 0.8.0).
        ``with_tie_tolerance=False`` compares gaps exactly (the rules of 0.8.0).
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

        presumed_width = None
        if with_presumed_width:
            presumed_width = (max(min_split - 0.5, 0.0) if self.presumed_width is None
                              else self.presumed_width)

        uses_default = (None in (self.min_split, self.max_lump, self.placement_margin)
                        or (with_fallback and self.fallback_cut is None))
        in_range = FULL_ITS_LENGTHS[0] <= length <= FULL_ITS_LENGTHS[1]
        return ResolvedThresholds(length, min_split, max_lump, close, margin,
                                  scaled_defaults=uses_default and not in_range,
                                  fallback_cut=fallback_cut, fallback_merge=with_merge,
                                  presumed_width=presumed_width, gap_tie_tolerance=with_tie_tolerance)
