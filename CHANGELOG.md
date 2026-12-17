# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.9.0] - 2026-12-17

**Results change in every tool, and some output fields change.** What to know before upgrading:

- **A single sequence is taken as a few near-identical ones (a presumed width).** Whether a
  specimen was sequenced once or twice no longer decides whether it lumps. In target mode,
  `gaphack-blast` and full mode identical sequences also count once.
- **The defaults move results.** `gaphack-refine`'s min-split is 5 mismatches (was 4). Target
  mode no longer discards a cluster after a later merge within min-split. Equal gaps are no
  longer told apart by rounding. Full mode no longer depends on input order.
- **Undefined gaps are `null`, not 0**, in JSON and `None` in the library (`gap_history`,
  `best_config`, `gap_size_percent` when no hit lies outside the query cluster). Code that reads
  them as numbers needs to handle `null`.
- **`gaphack-blast`'s `barcode_gap_found` is stricter**: it also needs the query cluster to have
  been chosen by a positive gap (false on 1.9% more test pages at P95, 18.5% at P100). The JSON
  gains a top-level `alt_gaps` list.
- **`gaphack --target` writes a seed that stands on its own as `cluster_001`.**
- **In the library**, pass `sequences=` to `GapOptimizedClustering.cluster()` to cluster as the
  command does; `presumed_width=None`, `gap_tie_tolerance=0` and `PREVIOUS_GAP_RULES` (`core.py`)
  give the earlier rules, and `RefinementConfig.previous_algorithm()` the earlier refinement.

### Added
- **`gaphack-blast` lists other groupings of the query with a barcode gap (`alt_gaps`).** The
  query cluster is the size of the growing cluster with the widest gap; a page can have another
  peak, such as the query's own records inside a wider cluster, or (looking past max-lump) a
  wider group around it. `alt_gaps` lists the other peaks of the gap, nearest the query first:
  a gap of at least one mismatch, rising at least one mismatch above the dip that separates it
  from a wider gap, and leaving no hit within min-split outside. Each gives its size, whether it
  lies inside or around the query cluster, its gap at the target percentile and at P100, and
  its members. The text output gains a section when there are any. On 5,700 test pages, 8%
  have an alternative within max-lump (one on 7.6%, two on 0.7%, more on 2 pages).
  `--alt-gaps-max-lump-mismatches N` also looks past max-lump, up to N mismatches, and flags
  what it finds (25-31% of pages have such a grouping; against names it is usually worse than
  the query cluster). The query cluster is unchanged. `gaphack --target` takes the same option,
  logs the alternatives and exports them with `--export-metrics`; in the library,
  `TargetModeClustering(alternative_min_gap=..., alternatives_max_lump=...)`.

### Changed
- **Full mode (`gaphack`) follows target mode's new rules, and no longer depends on input
  order.** Given the sequences (as the command always is), it clusters identical sequences once
  and works through the sequences in content order: where two merges were equally good it took
  the one it met first in the input, so on 97 test regions a shuffled input changed the result
  on 43; now on none. The local gap (the default) takes no cluster as narrower than the presumed
  width (half of min-split; `--presumed-width-mismatches` now applies here too, and is refused
  with `--gap-method global`, whose gap pools all clusters and has no width per cluster); a single
  sequence was 0 wide, which favoured singletons. Gaps are compared within `GAP_TIE_TOLERANCE`,
  ties to the more merged configuration (`gap_ties`). Measured against the rules before 0.9.0 on
  the 97 regions (two halves of the data): per-name F1 -0.0049 / -0.0055 (intervals include 0),
  well-supported supertree clades cut 196 -> 171 / 158 -> 131, about 115 fewer clusters per
  half. In the library, `GapOptimizedClustering.cluster(..., sequences=)` (and
  `HistogramGapClustering`) does all this; given only a matrix it keeps the matrix's order, and
  `GapOptimizedClustering(**PREVIOUS_GAP_RULES)` (`core.py`) keeps the earlier width and tie rules.
  `gaphack-refine` has its own rule (see below). The log gives the clusters in distinct sequences
  and then in records.
- **`gaphack-refine`: default min-split 5 mismatches (was 4), and gaps within rounding are equal.**
  Its scopes and split pass compare gaps within `GAP_TIE_TOLERANCE`, keeping ties with the earlier,
  less merged configuration (`core.REFINE_GAP_RULES`; ties to the merged one changed more and did
  no better here). With these rules and the presumed width, the family sweep's 20 settings were
  run again on its 170 halves: agreement with names fell at min-split 2 to 4 and held from 5 up,
  and 5 beat 4 on both halves (per-name F1 +0.0030 / +0.0034, well-supported supertree clades cut
  -83 / -61, every interval clear of zero). Against 0.8.0's command: per-name F1 +0.0014 / +0.0023,
  clades cut 1,048 -> 1,024 / 1,087 -> 1,045. The presumed width follows the min-split (4.5).
  `RefinementConfig(gap_tie_tolerance=False)` compares exactly; `--min-split-mismatches 4` gives
  the old threshold; `RefinementConfig.previous_algorithm()` is unchanged.
- **Target mode gives a tie between equal gaps to the larger cluster, as its rule says, not to
  rounding.** The same gap reached by different arithmetic can differ in the last digits (about
  1e-16), and gaps were compared exactly, so rounding often decided a tie for the smaller cluster.
  Gaps within 1e-12 of each other are now equal (`GAP_TIE_TOLERANCE`; two different gaps on
  whole-mismatch distances differ by about 1e-5 or more), and a gap of 0 that rounding makes
  2e-15 no longer counts as a barcode gap. On 5,700 test pages the query cluster changes on 2.1%
  / 1.8% of pages at P95 (two halves of the data) and 1.1% / 1.5% at P100, always to the larger
  of the tied sizes: per-name F1 +0.0002 / +0.0004 at P95 and +0.0000 / +0.0006 at P100, and on
  the changed pages the query cluster cuts a well-supported supertree clade about half as often
  (P95: 65% / 77% of them before, 33% / 50% after). `TargetModeClustering(gap_tie_tolerance=0)`
  compares exactly, as before. Full mode follows (see above).
- **A single sequence is treated like a few near-identical ones (presumed width).** A barcode gap
  compares a cluster's spread with its distance to the rest, and one sequence has no spread to
  measure, so each tool used a convention that two identical records escaped: whether a specimen
  was sequenced once or twice could decide whether it lumped. Now no cluster is taken as narrower
  than a presumed width, and a single sequence is taken as exactly that wide, as if a second
  record of it lay that far away; one record, identical records and records closer than the
  width are treated alike. New option `--presumed-width-mismatches` in `gaphack` (target mode,
  and full mode with the local gap), `gaphack-blast` and `gaphack-refine` (need not be whole).
  - **Target mode and `gaphack-blast`**: half of min-split (3 mismatches on full ITS); identical
    sequences are also counted once, since a copy doubled the query's weight in the percentiles
    and changed the result on 5-7% of test pages. On 5,644 test pages with the query's own species
    removed, a lone query was lumped with another named species beyond min-split on 5.9% / 3.2%
    of pages (two halves of the data); now 3.5% / 1.1%, the same as with a real second record.
    The query cluster of ordinary pages changes on 14 and 4 of about 2,800 per half. The JSON
    diagnostics gain `presumed_width` and `presumed_width_mismatches`.
  - **`gaphack-refine`**: min-split less half a mismatch (4.5 at its new default min-split of 5;
    measured at 4, where it is 3.5). A singleton is placed in its
    nearest cluster only if no barcode gap of a mismatch or more separates them; otherwise it
    stands as a cluster of its own. The split pass tests lone records like other parts, and the
    merge of clusters without a barcode gap takes no cluster as narrower than the width
    (`cluster_summary.tsv` reports a single sequence that wide). Names with a single sequence in a
    test set were lumped into another name's cluster 20.7% / 19.8% of the time; now 16.2% / 14.4%,
    at a cost of 0.0024 / 0.0013 in per-name F1 (about 1,240 more singletons per half).
    `RefinementConfig(presumed_width=False)` keeps the rules of 0.8.0.
  - The defaults come from the data: a named sequence's nearest relative of the same name is 0 or
    1 mismatch away for 80% of sequences and within 3 for 90%. Full mode (`gaphack` without
    `--target`) follows with the local gap (see above).
- **`gaphack --target` writes a seed that stands on its own as the target cluster.** A target
  cluster of one sequence went into the `unclustereds` file with every sequence outside it, and
  no `cluster_001` file was written (in TSV, the seed was `unclustered`). With the presumed width
  (below) a lone seed is a result like any other, so it is now `cluster_001` (`cluster_1` in TSV).
  The log gives the size of the target cluster.
- **Target mode no longer discards a cluster because of a later merge within min-split.**
  `gaphack --target` and `gaphack-blast` choose the size with the widest gap among those that
  leave no sequence within min-split outside. Since 0.7.2 that was enforced by excluding every
  size before the last merge within min-split. With percentile linkage (P95, the default) the
  last members of a large neighbouring group fall within min-split of the grown cluster,
  although they are far from the query; their merges then excluded the query's own cluster,
  even though it left nothing close outside. A size is now excluded only when the merge right
  after it is within min-split, which is exactly when a sequence that close is left out. On a
  reported BLAST page with its far group removed (max-lump 20 mismatches), P95 lumped the
  query with a group 13 mismatches away (43 sequences, no gap) while P100 split it; both now
  give the query's own 2 records. On 5,700 test pages at the default thresholds the choice
  changes on 4 of 11,400 runs (P95 and P100), with no change in agreement with names.
- **An undefined gap is reported as undefined, not as 0.** A gap needs pairs on both sides.
  In target mode (`gaphack --target`, `gaphack-blast`) a cluster that takes in every sequence
  has none between (and the query alone none within, which the presumed width above now
  fills). In full mode (`gaphack`)
  a single cluster has none between, and with the global gap a result of only singletons has
  none within. All of these reported a gap of 0, which reads as a measurement (the clusters
  touch). They now report `None` in the library and `null` in JSON (`--export-metrics`,
  `gap_history` and `best_config`, whose per-percentile entries are `null` too). The choice of
  clusters is unchanged in every tool: an undefined gap still competes as 0. `gaphack-refine`
  counts it as 0 as before; only the details of the best gap in its checkpoint `state.json`
  read `null` where they read `0.0`.
- **`gaphack-blast` reports a barcode gap only if the query cluster was chosen by one.**
  `barcode_gap_found` was `true` whenever the members' identities to the query were all higher
  than those of the non-members. But the cluster is chosen by the gap between all pairs within
  it and all pairs across (at the target percentile), and on many pages no size within
  max-lump has a positive gap: the cluster is then a default (the least negative gap, or every
  hit within reach), and the identities to the query can still separate by chance. Now
  `barcode_gap_found` also needs the chosen size's gap to be positive; `gap_size_percent` is
  unchanged, and the text output explains a positive gap with no barcode gap found. On 5,700
  test pages this turns `barcode_gap_found` false on 1.9% of pages at P95 (the default; 107
  of 5,700) and on 18.5% at P100 (1,052), and never turns it true.
- **`gaphack-blast`'s gaps take a query cluster as at least the presumed width wide.** A query
  alone used its identity to itself (100%) as the lowest identity in its cluster, so its gap was
  the whole distance to the nearest hit, and its `--nearest-cluster` gaps were `null`. Now the
  lowest identity within a query cluster counts as at most 100% less the presumed width, and a
  query alone as exactly that, in `gap_size_percent` and in the nearest-cluster gaps; the
  identity statistics (`intra_cluster_identity`) are still as measured. A query cluster whose
  members all lie within the presumed width of the query reports a gap smaller by up to that
  width. `gap_size_percent` is `null`, and the text output prints `Gap size: N/A`, only when no
  hit lies outside the query cluster.
- **Checked once on three families kept out of all tuning** (Psathyrellaceae, Hydnaceae,
  Xylariaceae; every tool at its defaults, 0.9.0 against 0.8.0, by rules fixed before the runs).
  Nothing is worse beyond its interval. `gaphack-refine`: per-name F1 -0.0065 (-0.0147 to
  +0.0002), well-supported clades cut 117 -> 106 of 2,940; min-split 5 against 4 under the new
  rules -0.0021 (-0.0082 to +0.0034). Full mode, 5 groups: +0.0019, clades 14 -> 13. Target mode,
  240 pages: -0.0032 (-0.0094 to +0.0013) at P95, -0.0005 at P100. The cost to names comes from
  the presumed width (small names with one member left apart in `gaphack-refine`, two queries in
  target mode); per-name F1 does not count the single-sequence names it protects (lumped 22.7% ->
  18.7% in `gaphack-refine`).

### Fixed
- **`gaphack-refine` runs that shared a `--distance-cache` folder could fail.** Two runs on the
  same input write a cache of the same name, and both wrote it through the same temporary file,
  so the second to finish found that file gone (`FileNotFoundError`). This happened at the
  start of a run, or at the end, after refinement had finished, and then the result was lost.
  Each run now writes a temporary file of its own. A cache that cannot be written is a warning,
  and the run goes on without saving it. With 8 processes saving the same cache 200 times
  each, 1,116 of 1,600 saves failed before and none after. Results are unchanged.

### Documentation
- **README, "Thresholds by Family":** a sweep of the thresholds of `gaphack-refine`, target mode
  and full mode on 85 family and order sets (188,750 ITS sequences), with settings chosen on
  one half of each set and scored on the other. In all three the best single setting is the
  0.8.0 default, and a setting chosen per order or per family does no better than the default
  on the other half. The section has the per-family figures and the limits of the test, and,
  since the rules of 0.9.0, the re-run that moved `gaphack-refine`'s min-split to 5 and the
  check on the three families kept out.
- The README said results were steady for "a max-lump of 12 or more". That was so on the 17
  groups the defaults were chosen on; in the sweep a max-lump of 16 agreed less well with
  names than 12 in every tool. The sentence now says so.

## [0.8.0] - 2026-11-29

**Results change in every tool.** What to know before upgrading:

- **Every tool aligns each pair of sequences on its own.** `gaphack`, `gaphack-blast` and
  `gaphack-analyze` used to read their distances from one SPOA alignment of the input. They
  now measure a pair as `gaphack-refine` does, so a pair has the same mismatches in every
  tool, whatever else is in the input and in whatever order. SPOA is no longer needed. It
  costs time: a page of 50 hits in `gaphack-blast` takes about 1.5 s where it took 0.1 s.
  `--distance spoa` gives the earlier distances.
- **Distances are larger in every tool.** A difference in the length of a homopolymer run
  shorter than 6 bases now counts as a mismatch, so close ITS sequences come out about 2
  mismatches farther apart. `--hp-normalize-min-length 1` gives the earlier measure.
- **`gaphack` and `gaphack-blast` take their thresholds in whole mismatches**, as
  `gaphack-refine` does: `--min-split-mismatches` (default 6) and `--max-lump-mismatches`
  (12). The fractions of 0.7.x, `--min-split` and `--max-lump`, still work and are
  deprecated. `gaphack-blast` also grows its cluster at the 95th percentile now, as
  `gaphack --target` does. With `--distance spoa --hp-normalize-min-length 1 --min-split 0.005`,
  `gaphack --target` gives its 0.7.2 results, and so does `gaphack-blast` with
  `--target-percentile 100` added (identical on 22 test runs, but for new fields in
  `gaphack-blast`'s JSON). Full-mode
  `gaphack` does not, because the fixes to its merge selection and the new tie-breaking also
  apply (6 of 9 test runs differ).
- **`gaphack-refine` has a new default algorithm, and it needs vsearch.** Its thresholds are
  whole numbers of mismatches: `--min-split` and `--max-lump` now stop with an error,
  `--close-threshold` is optional and deprecated, and `--renumber` is gone. It writes two new
  tables beside the clusters. No set of options reproduces 0.7.x results; the nearest is given
  under Changed.
- **Library callers.** `BlastAnalyzer` takes its thresholds in whole mismatches
  (`min_split_mismatches`, `max_lump_mismatches`; fractions still accepted) and defaults to
  the 95th percentile. `GapOptimizedClustering` and `TargetModeClustering`, which cluster a
  distance matrix, default to `min_split=0.01` (was 0.005). Everything that computes distances (`calculate_distance_matrix`,
  `MSACachedDistanceProvider`, `BlastAnalyzer`, `refine_clusters`) defaults to
  `hp_normalize_min_length=6`. `calculate_distance_matrix` and `BlastAnalyzer` align each pair
  on its own (`distance_method="affine"`; `"spoa"` for the earlier way), in the calling
  process: `calculate_distance_matrix` takes `num_threads` for worker processes, which large
  inputs need. `refine_clusters` and `RefinementConfig` default to what the `gaphack-refine`
  command does, so they need vsearch; `RefinementConfig.previous_algorithm()` is the
  configuration they had before, and a call that passes fractional thresholds with the
  default configuration stops and says so.
- **Requirements.** adjusted-identity 0.2.11 or later, Biopython 1.80 or later, and vsearch
  for `gaphack-refine`'s defaults. SPOA only for `--distance spoa`.

### Added
- **`--organism CODE`** on all four commands: orients the
  sequences to one strand before anything else, using pyitsx with the ITSx profiles of that
  group (`F` for fungi). Sequences on the reverse strand are reverse-complemented. Sequences
  that pyitsx reports as chimeric, or cannot orient, are left out of the run and of the
  output, with a warning for each. Needs the optional dependency:
  `pip install "gaphack[orientation]"`. On a 50-sequence Russula test file, two of the seven
  records of one species are on the reverse strand and form a cluster of their own without it.
  `gaphack-blast` stops if the query, its first record, is among those left out. `gaphack
  --target` finds its targets in the input before orientation, so a target on the reverse
  strand is still found.
- `tie_break_epsilon` parameter on `GapOptimizedClustering`, exposed as
  `--tie-break-epsilon` on `gaphack` and `gaphack-refine` and plumbed through
  refinement's internal gapHACk calls. **Default "auto"** derives epsilon per
  run (or per refinement scope) as half the distance-lattice quantum,
  1/(2 * normalization_length): within one run all normalized distances sit on
  a lattice of spacing 1/L (integer adjusted-mismatch counts over the shared
  median normalization length L), so sub-lattice objective differences come
  from percentile interpolation, not evidence. The derived epsilon and its L
  are logged at INFO level. The merge-selection contract with epsilon > 0:
  gap scores are quantized into epsilon-wide buckets (floor(gap/epsilon));
  within a bucket, the candidate with the smaller merge distance wins; across
  buckets, the higher bucket wins. This is a total order, so single-process
  scans and multiprocess per-chunk reduction deterministically select the same
  merge (verified byte-identical). Resolves knife-edge near-ties — candidate
  merges whose gap scores differ by less than metric noise — in favor of
  merging clusters that are actually close, instead of letting percentile
  dilution steer a small cluster into a large distant one. Explicit numeric
  values override auto; epsilon = 0 preserves the historical behavior exactly
  (pure gap comparison, first-scanned candidate wins ties), and auto falls
  back to 0 when no normalization length is available (precomputed matrices).
- **`gaphack-refine --set-aside-partials [FRACTION]`** (off by default): leaves sequences
  shorter than FRACTION of the median length (default 0.75) out of refinement, then places
  each in its clearly nearest cluster using distances over the pair's own overlap. A partial
  without a clear nearest cluster stays a singleton. Decisions are written to
  `partial_placements.tsv`.

### Changed

#### All tools
- **Every tool takes its distances from pairs aligned on their own** (`--distance affine`, the
  default on all four commands; `--distance spoa` for one SPOA alignment of the input, as
  before). `gaphack-refine` already did in this release. `gaphack`, `gaphack-blast` and
  `gaphack-analyze` now do too, through the same code, so a pair has the same mismatches in
  every tool. Measured with the commands at their default thresholds:
  - Full-mode `gaphack`, 17 groups of 161 to 438 ITS sequences: 42 well-supported supertree
    clades split, against 71 with SPOA distances and 127 for 0.7.2. Mean per-name F1 against
    curated names 0.928, 0.905 and 0.894.
  - Target mode, 480 simulated BLAST pages: F1 0.899 with either distance at
    `--target-percentile 95`, and 0.906 against 0.902 at 100.
  - Held-out check, on two families that took no part in choosing the defaults
    (Hymenogastraceae and Pezizales; 7 groups, 240 pages, scored once): 39 clades split,
    against 55 with SPOA distances and 58 for 0.7.2; mean per-name F1 0.814, 0.818 and
    0.835; target mode F1 0.887 with either distance. Fewer clades are split there too, but
    agreement with names is level with SPOA distances and no better than 0.7.2.
  - Input order: the distances do not depend on it. The clusters still can, where two merges
    are equally good and the first in the input wins. In three input orders the 17 groups
    split 42, 44 and 41 clades, against 64 to 78 with SPOA.
  - Time: about 2.3 ms per pair of ITS sequences per core. `gaphack` and `gaphack-analyze`
    align every pair, on all cores (`-t`, new on `gaphack-analyze`): a 500-sequence file took
    50 s on 18 cores, against 32 s with SPOA (26 s against 9 s with `--gap-method global`).
    `gaphack --target` aligns only the pairs the growing cluster needs, on the workers too.
    `gaphack-blast` does the same in one process: a page of 50 hits took 1.5 s (0.1 s with
    SPOA), and a page of 100 took 3.5 s at the median and up to 14 s (0.3 s).

  No command needs SPOA any more unless `--distance spoa` is given. In the library,
  `calculate_distance_matrix` and `BlastAnalyzer` take `distance_method`,
  `PairwiseDistanceProvider` is the provider behind target mode, and `gaphack-blast`'s JSON
  reports `diagnostics.distance_method`.
- **A length difference in a homopolymer run shorter than 6 bases now counts as a mismatch.**
  Releases up to 0.7.2 ignored every difference in homopolymer length. Per-position error in
  homopolymers stays at the level of other positions through a run length of 5, so a
  difference in a short run is signal: on the *Russula katarinae* / *olympiana* pair, the old
  measure left 2,209 cross-species pairs within a distance of 0.005, and the new one leaves
  none. The run length is the new option `--hp-normalize-min-length` (default 6) on all four
  commands, and `hp_normalize_min_length` in the library. A value of 1 gives the old measure;
  use it together with `--min-split 0.005` (below). The distances `gaphack-analyze` reports
  are larger than in 0.7.x for the same reason; its JSON report records the setting, and the
  `--organism` code.
- **Requires adjusted-identity 0.2.11 or later**, whose scorer is several times faster
  (286 → 55 µs per aligned pair at hp=1, 347 → 113 µs at hp=6, on fungal ITS rows) with
  identical results: 0 differences from 0.2.10 on 194,276 aligned pairs at both thresholds.
- **Requires Biopython 1.80 or later** (was 1.79). gaphack-refine's pairwise alignments read
  `Alignment.coordinates`, which 1.79 does not have: the test suite fails under 1.79 and
  passes under 1.80.

#### `gaphack` and `gaphack-blast`
- **`gaphack` and `gaphack-blast` set their thresholds in whole mismatches**:
  `--min-split-mismatches` (default 6) and `--max-lump-mismatches` (12), at the median
  sequence length, in full and in target mode. In 0.7.x they were fractions of that length,
  `--min-split 0.005` and `--max-lump 0.02`. Two things changed.
  - *The value of min-split.* 0.005 is about 3 mismatches on full ITS, and it belonged to the
    old homopolymer setting: with short-run length differences counted, close ITS sequences
    are about 2 mismatches farther apart (pairs that were 3 apart now average 4.3), so the
    fast merge stopped too early. On 17 groups of 161 to 438 ITS sequences from four
    families, full mode with the local gap and SPOA distances, 0.7.2 split 127
    well-supported supertree clades, and this release 224 at 0.005 and 75 at 0.01. Results
    were steady for a min-split of 5 to 8 mismatches, and two close species merge at 9.
  - *The unit.* A distance is a number of mismatches divided by the median length, so a
    fraction means different counts at nearby lengths: 0.01 is 5 mismatches at a median of
    582 bp and 6 at 600. Full mode also merged strictly below the fraction and target mode
    at or below it, one mismatch apart for the same number. From counts both merge pairs of
    up to that many mismatches. The defaults are for full ITS (medians of 500 to 699 bp);
    at other median lengths they scale with the length, with a warning, and counts given
    are used as given.

  With the defaults as they ship, the 17 groups split 42 clades, and mean per-name F1
  against curated names is 0.928 (0.894 for 0.7.2). In target mode, on 480 simulated BLAST
  pages, F1 of the query's cluster against the query's curated name is 0.899 (0.882). The
  counts and the fraction 0.01 gave the same full-mode result (42 clades either way); in
  target mode the count scored 0.004 lower, because 0.01 came to 5 mismatches on the pages
  with a median under 600 bp.

  The thresholds were chosen on these same groups and pages. A held-out check on two other
  families (Hymenogastraceae and Pezizales: 7 groups and 240 pages, scored once) repeats
  the gain over 0.7.2 only in part. The defaults split 39 clades against 58, a difference
  whose 95% interval reaches zero. Mean per-name F1 is 0.814 against 0.835: level in
  Pezizales (0.856 against 0.849) and lower in Hymenogastraceae (0.791 against 0.828),
  where the defaults merge some close species that 0.7.2 kept apart (names a median of 4 to
  8 mismatches from each other). In target mode F1 is 0.887 against 0.882, a difference
  inside its interval. See "Default thresholds" in the README.

  `--min-split` and `--max-lump` still take fractions and are deprecated. If either is given,
  both thresholds are fractions (the other at 0.01 or 0.02), no count may be given, and the
  run says how many mismatches they come to. A run whose thresholds contradict each other
  stops before anything is aligned. In the library, `BlastAnalyzer` takes
  `min_split_mismatches` and `max_lump_mismatches`, and its results report them.
  `GapOptimizedClustering` and `TargetModeClustering` cluster a distance matrix and know no
  lengths, so their thresholds stay distances (defaults 0.01 and 0.02; they log a warning
  when `min_split` is above `max_lump`); `resolve_core_thresholds(length)` gives the
  distances for the commands' counts.
- **`gaphack-blast --target-percentile` defaults to 95** (was 100), in `BlastAnalyzer` too, so
  that it grows the query's cluster as `gaphack --target` does. `--target-percentile 100`
  gives the earlier complete linkage. On 480 simulated BLAST pages the two were close, with
  100 a little ahead: F1 against the query's curated name 0.899 at 95 and 0.906 at 100, and
  the query's cluster split a well-supported supertree clade on 19% of the pages against 10%.
  The option now accepts 50 to 100 in both commands (`gaphack-blast` accepted 1 to 100).
- **`gaphack` uses every CPU core by default.** Without `--threads` it used at most 4 worker
  processes whatever the machine had. `--threads N` still sets the number.
- **`gaphack --gap-method global` is far faster.** A barcode gap is now computed from counts
  of each distinct distance instead of sorted lists of every distance. Output is identical. A
  449-sequence input took about 3 s instead of 265 s, and a 500-sequence one 8 s instead of
  35 s, most of it now the alignment. It runs in one process and ignores `--threads`. The
  local gap, the default, is unchanged.
- **Thresholds and paths are checked before the run starts.** `gaphack` stops with a message
  when `--min-split` is not below `--max-lump` or the `--distance-matrix` file does not exist.
  `gaphack-analyze` stops when `--bins` is not positive, when a `--gap-percentiles` value is
  outside 1 to 100, or when no cluster has two sequences to compare.
- When the best configuration is a single cluster (whose gap is undefined and
  reported as 0.0), gaphack now logs an explicit "no multi-cluster partition
  achieved a positive gap" verdict instead of reporting it silently.

#### `gaphack-analyze`
- **Every distance of a report is on one scale.** A pair's mismatches are divided by the
  median length of all the sequences analyzed, which the report now states
  (`normalization_length`). Before, the distances within a cluster were divided by that
  cluster's median length and the distances between clusters by the median of all, and the
  barcode gap subtracted one from the other. On 37 clusters of a 500-sequence test file the
  within-cluster percentiles of 34 moved slightly (the pooled 95th percentile from 0.00884 to
  0.00877); the distances between clusters did not change. Each pair is also aligned once
  now, not once in its cluster and again among all (28 s for that file where it took 32).
  In the library, `calculate_cluster_distances` does this, and `calculate_distance_matrix`
  takes a `normalization_length`.

#### `gaphack-refine`
- **gaphack-refine uses context-free distances by default** (`--distance affine`): affine
  pairwise alignments, computed on demand and kept in a sparse cache (`--distance-cache`),
  for scopes, medoids and the proximity graph. Results no longer depend on input order, on
  what the sequences are called, or on the names of the input cluster files.
  Needs vsearch. `--distance spoa` keeps the per-scope SPOA alignments. A saved cache is
  reused only under the versions of adjusted-identity and Biopython that wrote it, since
  another version of either may score a pair differently; otherwise the run says so and
  computes the distances again. Its lists of near neighbors also depend on vsearch and edlib,
  which choose the candidate pairs: under another version of either, the lists are built
  again from the saved distances. A cluster is represented in the proximity graph by a
  full-length member whenever it has one, since a partial sequence is compared over fewer
  positions and would otherwise look central.
- **gaphack-refine sets its distance thresholds in whole mismatches**:
  `--min-split-mismatches` (default 4), `--max-lump-mismatches` (12), `--close-mismatches`
  (defaults to max-lump) and `--placement-margin-mismatches` (4). `--min-split` and `--max-lump`
  now exit with an error. `--close-threshold` is no longer required, and is deprecated: it is
  rounded to mismatches and never falls below max-lump. Distances are mismatches divided by the
  median length, so a fractional threshold lands on a different count at nearby lengths: 0.005
  allowed 3 mismatches at a median length of 609 but only 2 at 600 or 582, and that one mismatch
  changed a 21,839-sequence result from 4,238 to 3,622 clusters. The defaults are for full ITS
  (median 500 to 699 bp). At other lengths they scale with length, with a warning, and explicit
  counts are used as given. In the library, `refine_clusters` takes `thresholds`
  (`MismatchThresholds`), and the default counts when given none; fractions are accepted
  only by the previous algorithm.
- **gaphack-refine's default fast-merge cutoff is 4 mismatches**, one above what
  `--min-split 0.005`, the other tools' default before this release, means on full ITS. On ITS
  test sets of 334 to 21,839 sequences, 4 cut fewer supertree clades and agreed better with
  curated names than 3, or tied.
- **gaphack-refine's default placement margin is 4 mismatches**: a singleton joins its nearest
  cluster only if that cluster is at least 4 mismatches closer than the runner-up. On ITS test
  sets of 8,808 and 21,839 sequences, this cut fewer supertree clades than a margin of 3 with
  the same agreement with curated names, and left 6-7% more singletons.
- **gaphack-refine's proximity graph uses vsearch by default** (`--search-method blast` keeps
  BLAST), so its default path no longer needs BLAST+. On a 21,839-sequence ITS test set, vsearch
  took 35% less time and converged in 15 iterations, while BLAST reached a limit of 20
  (measured before the convergence fix under Fixed, which adds iterations).
- **gaphack-refine's near-neighbor search is much cheaper**: a vsearch self-search proposes
  candidates instead of aligning exhaustively. It sets no limit on hits per sequence, so the
  lists stay complete inside species of several hundred sequences. On a 5,266-sequence set it
  finds 99.1% of the pairs within the search radius.
- **gaphack-refine now reaches a stable state** (`--accept hybrid:3`): after three
  exploratory iterations, a scope's result is kept only if it raises the whole-set local
  gap. Previously, runs on large sets could cycle until the iteration limit.
- **gaphack-refine adds two final stages**: a split pass that keeps a split only when its
  parts have a real P95 barcode gap (`--no-split-pass` to skip), and placement of singletons
  into a clearly nearest cluster (`--no-placement` to skip).
- **gaphack-refine cuts a neighborhood that has no barcode gap at a fixed distance**
  (`--fallback-cut-mismatches`, default 8; `--no-fallback-cut` for the earlier behavior). When
  no way of splitting a refinement scope gives a positive gap, gapHACk keeps the least negative
  one, which in practice is the fast-merge partition: a cut at `--min-split-mismatches`. That
  broke a 449-sequence neighborhood around one wide species into 61 clusters and 32 singletons.
  Such a scope is now cut where clusters are more than 8 mismatches apart, and a scope that
  merged into one cluster stays whole. On five ITS test sets, 11% to 34% of the scope results
  with more than one cluster had no gap. With the cut, four sets of 4,610 to 21,839 sequences
  split fewer supertree clades (41 to 35, 108 to 90, 279 to 229 and 148 to 123), with equal or
  better agreement with curated names. Used with `--gap-method global`. The other gapHACk
  tools are unchanged.
- **gaphack-refine reports a neighborhood without a barcode gap at two levels.** After the
  fallback cut, clusters that no barcode gap separates are merged again (gap: the 5th percentile
  of the distances between two clusters minus the larger of their 95th-percentile widths; a
  merge needs a gap under one mismatch and a linkage within `--max-lump-mismatches`). The
  clusters written as FASTA files are these merged groups. `cluster_pieces.tsv` lists what the
  cut makes of each cluster taken alone, and `cluster_summary.tsv` gives each cluster's width,
  nearest cluster and the gap to it, in mismatches. A fixed cut could not serve every lineage:
  on test sets from two families, one wanted 12 mismatches and the other 8, and distances alone
  did not tell a wide species from a group of close ones. On five ITS test sets of 334 to
  21,839 sequences the clusters split fewer supertree clades than the cut alone (35 to 25, 90
  to 87, 229 to 205 and 123 to 49). Agreement with curated names (adjusted Rand index) rose
  from 0.725 to 0.955 in a family with wide species and fell from 0.864 to 0.801 in a family
  with a group of close species, where the pieces give 0.874. `--no-fallback-merge` keeps the
  cut alone.
- **gaphack-refine clusters a neighborhood far faster**: a scope's barcode gap is now computed
  from counts of each distinct distance instead of sorted lists of every distance. Results are
  identical. On an 8,808-sequence ITS test set, clustering all 1,830 scopes took 2 s instead of
  254 s, and its largest scope (378 sequences) 0.05 s instead of 36 s. With saved distances,
  whole runs took 80 s instead of 367 s on that set, 143 s instead of 660 s on a 21,839-sequence
  set, and 10 minutes instead of 30 on a 5,266-sequence set with two species of about 300
  sequences, where the split pass now takes most of the time. Used with `--gap-method global`,
  the default. These whole-run times are from before the convergence fix under Fixed, which
  adds iterations; that entry has the current ones.
- **gaphack-refine clusters each scope in a single process**: refinement used to start a new
  process pool for every scope, and on macOS each worker re-imports numpy and gaphack. Scopes
  are small (a median of 9 sequences on a 4,610-sequence Russula set), so start-up dominated:
  refinement of that set took 1,782 s with the pool and 195 s without, with identical
  results.
- **`gaphack-refine --max-scope-size` now defaults to 1000** (was 300). With a limit of 300, a
  species of more sequences than that could never be seen whole, and results depended on the
  limit. From 750 up they did not, on any of the five test sets.
- **`gaphack-refine --split-max-size N`** (default 300): the largest cluster the split pass
  examines. This limit used to follow `--max-scope-size`. The split pass uses the local gap,
  which slows steeply with cluster size, so a larger scope limit no longer makes it slower.
- `gaphack-refine --max-iterations` now defaults to 100 (was 10). Runs that examine every
  neighborhood before stopping (see Fixed) need more iterations: 5 to 45 on six ITS test sets
  of 334 to 21,839 sequences. A run stopped by the limit has not settled, and reports it.
- **The library defaults of refinement are those of the command.** `RefinementConfig()` and
  `refine_clusters(clusters, sequences, headers)` now give what `gaphack-refine` gives by
  default: pairwise distances, a vsearch proximity graph, `hybrid:3`, the fallback cut and
  its merge, both final stages, scopes of up to 1,000 sequences, thresholds of 4 and 12
  mismatches, and up to 100 iterations (10 with `accept="all"`, where a run may never
  settle). They were the 0.7.x algorithm until now, which made the library and the command
  two different programs. `RefinementConfig.previous_algorithm()` returns that configuration.
  A call that passes fractional `min_split` and `max_lump` with the default configuration
  stops with a message that names the three ways on; with `previous_algorithm()` it runs as
  before. The library still writes no checkpoints unless asked.
- **`gaphack-refine` takes `-t`/`--threads`**, like `gaphack` and `gaphack-analyze`: the number
  of worker processes for the pairwise alignments, and of threads for the searches. It used
  every core, with no way to say otherwise. 0 runs in a single process. The clusters do not
  depend on it: three test sets give the same result with 0, 2 and all cores. In the library
  it is `RefinementConfig(num_threads=...)`.
- **`gaphack-refine` takes `-v`, `--no-progress`, `-i` and `-o`.** `-v` is `--log-level DEBUG`,
  as `-v` is in the other commands. `--no-progress` turns the progress bars off, which nothing
  did: `--show-progress` was on by default and could not be unset (it is still accepted). `-i`
  and `-o` are short for `--input-dir` and `--output-dir`.
- **`gaphack-refine --random-seed` is deprecated.** It never had an effect: seeds are taken
  in a fixed order, so the same input always gives the same result. The option is still
  accepted, with a warning.
- **The nearest thing to the 0.7.x algorithm** is `--distance spoa --accept all
  --no-split-pass --no-placement --no-fallback-cut --max-scope-size 300 --search-method blast
  --max-iterations 10 --min-split-mismatches 3 --hp-normalize-min-length 1
  --tie-break-epsilon 0`. It does not reproduce 0.7.x results: thresholds are whole numbers
  of mismatches at each scope's median length, and this release's fixes to the clustering
  algorithm and to medoids still apply. On a 334-sequence test set, 0.7.2 gave 32 clusters
  and this command 36, with an adjusted Rand index of 0.915 between the two. Without the last
  five options, which restore 0.7.x defaults, the index was 0.541. In the library the same
  configuration is `RefinementConfig.previous_algorithm()`.

### Removed
- **`gaphack-refine --renumber`.** It did nothing: clusters were always renumbered by size
  unless `--preserve-ids` was given, and they still are. A command line that passes it now
  stops with "unrecognized arguments"; remove the option.

### Fixed

#### Clustering algorithm (`gaphack`, and every scope of `gaphack-refine`)
- **max_lump is now enforced for size-asymmetric merges**: The Phase 2 merge gate
  previously computed its percentile over the pooled merged-cluster distances
  (intra + inter), so a large cluster could absorb a small distant cluster — the
  few large inter-cluster distances vanished into the percentile. A degenerate
  full lump could then win selection with a default gap of 0.0 despite requiring
  merges well beyond `--max-lump`. The gate now uses the percentile of the
  distances *between* the two clusters, consistent with Phase 1 linkage and the
  documented behavior. Results may contain more clusters than before for datasets
  where a large cluster previously swallowed small distant ones.
- **Initial Phase 2 configuration is now a selection candidate**: The clustering
  state entering Phase 2 was never seeded into best-config tracking, so a correct
  partition (e.g. two clean species separated by less than `--max-lump`) could be
  lost to the merge path and replaced by a single merged cluster with gap 0.0.
- Clusters with no measurable inter-cluster distances (all comparisons NaN) are
  now kept split instead of treated as merge candidates at distance 0.0.

#### `gaphack` and `gaphack-blast`
- **`gaphack --distance-matrix` works with FASTA output and with `--target`.** With the
  default FASTA output the run failed after clustering ("Sequences are required"), and with
  `--target` it stopped on a variable that was never set. The sequences are now read from the
  input as in any other run, and the matrix replaces only the alignment. So the rows of TSV
  and text output carry the sequence names, where they were `seq_0`, `seq_1` and so on, and a
  matrix that is not square or has another number of rows than the input has sequences is
  refused. On a test file, clusters from a matrix equal those of a run that computes the same
  distances itself, in both modes.
- **`gaphack-blast --distance spoa` stops with an error when SPOA is not installed.** In 0.7.x,
  where SPOA was the only way, the command exited 0 and wrote a result with the query alone
  in its cluster, the reason only among its warnings. It now exits 1 and writes nothing. The
  default distances need no SPOA. `BlastAnalyzer(distance_method="spoa")` called from Python
  is as before: an alignment that cannot be made gives a result whose warnings say so.
- **`gaphack -o folder/name` no longer fails when the folder does not exist.** The run used to
  stop only after clustering had finished. The folder is now created at the start. A path ending
  in `/` is a folder, and the files in it are named after the input.
- **`gaphack --target` accepts `--target-percentile` with the default gap method.** It was
  rejected unless `--gap-method global` was also given, although target mode takes the
  percentile for its linkage and gap whatever the gap method.

#### `gaphack-refine`
- **gaphack-refine could lose sequences when resumed from a checkpoint.** A resumed run numbered
  its new clusters from 1 again, and a new cluster given the id of a live one replaced it. The
  replaced cluster's sequences were missing from the output, and the run still reported success.
  On a 4,610-sequence test set stopped after 4 iterations and resumed, 45 sequences were lost.
  The same happened to output written with `--preserve-ids` and refined again. Releases 0.7.x
  have the same code. Numbering now continues above every id in use, a new cluster can no
  longer replace a live one, and a run stops with an error if any input sequence is missing
  from its result. The resumed test run now ends with the same clusters as the uninterrupted one.
- **gaphack-refine dropped the sequences of `unassigned.fasta`.** The file's records were read
  without their sequences, so `unassigned.fasta` was written empty. They now pass through to
  the output unchanged, also with `--organism`.
- **gaphack-refine could report convergence without having examined every neighborhood**:
  within an iteration, a cluster whose neighborhood another scope already covers is left for
  the next iteration. When an iteration changed nothing, the run stopped as converged, although
  the clusters left waiting had not been examined on the final result. An unchanged iteration is
  now followed by one that examines them, and the run is converged only if that changes nothing
  either; otherwise refinement continues. Runs take more iterations, counted toward
  `--max-iterations`: on six ITS test sets of 334 to 21,839 sequences, 5, 13, 6, 13, 26 and 45
  instead of 4, 8, 5, 6, 13 and 17. Three of the sets end with the same clusters. On the other
  three the clusters cut 3, 7 and 8 more supertree clades (each within its bootstrap interval),
  with equal or slightly better agreement with curated names. With `--accept all` (the previous
  algorithm) the first unchanged iteration still ends the run: nothing there stops a change
  found afterwards from starting a new cycle. With saved distances the six runs now take
  about 2 s, 12 s, 18 s, 37 s, 5 minutes and 8 minutes, side by side on an 18-core machine. A
  first run also aligns the pairs, and costs 0.05, 0.29, 0.24, 0.71, 1.9 and 3.3 core-hours
  in all.
- **gaphack-refine resolves input clusters that share a sequence the same way every time.**
  Whether such a neighborhood counted as changed depended on the order of a set, which Python
  varies from run to run. On a 9-cluster input with two shared sequences, five of six runs
  failed with conflicts remaining or ran to the iteration limit. Clusters that share a sequence
  now always count as a change to apply.
- **gaphack-refine with `--close-mismatches` above `--max-lump-mismatches` could miss a change.**
  A neighborhood's result that only regrouped its context clusters, which never move, was
  applied anyway and gave the unchanged clusters new ids. A cluster waiting to be examined could
  then be taken for one already examined, or a real change beside it could be dropped, and the
  run reported convergence. Such a result is no longer applied. Runs at the default, where
  close equals max-lump and there are no context clusters, are not affected: six ITS test sets
  give the same clusters as before.
- **gaphack-refine no longer changes context clusters.** Clusters between max-lump and the
  close threshold are in a scope only to show where the next species lies. In 0.7.x a scope's
  result replaced them like any other cluster of the scope. They now stay as they are.
- **gaphack-refine left its search databases behind**: every refinement iteration wrote a
  BLAST or vsearch database of cluster medoids to `gaphack_knn_cache` in the system's
  temporary directory and never removed it, and runs at the same time shared that directory.
  Each database now lives in its own temporary directory, removed as soon as the proximity
  graph is built.
- **gaphack-refine reported convergence on the last allowed iteration as hitting the
  iteration limit**: a run that converged exactly on iteration `--max-iterations` logged a
  "without convergence" warning and returned `convergence_reason: iteration_limit`. It now
  returns `ami_convergence`.
- **A cluster's medoid could depend on the order of its members**: medoids were computed
  from the members in whatever order they were listed, and SPOA's alignment (and ties in
  total distance) depend on that order. On a 300-sequence Russula test set, 12 of 20
  species groups got different medoids under different member orders. Since 0.7.1, medoids
  are reused across refinement iterations by membership, so whichever order came first
  stuck. Medoids are now always computed from the members in input order, so a medoid
  depends only on which sequences are in the cluster.
- **`gaphack-refine --search-method vsearch` could crash on a cluster with no neighbor.**
  vsearch reports a query without hits as a row with `*` for the target, and that row was
  read as a hit. Such rows are now skipped.

#### All tools
- **Clearer messages when something is missing.** gaphack-refine without vsearch printed a
  traceback, and the options it suggested needed vsearch too; it now says what to install, and
  that `--search-method blast --distance spoa --accept all --no-split-pass --no-placement` runs
  on BLAST+ and SPOA alone. With `--distance spoa` and no SPOA installed, `gaphack` and
  `gaphack-blast` now say that SPOA was not found, instead of blaming divergent sequences. A
  missing or empty input folder, and thresholds that contradict each other, are reported in
  one line without a traceback.
- **An empty sequence is reported by name.** With the default distances, `gaphack-blast`,
  `gaphack-analyze`, `BlastAnalyzer` and `calculate_distance_matrix` stop with "Sequence 6
  (name) is empty". In 0.7.x `gaphack-blast` wrote a result with the query alone in its
  cluster, the failed alignment only among its warnings (`--distance spoa` still does when
  called from Python).
- **A negative `--threads`** on `gaphack` and `gaphack-analyze` is refused when the options
  are read, where it used to fail later with "max_workers must be greater than 0".

### Documentation
- Documented low-coverage "bridge" sequences (e.g. conserved-region-only partials)
  as a known failure mode: a sequence spanning few discriminating sites can appear
  near-identical to multiple divergent lineages and distort the agglomerative
  merge path.
- Documented gap-model sensitivity for mixed-span inputs (full-ITS + ITS2-only in
  one MSA): linear vs affine SPOA penalties shift identities by up to ~0.09
  through the pipeline on the new Balsamia CA01 fixture. SPOA is run with its default
  penalties, as in 0.7.x.
- The README no longer says that every homopolymer length difference is ignored, that the
  scoring cannot be changed, or that a failed SPOA alignment falls back to pairwise
  alignment; none of these is true of this release. It now describes strand orientation
  (`--organism`), and gaphack-refine's distances as the pairwise ones they are by default.
- Removed `tests/PHASE4_SUMMARY.md` and `tests/BASELINE_UPDATE.md`. They described test
  modules that were removed in 2025, and run-time and quality thresholds that no test checks.
- The "Basic Usage" example in the README runs under `if __name__ == "__main__":`. As it
  stood, on macOS and Windows every worker process ran the script again and failed, and the
  result came only after their tracebacks. The example for web applications passes
  `num_threads=0`. The README also says where `pip install` needs a compiler (Windows and
  Linux ARM), and its links work from the PyPI page.

### Tests
- Regression tests for max_lump gate enforcement and initial-config tracking
  (`tests/test_core.py::TestMaxLumpEnforcement`).
- Mixed-span distance characterization tests with vendored Balsamia CA01 fixture
  (`tests/test_utils.py::TestMixedSpanDistances`,
  `tests/test_data/balsamia_ca01_v0617.fasta`).
- The gaphack-refine integration test starts the command through the running interpreter
  (`python -m gaphack.refine_cli`), so it tests this installation and not whichever
  `gaphack-refine` comes first on the PATH.

## [0.7.2] - 2026-11-19

**Results can change:** the target-mode fix below can make the cluster that `gaphack --target`
and `gaphack-blast` report larger (never smaller), so that it includes every sequence merged
within `min_split`.

### Fixed
- **Target mode could leave out sequences within `min_split`**: `gaphack --target` (and
  `gaphack-blast`) report the cluster size with the widest gap, but the choice also considered
  sizes before a mandatory merge (distance ≤ `min_split`), so a sequence a fraction of a
  percent from the cluster could be left out. The result is now the widest-gap size among
  those that include every merge within `min_split`, as full gapHACk does. Merge history is
  unchanged. On a 200-sequence Russula test set the query's cluster grows from 18 to 40
  members with `gaphack --target` (10 to 34 with `gaphack-blast`), all of the query's species
  (47 in the set); on seven other test sets results are unchanged or gain one member.

- **`gaphack.__version__` was wrong in 0.7.1**: it still read 0.7.0 (the CLIs' `--version` was
  right). It now comes from `gaphack/version.py`, and a test checks it against `pyproject.toml`.

### Added
- **`gaphack-blast --nearest-cluster`** (`BlastAnalyzer(find_nearest_cluster=True)`): grows the
  cluster nearest to the query's from the closest outside sequence (target mode, same
  thresholds and alignment) and reports its seed, size, medoid and within-cluster identities,
  the identity distributions within the query cluster and between the two, and the barcode
  gap between them at P90, P95 and P100. Output appears only when requested.
- **`gaphack-blast --target-percentile`**: the linkage/gap percentile (default 100, complete
  linkage; `gaphack --target` uses 95). Reported as `diagnostics.target_percentile`.
- `SubsetDistanceProvider`: a view of a distance provider restricted to some sequences.

## [0.7.1] - 2026-11-19

### Added
- **Published on PyPI** (`pip install gaphack`): a GitHub Actions workflow
  (`.github/workflows/publish.yml`) runs the tests on Python 3.8, 3.10 and 3.12, checks that the
  release tag matches the package version, and uploads to PyPI with trusted publishing when a
  GitHub release is published.
- README lists the external programs gapHACk runs (SPOA, BLAST+, vsearch), which pip does not
  install.

### Fixed
- **Refinement ran to the iteration limit after converging**: the loop tests `AMI == 1.0`, but
  scikit-learn can return `1.0000000000000002` for identical clusterings, depending on label
  order (which varies with `PYTHONHASHSEED`). `gaphack-refine` then repeated the final
  iteration until `--max-iterations` and reported "Reached iteration limit without convergence".
  Identical clusterings are now reported as exactly 1.0. Final clusters are unchanged.

- **adjusted-identity declared as a git URL**: the dependency pointed at the repository's
  default branch, so installs were unpinned and package indexes and `pip install --no-deps`
  setups could not resolve it. It is now the PyPI requirement `adjusted-identity>=0.2.10`
  (for the scoring API below). Scores are unchanged from 0.2.6: 0.2.6 and 0.2.9 agree on all
  194,276 aligned pairs from seven datasets, and 0.2.10 adds no scoring change.

- **scikit-learn missing from the package dependencies**: `gaphack-refine` imports
  `sklearn.metrics`, but `pip install` did not install scikit-learn, so on a clean environment
  `gaphack-refine` failed at start-up with `ModuleNotFoundError: No module named 'sklearn'`.

### Performance
Pairwise scoring of aligned sequences was ~90% of `gaphack-refine` and `gaphack-analyze` runtime.
None of these changes alters a distance or a clustering result.
- **Score without display strings**: distances only need the adjusted mismatch count, so they
  use adjusted-identity's `score_alignment_metrics()` (new in 0.2.10), which returns the same
  metrics as `score_alignment()` without building the annotated alignment strings.
- **Vectorized column filter**: `filter_msa_positions()` uses a numpy mask instead of a
  per-character loop.
- **Pair score cache**: results are remembered per aligned pair, so alignments that are rebuilt
  with the same sequences (every refinement iteration, and again in analysis) are not rescored.
  `GAPHACK_PAIR_CACHE_SIZE` sets the maximum number of pairs kept (default 200000, 0 disables).
- **Medoids reused across refinement iterations**: only clusters whose membership changed are
  realigned when the proximity graph is rebuilt.

Measured on `gaphack --target` → `gaphack-refine --search-method vsearch` → `gaphack-analyze`
(median of 2 runs, 8-CPU Mac, adjusted-identity 0.2.10), with byte-identical output files:
91 sequences 17.4 s → 9.6 s, 150 sequences 39.2 s → 23.6 s, 200 sequences 62.3 s → 31.3 s,
300 sequences 171.0 s → 75.8 s (1.7–2.3×). Part of the gain on the 91- and 300-sequence sets is
the convergence fix: 0.7.0 ran to the iteration limit in 3 of those 4 runs.

### Tests
- `tests/test_pair_scoring.py`: the fast scoring path and the cache are each compared against
  the `score_alignment()` path on every pair of a real 50-sequence alignment
- Convergence tests for `compute_ami_for_refinement` and an end-to-end refinement run
- The `dev` extra installs `hypothesis`, which `tests/test_pair_scoring.py` imports

## [0.7.0] - 2026-01-27

### Added
- **New CLI tool**: `gaphack-blast` for analyzing BLAST search results to identify conspecific sequences
  - Gap-optimized clustering to find natural species boundaries in BLAST hits
  - JSON, TSV, and text output formats
  - Pre-binned identity histograms for barcode gap visualization (intra-cluster and inter-cluster)
  - Medoid identification for representative sequence selection
  - Comprehensive per-sequence classification with identity metrics
- **Version introspection**: All CLI tools now support `--version` flag
  - `gaphack --version`
  - `gaphack-analyze --version`
  - `gaphack-refine --version`
  - `gaphack-blast --version`
- **Centralized version management**: New `gaphack/version.py` module for consistent version across all tools
- **Histogram output**: Pre-binned identity distributions in `gaphack-blast` diagnostics
  - 0.5% bin width with empty bins omitted
  - Both raw counts and normalized frequencies for overlay visualization
  - Supports rendering barcode gap charts in integrating applications

### Documentation
- New integration guide: `docs/blast_analysis_integration.md` with:
  - Complete field reference for JSON output
  - Python integration examples
  - Histogram visualization code samples
  - Algorithm parameter tuning guidance

### Tests
- Comprehensive test suite for `gaphack-blast` (26 tests)
  - Unit tests with mocked MSA for fast execution
  - Integration tests with real biological sequences
  - Histogram functionality tests

### Changed
- **Default output location**: `gaphack` now writes output files to the current working directory instead of the input file's directory
  - Before: `gaphack /data/seqs.fasta` → `/data/seqs.cluster_001.fasta`
  - After: `gaphack /data/seqs.fasta` → `./seqs.cluster_001.fasta`
  - Use `-o /path/to/output` to specify a different location
- Output path now logged at INFO level (previously DEBUG) so users can see where files are written

### Fixed
- `--target-percentile` now correctly affects linkage distance calculation in target mode (previously hardcoded to P95 regardless of setting)

## [0.6.0] - 2025-10-17

### Changed
- **Local gap method is now the default**: Changed from global gap to local gap for more robust clustering with high-variance datasets
- **Alpha parameter defaults to 0.0**: Maximize total gap with no parsimony penalty (favors splitting over lumping)
- **Global gap retained for literature comparison**: Available via `--gap-method global` for validation against published studies

### Added
- **Parameter validation**: Strict validation prevents incompatible parameter combinations
  - `--alpha` can only be used with `--gap-method local`
  - `--target-percentile` can only be used with `--gap-method global`
- **Comprehensive gap methods documentation**: New "Gap Calculation Methods" section in README explaining:
  - Local gap method with multi-percentile calculation [90, 95, 100]
  - Theoretical grounding in silhouette coefficients (Rousseeuw, 1987)
  - Global gap method and its limitations (Wilson et al. 2023)
  - When to use each method with comparison table
  - Alpha parameter tuning examples
- **Silhouette coefficient comparison**: Documented conceptual foundations linking local gap to established clustering literature

### Documentation
- Updated all usage examples to reflect new defaults
- Added Rousseeuw (1987) to Key References
- Enhanced Features section to highlight local gap optimization
- Provided detailed guidance on gap method selection

### Rationale
Local gap is more robust for real-world datasets with high variance, as demonstrated by Wilson et al. (2023) showing global gaps fail in >50% of macrofungal genera. The connection to silhouette coefficients establishes theoretical foundations for the local nearest-neighbor evaluation approach.

## [0.5.1] - 2025-10-13

### Fixed
- Bug fixes merged from main branch during feature development

## [0.5.0] - 2025-10-13

### Removed
- **gaphack-decompose CLI tool**: Simplified to two-tool architecture (gaphack, gaphack-refine, gaphack-analyze)
- **Pass 1 from gaphack-refine**: Streamlined to single-pass iterative refinement architecture
- **Obsolete alignment-method parameter**: Removed non-functional parameter from CLI

### Added
- **Iteration checkpointing**: Save and auto-resume refinement state for long-running jobs
- **MSA coverage-based alignment trimming**: Improved distance quality by filtering low-coverage alignment regions
- **Deterministic seed prioritization**: Reproducible refinement with complete neighborhood consistency
- **Medoid and gap metric caching**: Significant performance improvements in iterative refinement
- **Enhanced iteration logging**: Detailed sequence and cluster statistics for progress monitoring
- **Density-adaptive K-NN graph**: Improved proximity graph construction for refinement

### Changed
- **Refinement architecture**: Simplified from two-pass to single iterative approach with neighborhood-based refinement
- **Convergence detection**: Enhanced AMI-based approach with improved convergence tracking
- **Distance calculation**: Enhanced MSA-based distances with overlap filtering and median normalization
- **Refinement types**: Extracted shared types to dedicated `refinement_types.py` module

### Fixed
- **Refine CLI bugs**: Removed unused code and fixed checkpoint-related bug
- **Convergence detection**: Fixed bug in AMI-based convergence logic

### Improved
- **Code organization**: Better separation of concerns with dedicated refinement types module
- **Documentation**: Updated CLAUDE.md to reflect simplified architecture
- **API clarity**: Cleaner refinement API with reduced complexity

## [0.4.0] - 2025-01-29

### Added
- **Comprehensive testing infrastructure**: 317 passing tests with 18,958 lines of test code
- **Real biological validation**: 1,429 Russula fungal ITS sequences with ground truth annotations
- **Test subsets for development**: Multiple Russula subsets (50, 100, 200, 300, 500 sequences)
- **Performance baselines**: Established thresholds for regression detection across dataset sizes
- **Quality metrics validation**: Empirically validated ARI (>0.85), homogeneity (>0.90), completeness (>0.85)
- **Custom pytest markers**: integration, performance, memory, scalability, quality test categorization
- **Phase 4 testing documentation**: Comprehensive `tests/PHASE4_SUMMARY.md` with testing strategy
- **Contributor documentation**: Enhanced `CLAUDE.md` with architectural details and implementation notes

### Changed
- **Gap-based greedy algorithm**: Removed beam search in favor of simpler gap-based heuristic with completion tracking
- **Neighborhood pruning**: Replaced arbitrary thresholds with principled N+N approach (N within max_lump + N beyond for context)
- **Triangle inequality filtering**: Unified implementation across all clustering modes with 5% tolerance
- **Cluster naming**: Eliminated redundant intermediate renumbering for clean 1:1 lineage traceability
- **Overlap handling**: Simplified by removing `--no-overlaps` mode and `jaccard_overlap_threshold` parameter
- **Close cluster refinement**: Removed significant difference check, added iterative context expansion
- **Conflict resolution**: Separated from close cluster refinement for clearer responsibilities
- **BLAST parameters**: Optimized for biological accuracy (removed aggressive pruning)
- **Post-processing verification**: Added comprehensive MECE (Mutually Exclusive, Collectively Exhaustive) verification

### Fixed
- **CLI bugs**: Fixed multiple command-line interface issues discovered during testing
- **Decompose report bugs**:
  - Fixed missing component details for close cluster refinement (incorrect indentation)
  - Fixed incomplete active-to-final cluster mapping (eliminated redundant renumbering)
- **Distance calculation consistency**: Fixed discrepancy between clustering loop and K-NN proximity graph
- **Cluster naming collisions**: Fixed conflicts in processing stage cluster IDs
- **Test failures**: Integrated demo tests into main test suite and fixed failures

### Improved
- **Decompose orchestration**: Enhanced processing stage tracking with `ProcessingStageInfo`
- **Cluster refinement**: Iterative context expansion for proper gap calculation in close clusters
- **Distance providers**: Three-tier architecture (global cache, scoped providers, precomputed)
- **Cluster graph**: BLAST K-NN graph for O(K) proximity queries instead of O(C)
- **Memory efficiency**: Hash-based sequence deduplication system
- **Medoid caching**: Optimized cluster medoid calculations with persistent caching
- **Conflict synchronization**: Improved tracking through iterative cluster merging
- **Code organization**: Major terminology cleanup and consistent naming throughout

### Removed
- **Beam search algorithm**: Replaced with simpler gap-based greedy approach
- **`--no-overlaps` mode**: Simplified overlap handling
- **`jaccard_overlap_threshold` parameter**: No longer needed with new approach
- **Significant difference check**: Removed from cluster refinement
- **Legacy overlap merging**: Replaced with principled reclustering
- **Arbitrary neighborhood thresholds**: Replaced with N+N approach
- **Proximity graph dependency**: Removed from conflict resolution (unnecessary)

### Documentation
- Enhanced `CLAUDE.md` with:
  - Quick reference section with architecture overview
  - Three-tier distance provider architecture details
  - Post-processing and refinement implementation details
  - Cluster graph infrastructure documentation
  - Testing infrastructure and performance baselines
  - Future work and experimental features
- Added comprehensive design documents for gapHACk improvements
- Documented N+N neighborhood pruning strategy
- Documented iterative context expansion for close cluster refinement
- Added algorithm development history and evolution notes

## [0.3.0] - 2025-01-06

### Added
- **New CLI tool**: `gaphack-analyze` for analyzing pre-clustered FASTA files
- **Target mode clustering**: `--target` parameter for single-cluster focused clustering from seed sequences
- **Distance analysis functions**: Calculate intra-cluster and inter-cluster distance distributions
- **Visualization capabilities**: Generate histograms of distance distributions with percentile markers
- **Multiple output formats**: Text reports, JSON data, and TSV tables
- **Barcode gap assessment**: Evaluate gap quality and existence for pre-clustered data
- **Comprehensive analysis**: Individual cluster analysis plus global cross-cluster comparisons
- **Matplotlib integration**: Professional-quality histogram generation with statistics
- **Full parameter support**: All alignment method options available for analysis

### Changed
- **FASTA output format**: Now uses two-line format (header + sequence on single line) instead of wrapped sequences
- **Target mode labeling**: Sequences not processed in target mode are labeled "unclustered" instead of "singleton"

### Dependencies
- Added `matplotlib>=3.5.0` for histogram generation and visualization

## [0.2.0] - 2025-01-06

### Added
- Multiprocessing support for gap-aware clustering phase with automatic CPU core detection
- `--threads` / `-t` CLI option to control parallelization (default: auto-detect, 0: single-process)
- `num_threads` parameter in `GapOptimizedClustering` constructor for API users
- Single-process mode (`-t 0`) for library integration and debugging
- Persistent worker caches to reduce initialization overhead in multiprocessing
- Offset-based workload distribution for optimal load balancing across worker processes

### Improved
- **Performance**: ~4x speedup on 8-core systems (200→800 steps/second) 
- **Progress tracking**: More frequent progress bar updates in single-process mode (every ~1 second)
- **Memory efficiency**: Eliminated large data structure serialization through mathematical coordinate mapping
- **Code organization**: Clean separation between single-process and multi-process implementations

### Fixed
- Cache refresh bug in single-process mode that caused early termination
- Progress bar update frequency optimized for better user feedback

## [0.1.1] - 2025-01-04

### Added
- Gap-optimized hierarchical agglomerative clustering algorithm
- Two-phase clustering strategy (fast greedy + gap-aware optimization)
- Support for adjusted identity alignment method with configurable parameters
- CLI interface with comprehensive parameter controls
- Python API for library integration
- Multiple output formats (FASTA, TSV, text)
- Percentile-based gap optimization for robustness against outliers
- Comprehensive test suite and example datasets

### Features
- Automatic barcode gap discovery and optimization
- Configurable min-split and max-lump thresholds
- Progress tracking with real-time metrics
- Size-ordered cluster output
- Metrics export for analysis and debugging