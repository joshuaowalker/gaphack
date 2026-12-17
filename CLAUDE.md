# Development Notes for Claude

This file contains development notes and future considerations for the gapHACk project.

## Quick Reference

### Architecture Overview
- **Distance Provider Architecture**: context-free pairwise distances by default in every tool, SPOA and precomputed matrices as alternatives - see [Performance Considerations](#performance-considerations)
- **Cluster Graph**: BLAST K-NN graph for O(K) proximity queries - see [Cluster Graph Infrastructure](#cluster-graph-infrastructure)
- **Iterative Refinement**: Neighborhood-based refinement with convergence tracking - see [Refinement Implementation](#refinement-implementation)
- **Result Tracking**: Comprehensive refinement tracking via ProcessingStageInfo - see [Result Tracking and Reproducibility](#result-tracking-and-reproducibility)

### Key Files by Functionality
- **Core clustering**: `core.py` (main algorithm + DistanceCache)
- **Global gap from distance counts**: `gap_histogram.py` (`HistogramGapClustering`, used by refinement scopes and by `gaphack --gap-method global`)
- **Neighborhoods without a barcode gap**: `refine_nogap.py` (merge of gapless clusters, pieces, per-cluster width and gap)
- **Target mode**: `target_clustering.py`
- **Refinement orchestration**: `cluster_refinement.py` (iterative neighborhood-based refinement)
- **Refinement stages** (CLI defaults since 0.8.0): `refine_distances.py` (context-free pairwise
  distances and their cache), `refine_thresholds.py` (whole-mismatch thresholds),
  `refine_acceptance.py` (which scope results are kept), `refine_final.py` (split pass,
  singleton placement), `refine_partials.py` (set-aside and placement of partials)
- **Refinement types**: `refinement_types.py` (ClusterIDGenerator, ProcessingStageInfo, cluster ID utilities)
- **BLAST result analysis**: `blast_analysis.py` (`BlastAnalyzer`), `blast_cli.py` (gaphack-blast)
- **CLI entry points**: `cli.py` (main gaphack), `refine_cli.py` (gaphack-refine), `analyze_cli.py` (gaphack-analyze)
- **Distance computation**: `refine_distances.py` (`score_pair`: the one definition of a pair's distance; `PairwiseDistanceStore`), `distance_providers.py` (PairwiseDistanceProvider, MSACachedDistanceProvider, PrecomputedDistanceProvider), `utils.calculate_distance_matrix`
- **Cluster proximity**: `cluster_graph.py` (ClusterGraph with BLAST K-NN)
- **BLAST integration**: `blast_neighborhood.py`
- **Neighborhood finding**: `neighborhood_finder.py`, `vsearch_neighborhood.py`

### Input Contract
- **Locus-trimmed sequences expected** (stack-wide contract adopted 2026-08-21):
  all sequences are pyitsx-trimmed to full ITS (ITS1+5.8S+ITS2) once at intake,
  with a pinned extractor version; no tool trims at comparison time. gapHACk is
  span-agnostic in code, but SSU/LSU flanks dilute distances unevenly (a flanked
  type record showed a 2x-inflated type distance in curation). Existing raw-pair
  golden vectors stay valid as vectors; new vectors derived from corpus data
  should use trimmed spans. Trimmed-span absolute identities run slightly lower
  than flanked ones — irrelevant to gapHACk's relative-gap objective, but shifts
  fixed-threshold layers downstream.

### Testing
- **Test suite**: about 1,040 tests, most of them unit tests on small constructed inputs; see
  [Testing Infrastructure](#testing-infrastructure)
- **Real biological data**: Russula ITS subsets in `tests/test_data/`, 1,429 sequences in `examples/data/`
- **Quality and speed are not checked by the suite.** They are measured by a fidelity
  harness and reported in the CHANGELOG. The harness is not part of this repository: it
  needs reference data that is not public. In the maintainer's checkout it is a separate
  local repository at `experiments/fidelity/`, which this repository ignores

## Algorithm Development History

### Gap-Optimized Clustering Evolution

The gap-optimized clustering algorithm has evolved through several iterations:

1. **Original Greedy (Distance-based)**: Used inter-cluster distance as heuristic, calculated gaps only for evaluation
2. **Beam Search Implementation**: Used gap as heuristic with configurable beam width to explore multiple search paths
3. **Current Gap-based Greedy**: Uses gap as heuristic in a greedy search, running to completion and tracking the best gap encountered (removed early termination and min_gap_size parameter)

### Future Algorithm Considerations

**Beam Search Re-implementation**:
The beam search approach was removed in favor of the simpler gap-based greedy algorithm. However, beam search could be valuable for future exploration if we need:
- Better solution quality (beam search can find gaps ~10% better than distance-based greedy)
- Exploration of multiple search paths simultaneously
- Analysis of search space characteristics

Key implementation details for future reference:
- Beam search maintained top-k partitions at each level based on gap scores
- Used partition caching to avoid recalculating the same configurations
- Explored 35-40% fewer partitions than exhaustive search while finding equivalent solutions
- Default beam width of 10 provided good balance of quality vs. performance

The beam search implementation can be found in git history if needed for future algorithm research.

## Technical Debt and Known Issues

### Bridge Sensitivity (Known Failure Mode)
Low-coverage "bridge" sequences — e.g. partials covering only a conserved region —
can defeat gap optimization. A sequence that spans few of the discriminating sites
between two divergent lineages appears near-identical to both (its votes are noise),
so the agglomerative path merges through it; once lineages share a cluster on the
path, no later partition can separate them. Observed on real curation data (ca04
case: one 583bp conserved-span partial at ~99.8% identity to both a tight core and
a ~4% divergent pair covered only 4 of 52 discriminating sites; removing that one
sequence flipped the output from a degenerate result to the correct 82+2 split at
local gap 0.294). The same artifact also defeats tree methods (spurious long branch),
so this is not specific to gapHACk's algorithm.

**Mitigation**: prefilter low-coverage members (scored span < ~0.9 × cluster median),
cluster the full-coverage set, then post-assign set-asides by identity margin
(decisive margin → assign; near-tie → flag as unresolved bridge).

**Potential in-gapHACk fix (future work)**: coverage-aware clustering — exclude or
down-weight low-span sequences during merge path formation and post-assign them.

**Second bridge class — IUPAC-ambiguity bridges** (identified 2026-08-21, an
Agaricus griseicephalus curation case): `handle_iupac_overlap=True` (passed in
`utils.py` scoring params) forgives ambiguity codes that overlap the other base,
so a consensus read with IUPAC codes at the discriminating positions between two
taxa scores ~1.0 to both sides and can glue clusters through the merge trajectory
(live case: two reads with 12-13 codes bridged taxa 10+ substitutions apart).
The forgiveness is correct for member scoring — no defaults change. Curation-side
rule: ambiguity-rich reads never anchor; cap ~2 codes. Historical note:
gapHACk once exposed `--no-iupac-overlap` (commit bb09ebf, removed in 7396931 when
adjustment params were hardcoded) — a knob on the same shared adjusted-identity
behavior, not a separate correction rule.

**Backlog options for ambiguity bridges** (parked, not scheduled):
1. adjusted-identity marks ambiguity-forgiven positions ('=' in the scoring
   format); a per-pair forgiven-count is cheap, and gapHACk could down-weight or
   flag pairs whose identity rests on many '=' positions (the bridge signature).
2. A diagnostics output listing members whose ambiguity-code count exceeds a
   threshold, so downstream tools can spot potential bridges before clustering.

### Gap-Model Sensitivity for Mixed-Span Inputs
The SPOA gap model shifts identities for clusters mixing full-ITS and ITS2-only
members: linear vs SPOA-default penalties differ by up to ~0.09 identity through
the full pipeline on the Balsamia CA01 trio (raw `score_alignment` without indel
normalization swings up to ~0.45). Clean exact-subsequence pairs are immune; the
distortion needs a third sequence pulling the POA graph. Resolved 2026-08-21:
`run_spoa_msa` uses SPOA default (convex) penalties — a gap-scoring benchmark of
that date showed identical partitions on every
labeled set vs linear, with better per-pair fidelity. Characterization tests pin
current behavior: `tests/test_utils.py::TestMixedSpanDistances` with fixture
`tests/test_data/balsamia_ca01_v0617.fasta`. If MSA gap parameters change,
re-validate against mixed-span clusters.

### Knife-Edge Merge Ties (kat/oly probe)
On the Russula katarinae/olympiana fixture
(`tests/test_data/russula_kat_oly_191.fasta`) at hp=6 with SPOA-default gaps —
the defaults at the time, now `--distance spoa` — the gap-greedy merge path lumps 5 clearly-katarinae
records into olympiana via a knife-edge record (MushroomObserver_111441).
Diagnosis (2026-08-21): the impure vs pure assignment is a 0.0002 tie in the
local-gap objective (1.1215 vs 1.1213) — below metric noise, so gap-model/hp
perturbations flip it (nonmonotone in hp). The greedy prefers absorbing the
5-block into the 150-member cluster by that hair (percentile dilution: 750 new
intra pairs vanish among 12k, while the 25-member katarinae cluster would
visibly widen). A strictly better partition (knife-edge as singleton, 1.1308)
is unreachable: Phase 1 necessarily merges the knife-edge with its
0.0014-distance neighbors, and agglomerative paths cannot unmerge.
Mitigation: `tie_break_epsilon` on `GapOptimizedClustering` ranks near-tied
candidate merges by smaller merge distance. Defaults to "auto" =
1/(2*normalization_length), half the distance-lattice quantum, derived per run
(per scope in refinement) — validated 2026-08-21: fixes kat/oly (ARI
0.750→0.867, label-pure), byte-identical partitions on every other labeled set.

### Single Sequences and Record Count (Presumed Width Since 0.9.0)
Found 2026-12-15 on the BLAST-page case described under "gaphack-blast: Alternative Groupings"
(Future Work). A single sequence has no pairs inside, so its width is undefined, and each tool filled
that hole with its own convention, which two identical records escaped: a result could change with
whether a specimen appears as one record or two (target mode at P100 with the case's far group
removed: one record lumped, two split; gaphack-refine placed a singleton by distance alone, while a
pair went through neither placement nor the split pass's consolidation). The maintainer's position:
sampling always has some influence, but 1-vs-2 is perverse because the singleton is often the
interesting case; assume sequences are not artifacts, and let a singleton form a cluster of its own.

**The rule: a width floor, not a singleton rule.** No cluster is taken as narrower than the presumed
width, and a lone sequence is exactly that wide, as if a second record lay that far away; one record,
identical records and records closer than the width then behave alike. Target mode also counts
identical sequences (case ignored) once, because an identical copy doubled the query's weight in the
P95 linkage and gap (that changed 5-7% of pages, more than the width convention did).
- **Target mode** (`TargetModeClustering(presumed_width="half", count_identical_once=True)`,
  `_cluster_distinct`, the floor in `_calculate_target_gap_metrics`): half of min-split, 3 mismatches
  at the core defaults. `CoreThresholds.presumed_width()` gives it from the counts; gaphack-blast and
  `gaphack --target` take `--presumed-width-mismatches`. `presumed_width=None` is the rule of 0.8.0.
  `gaphack --target` writes the target cluster as `cluster_001` even when it is the seed alone
  (`cli.py`; before, a lone seed went into the unclustered file with the rest).
- **gaphack-refine** (`MismatchThresholds.presumed_width`, default min-split less half a mismatch,
  4.5 at the default min-split of 5 since 0.9.0, measured at 3.5 below; `RefinementConfig(presumed_width=False)`
  and `previous_algorithm()` turn it off): singleton
  placement also needs no barcode gap of a mismatch (`MERGE_MIN_GAP`) between the singleton and its
  nearest cluster, the split pass tests lone records like any other part (`consolidate_parts` with a
  floor), and `merge_without_gap` and `describe_clusters` floor every width (so `cluster_summary.tsv`
  reports a singleton as 4.5 wide).
- **Evidence** (2026-12-16, fidelity harness, outside this repository): a named
  sequence's nearest same-name sequence is 0 or 1 mismatch away for 80% (90th percentile 2-3); a
  random same-name pair has median 2. Harness tips are all distinct strings, so counting identical
  sequences once is measurable there only through synthetic copies. Target mode, query's name
  removed from its page: lumping beyond min-split 5.9% / 3.2% (halves) -> 3.5% / 1.1% at width 3,
  the level of a real second record; widths 0-3 nearly alike, 5.5 worse. gaphack-refine: single-sequence
  names lumped 20.7% / 19.8% -> 16.2% / 14.4% at 3.5, per-name F1 -0.0024 / -0.0013 (0-2 mismatches:
  the same protection, -0.0042). The library reproduces the experiment exactly: refine partitions
  identical on all 170 halves; target mode identical on every page once the experiment's fixed 3
  mismatches is replaced by the library's half of min-split, which scales below 500 bp.
- **Full mode (0.9.0)**: the local gap floors widths at half of min-split
  (`GapOptimizedClustering(presumed_width="half")`, `LocalGapCalculator(width_floor=)`, also in the
  worker processes); a singleton used to be 0 wide there, which favoured singletons. The global gap
  pools the distances within all clusters and has no per-cluster width, so it has no floor.
  Identical sequences count once when the sequences are given. gaphack-refine keeps no width floor
  inside its gaps (`REFINE_GAP_RULES`): its presumed width works in placement, the split pass and
  the merge, and a floor in the gap as well changed nothing.
- **Held-out check (2026-12-17)**: the width is where the 0.9.0 rules cost names; see "Held-out
  Check of 0.9.0" below.
- **Still open**: near-identical records that are not identical strings still add weight to the
  percentiles (the floor covers their width, not their weight).

### Target Mode: Which Configurations Are Candidates (Fixed in 0.9.0)
Sequences within min_split always belong together, so target mode must not choose a configuration
that leaves one outside. Growth always takes the closest remaining sequence (by the percentile
linkage), so the merge after a configuration is its nearest outsider: a configuration is a candidate
unless the merge right after it is within min_split (`TargetModeClustering.cluster`, `pending`).
From 0.7.2 (ef2a463) to 0.8.0 a merge within min_split instead discarded every earlier configuration.
At P95, once growth has absorbed most of a tight neighbouring group, its last members fall within
min_split of the grown cluster although they are far from the query, and their merges discarded the
query's own cluster, which left nothing close outside. Found 2026-12-15 on a user-reported BLAST page
with its far group removed (max-lump 20: P95 lumped 43 with no gap, P100 split 2; both give 2 now).
`tests/test_target_clustering.py::TestMandatoryMerges` has that structure and checks the guarantee
directly on random matrices. On the 5,700 harness pages at the default thresholds the fix changes
4 of 11,400 runs (P95 and P100), names level: rare at max-lump 12.

### Undefined Gaps (Reported as None Since 0.9.0)
A gap needs pairs on both sides. The query alone has none within; a configuration that takes in every
sequence has none between. Target mode used to give both a gap of 0, which reads as "the clusters
touch" (a real value: on whole-mismatch distances a measured gap of exactly 0 is common).
- **Since 0.9.0 target mode reports `None`** (`target_clustering.UNDEFINED_GAP`, in `gap_history`,
  `best_config` and its `gap_metrics`). gaphack-blast's own gaps (`gap_size_percent`, the
  nearest-cluster gaps) take the lowest identity within the query cluster as at most 100% less the
  presumed width, a query alone exactly that (`_identity_ceiling`); before, a query alone used its
  100% identity to itself, and its nearest-cluster gaps were null.
  Use `None`, never NaN: `json.dump` writes NaN as a bare `NaN`, which is not JSON, and NaN
  comparisons are silently false where `None` fails loudly.
- **The choice is unchanged** (`ranked_gap`: an undefined gap competes as 0). Since the presumed width
  (see "Single Sequences") a lone query has a gap; only everything taken in is undefined in target
  mode. On pages where no candidate has a positive gap, the choice is everything if growth takes in
  every sequence (tie to the larger), otherwise the least negative gap, in effect a cut near
  min_split. (Measured below before the presumed width, when the query alone also competed as 0.) Pages without a positive gap are common on the harness
  (22-24% at P95, 43-47% at P100), but a merge within min_split happens on 99% of pages, so the
  query alone almost never wins by default (6-12 pages per half). Measured 2026-12-16 against two
  other rules for those pages (paired per-name F1 vs today, 95% intervals over sets): "everything
  within max-lump" -0.0025 / +0.0004 at P95 and -0.0103 [-0.0199, -0.0010] / -0.0009 at P100
  (halves A / B); "cut at 8 mismatches" +0.0002 / +0.0008 and +0.0027 / +0.0033, intervals
  including 0, but the query cluster cuts a firm supertree clade more often (0.25 of pages at P95
  against 0.21). Kept as it is; what changed is that such a page reports no gap.
- **Full mode** (`GapOptimizedClustering`, `HistogramGapClustering`) reports `None` for one cluster
  (no pairs between) and, with the global gap, for all singletons (no pairs within); the local gap
  gives a single sequence a width (the presumed width since 0.9.0, 0 before), so its all-singletons
  gap is a number (`_gap_is_undefined`). The conversion is at the output only (`gap_history`,
  `json_safe_config`): inside, the 0.0 of `GapCalculator`'s empty metrics and of
  `len(clusters) <= 1` in the local gap still competes, so the conversion changed no merge or
  result (gaphack and gaphack-refine outputs compared with 0.8.0 on the Russula 100 and 500
  subsets when it was made, 5707350: identical).
- **gaphack-refine maps `None` back to 0.0** in `apply_full_gaphack_to_scope_with_metadata`, so its
  statistics are as before; all singletons still trigger the fallback cut (`best_gap is None`).
  Divergence between gaphack-refine and the other tools is acceptable; between gaphack, target
  mode and gaphack-blast, keep the conventions the same.

### Ties Between Equal Gaps (Fixed in 0.9.0)
The same gap reached by different arithmetic (percentile interpolation, differences of different
distances) can differ by about 1e-16, and an exact comparison then decides a tie by rounding.
Target mode's rule gives ties to the larger cluster; comparing exactly gave the smaller one often
enough to matter (2.1% / 1.8% of harness pages at P95, 1.1% / 1.5% at P100). Since 0.9.0 gaps
within `GAP_TIE_TOLERANCE` (1e-12) are equal in the choice (`widest_gap`), in `prominent_peaks`, and
where a gap is tested against 0 (`gap_exists`, gaphack-blast's `barcode_gap_found`). Distances are
mismatches over a length and percentiles interpolate in steps of 0.01-0.05 of a mismatch, so two
different gaps differ by about 1e-5 or more. Measured 2026-12-16: per-name F1 level to slightly
better (+0.0002 / +0.0004 at P95); on the changed pages the query cluster cuts a firm supertree clade
about half as often. `gap_tie_tolerance=0` compares exactly. **Full mode** (`core.py`) compares
configuration gaps the same way since 0.9.0 (`_better_gap`), ties to the later, more merged
configuration (`gap_ties="merged"`, like target mode's larger cluster; "split" keeps the earlier, as
before). Merge candidates there already bucket near ties (`tie_break_epsilon`); what remains is
decided in content order (see "Input order" below). **gaphack-refine** (scopes, fallback cut, split
pass) compares within the tolerance too but keeps ties to the earlier configuration
(`core.REFINE_GAP_RULES`, carried by `ResolvedThresholds.gap_rules`; `RefinementConfig(gap_tie_tolerance=False)`
and `previous_algorithm()` compare exactly, `PREVIOUS_GAP_RULES`). Measured 2026-12-16 on the 170
sweep halves at 4 / 8 / 12: ties to the merged configuration F1 -0.0008 / +0.0008, firm clades +36 /
-16, about 400 fewer singletons per half; ties to the earlier one +0.0003 / +0.0001, firm +22 / +5,
singletons unchanged. `cut_at` (min_split = max_lump, no gap phase) keeps `PREVIOUS_GAP_RULES`.

### Full Mode Under the Rules of 0.9.0 (Measured 2026-12-16)
The maintainer's process: make full mode consistent with target mode's fixes unless a serious regression
shows, then tune gaphack-refine for them. On the family sweep's 97 full-mode regions (up to 300
sequences, local gap, the command's defaults; halves A / B), against the rules before 0.9.0:
- Tie tolerance alone: no change with ties to the earlier configuration, 1 cluster with ties to the
  merged one. Content order alone: names +0.0012 / +0.0005. Before it, two shuffled input orders
  changed the result on 23 of 54 and 20 of 43 regions; with it, none.
- Width floor of 3 mismatches (local gap) alone: per-name F1 -0.0084 [-0.0199, +0.0000] / -0.0040
  [-0.0178, +0.0095]; firm supertree clades cut 196 -> 175 / 158 -> 125; about 105 fewer clusters
  and 75 fewer singletons per half; single-sequence names lumped 42 -> 46 of 238 / 31 -> 36 of 157.
  The floor removes the local gap's bias toward singletons (width 0), so full mode lumps a little
  more: names slightly worse (inside the intervals), supertree clearly better.
- Everything together, ties merged: F1 -0.0049 [-0.0154, +0.0033] / -0.0055 [-0.0194, +0.0061]; firm
  clades cut 171 / 131. Ties to the earlier configuration: -0.0049 / -0.0025, the same clades cut.
- Adopted as the defaults (no serious regression). The command reproduces the measured variant.

### gaphack-refine Under the Rules of 0.9.0 (Measured 2026-12-16)
The family sweep's 20 settings re-run on all 170 halves with the presumed width and the tie rule
(choose on A, score on B, the sweep's protocol). The protocol still picks 4 / 8 / 12, but only
through its 0.005 tie margin: the new rules lower names at min-split 2 to 4 (pooled A, m4_c8 0.9191
-> 0.9170) and leave 5 and up unchanged (m5_c8 0.9207 -> 0.9201), so 5 now beats 4 on both halves:
m5_c8 against m4_c8 names +0.0030 / +0.0034, firm clades -83 / -61 (all intervals outside 0; under
the rules of 0.8.0 +0.0016, interval including 0, / +0.0020). Fallback cuts 10 and 12 at min-split 5
are level with 8 on names. Adopted: **default min-split 5** (`DEFAULT_MIN_SPLIT`), cut 8, max-lump 12.
The command against 0.8.0's: names +0.0014 / +0.0023 [+0.0004, +0.0044], firm clades cut 1048 ->
1024 / 1087 -> 1045. Single-sequence names lumped (grid points, counts as given): 20.7% / 19.8% at
4 / 8 / 12 under the rules of 0.8.0, 17.6% / 15.5% at 5 / 8 / 12 under 0.9.0 (16.2% / 14.4% at 4). The command reproduces the measured point on all 136 halves whose defaults do not
scale. Per order or per set still gains nothing reliable on names.

### Held-out Check of 0.9.0 (Psathyrellaceae, Hydnaceae, Xylariaceae; Scored Once 2026-12-17)
The three families the sweep kept out, scored once with every 0.9.0 change against 0.8.0, by a
protocol written before the runs (passes = nothing worse beyond its interval). All three tools
pass; development sets since, and no unscored region is left.
- gaphack-refine, 6 halves, 392 names: 0.9.0 against 0.8.0 names -0.0065 [-0.0147, +0.0002], firm
  clades -11 [-28, +6]; against min-split 4 under the same rules -0.0021 / -7 (inside intervals);
  pieces level -0.0006. The names lost are mostly names of 2-4 sequences with one member left alone
  by the presumed width, which per-name F1 sees while it does not see the single-sequence names it
  protects (lumped 0.227 -> 0.187). Development had +0.0011 / +0.0016.
- Full mode, 5 regions: names +0.0019, firm clades -1, three regions identical.
- Target mode, 240 pages: P95 F1 -0.0032 [-0.0094, +0.0013], P100 -0.0005; firm clades level. Ties
  changed 7 page runs, all to the larger cluster with F1 equal or better; the presumed width changed
  two queries for the worse (6 -> 60 sequences on one page, a pair -> the query alone on the other).

### Default Thresholds of the Core Tools
`gaphack` (both modes) and `gaphack-blast` take min-split and max-lump as whole mismatches at
the median sequence length since 0.8.0: 6 and 12 on full ITS (0.7.x: fractions 0.005 and 0.02).
`refine_thresholds.resolve_core_thresholds` is the one place the two counts live; `cli.py`,
`blast_cli.py` and `BlastAnalyzer` go through it, with the same rule as gaphack-refine's
`MismatchThresholds` (defaults scale with length outside 500-699 bp, explicit counts never
do). The cutoff for a count sits just above it (`mismatch_threshold`), so full mode, which
fast-merges strictly below `min_split`, and target mode, which merges at or below it, agree.
`--min-split` / `--max-lump` are the deprecated fractions: if either is given both are
fractions. `GapOptimizedClustering` and `TargetModeClustering` cluster a matrix and know no
lengths, so they keep distances (defaults 0.01 / 0.02). `tests/test_default_thresholds.py`
covers all of this. The README section "Default thresholds" has the evidence. For development:

- **The thresholds and the homopolymer setting are a pair.** 0.005 was right at hp=1; at hp=6
  close pairs are about 2 mismatches farther apart, and 0.005 split species (17 ITS test groups,
  local gap: 127 supertree clades split by 0.7.2, 224 at hp=6 with 0.005, 75 with 0.01). Any
  change to alignment or scoring that moves distances needs the thresholds measured again.
- **The working range is 5 to 8 mismatches of min_split**, with max_lump from 12 mismatches up
  making little difference on those 17 groups (on the family sweep below, 16 was worse than 12). 0.01 is 5 to 7 mismatches at median lengths of 500 to 800 bp. The
  ceiling is real: on the kat/oly fixture the two species merge at min_split 9 mismatches with
  the default pairwise distances (10 with SPOA ones). Agreement with names (ARI) on large test groups keeps
  rising up to 10, so do not tune on ARI alone.
- **Comparison differs by mode** for a fraction: full mode fast-merges strictly below
  `min_split`, target mode at or below it, and a fraction lands on different counts at nearby
  lengths. That is why every command now takes counts. 0.01 and a count of 6 gave the same
  results on the test data (differences inside their intervals).
- **gaphack-refine's min-split is 5 mismatches (4 before 0.9.0)**, below the core tools' 6: it
  was tuned with its fallback cut at 8 and the merge of gapless clusters, which the core tools do
  not have. See "gaphack-refine Under the Rules of 0.9.0" above for the move from 4.
- **Pairwise distances are the default of every tool since 2026-11-29** (`--distance affine`;
  `--distance spoa` for the earlier way). The thresholds above were chosen with SPOA distances
  and kept: with the real command at 6 / 12 mismatches, the 17 groups split 42 clades with
  pairwise distances against 71 with SPOA (per-name F1 0.928 against 0.905); target mode on
  480 pages is level at percentile 95 (F1 0.899 both) and at 100 (0.906 against 0.902).
  The cost is about 2.3 ms per pair per core: a 100-hit page in `BlastAnalyzer` takes 3.5 s at
  the median and up to 14 s in one process, against 0.3 s with SPOA.
- **Held-out check (2026-11-29, Hymenogastraceae and Pezizales, scored once; development sets
  since).** Full mode on 7 groups: 58 clades split by 0.7.2, 55 with SPOA distances, 39 at the
  defaults (-19, interval -41 to 0); per-name F1 0.835 / 0.818 / 0.814. Pezizales repeats the
  development result (21 to 10 clades, names level); Hymenogastraceae does not (names 0.828 to
  0.791: the defaults merge close species that 0.7.2 kept apart, a median of 4 to 8 mismatches
  from each other; which change does it is not isolated). Target mode on 240 pages: 0.887
  against 0.882 and 0.888, level. So "better agreement with names than 0.7.2" holds on the
  development groups only. A change made because of these two regions needs a region that is
  still unscored to confirm it.
- **Family sweep (2026-11-30, release 0.8.0, 85 family and order sets, 188,750 sequences; README
  "Thresholds by Family").** Settings chosen on one half of each set and scored on the other.
  In gaphack-refine (20 settings), target mode (45) and full mode (10) the best single setting
  on the choosing halves is the default, and choosing per order or per set gains nothing on the
  other half (per set: -0.0020, -0.0040, -0.0024 in mean per-name F1). So no configuration
  indexed by taxon. Full mode responds most to min-split (0.865 at 2, 0.923 at 6 and 7, 0.905
  at 10); gaphack-refine least. Max-lump 16 is worse than 12 in every tool. Not adopted, inside
  the tie margin and unchecked on held-out data: min-split 5 with a larger fallback cut in
  gaphack-refine (min-split 5, cut 8, adopted in 0.9.0 after the new rules moved the optimum),
  min-split 7 in full mode. Three families were kept out of the sweep for such a check (scored
  once on 2026-12-17, see "Held-out Check of 0.9.0").
- **Input order no longer matters in `gaphack` (0.9.0).** `core.py` breaks ties between equally
  good merges by position, and lattice distances tie often: three input orders gave 42, 44 and 41
  clades split (SPOA: 64 to 78), and on the 97 sweep regions two shuffles changed the result on
  43. Given the sequences, `GapOptimizedClustering.cluster(..., sequences=)` clusters the rows in
  content order (`_cluster_by_content`), as gaphack-refine orders its choices (`content_ranks`);
  after it, no shuffle changed any region. Library calls with only a matrix keep its order.
- The kat/oly numbers in the previous section were measured at `min_split` 0.005. At 0.01 the
  shipped defaults score 0.896 against the header names on that fixture.

### Performance Considerations

#### Distance Provider Architecture
One definition of a pair's distance, `refine_distances.score_pair` (affine-gap pairwise
alignment with free end gaps, adjusted mismatches / the median length of the run), is the
default of all four commands. Three things go through it and must stay bit-identical
(`tests/test_pairwise_default.py`):

- `PairwiseDistanceStore` (`refine_distances.py`): gaphack-refine's sparse store, and the
  engine of `calculate_distance_matrix` (full-mode `gaphack`, gaphack-analyze). A process pool,
  or `in_process=True`
- `PairwiseDistanceProvider` (`distance_providers.py`): on demand, for target mode and
  `BlastAnalyzer`. In the calling process by default, keeping detailed results
  (`MSADistanceResult`); with `num_threads` it fetches whole rows from a store on worker
  processes (`gaphack --target`)
- Rows are the distinct upper-case sequences in sorted order, and a pair is aligned low row
  first: the best alignment is not always unique, so the orientation must not depend on input

Library calls default to no worker processes (`num_threads=0`): a pool needs a `__main__`
guard in the caller's script. The commands pass `--threads`. `BlastAnalyzer` never starts
processes.

`--distance spoa` selects the earlier providers (`distance_providers.py`):

**1. MSA-Cached Distance Provider** (`MSACachedDistanceProvider`)
- Creates SPOA multiple sequence alignment once for all sequences in scope
- Computes pairwise distances on-demand from the shared MSA
- Maintains cache (`_distance_cache`) of computed distances
- Uses median sequence length for distance normalization
- Raises `MSAAlignmentError` if SPOA fails

**2. Precomputed Distance Provider** (`PrecomputedDistanceProvider`)
- Wraps full precomputed distance matrices for classic gaphack usage
- No-op for `ensure_distances_computed()` since all distances exist
- Used by core algorithm and when full matrix is available

This architecture provides:
- Consistent distances within refinement scopes (all pairs share same MSA context)
- Efficient on-demand computation with caching
- Clean abstraction via `DistanceProvider` base class

#### Pair Scoring (`utils.py`)
Scoring aligned pairs is the dominant cost of refinement and analysis, so it has two layers:
- `compute_msa_distance_detailed()` counts adjusted mismatches with
  `adjusted_identity.score_alignment_metrics()` (no annotated display strings; public API since
  adjusted-identity 0.2.10, see `_get_mismatch_counter`), after a numpy column filter
  (`filter_msa_positions`)
- `pair_score_cache` (`PairScoreCache`) remembers `(overlap_len, mismatches)` per aligned pair of
  strings; the overlap rule and normalization are applied per call, never cached
  (`GAPHACK_PAIR_CACHE_SIZE`, default 200000 pairs, 0 disables)

Both must leave distances bit-identical; `tests/test_pair_scoring.py` checks each against
`adjusted_identity.score_alignment()`.

#### Distance Cache in Core Algorithm
The multiprocessing implementation uses a specialized `DistanceCache` class (`core.py`):
- Maintains persistent worker caches across parallel operations
- Uses offset-based coordinate mapping for efficient workload distribution
- Enables ~4x speedup with 8 cores (200→800 steps/second)
- Reduces initialization overhead by reusing worker state

## Refinement Implementation

### Iterative Refinement Architecture
**Purpose**: Optimize clustering quality through iterative neighborhood-based refinement

**Key Components**:
- `refine_clusters()` (`cluster_refinement.py`): Entry point: distances, refinement loop, final stages
- `iterative_refinement()`: Main refinement loop using proximity graph
- `apply_full_gaphack_to_scope_with_metadata()`: Runs full gapHACk on seed + neighborhood
- `build_refinement_scope()`: Builds seed cluster + neighbors within max_lump + context

**Refinement Process**:
1. Build proximity graph (BLAST/vsearch K-NN)
2. For each seed cluster (deterministic priority order):
   - Find nearby clusters within max_lump
   - Expand context beyond max_lump (gradient area)
   - Run full gapHACk on combined scope
   - Update clusters if changed (and if the acceptance rule keeps the result)
3. Iterate until an iteration changes nothing (see Convergence Criteria)

**Convergence Criteria**:
- An iteration that changes nothing (AMI = 1.0), with every seed's own scope examined on those
  clusters. An ordinary iteration skips a seed when another scope already holds one of its
  clusters, so after an unchanged iteration that skipped seeds, one **confirming iteration**
  examines exactly those seeds, holding none back (overlapping results are sorted out when they
  are applied: `execute_refinement_operations(independent=True)`). If it changes something,
  ordinary iterations resume. Only with an acceptance rule: under `--accept all` (and
  `RefinementConfig.previous_algorithm()`) the first unchanged iteration ends the run as before, because a change found
  while confirming would restart the cycling (small set: 3 iterations before, the limit of 20
  with confirmation)
- Maximum iterations reached (default 100; 10 in the library with `accept="all"`, where a run
  may never settle): reported as `iteration_limit`,
  also when only the confirming iteration is missing. The limit is a safety net, not a setting to
  tune: a run stopped by it is not near its settled result (Cortinariaceae at iteration 20 had
  strong ARI 0.880, settled at iteration 26 with 0.832). The fidelity sets need 5 to 45 iterations

**Refinement Configuration** (`cluster_refinement.py::RefinementConfig`). Since 2026-11-29 its
defaults, and those of `refine_clusters`, are the command's (the command still passes every
field itself, so changing a default here does not change the command: change both, and
`tests/test_cli_usability.py::TestRefineLibraryFollowsTheCommand` checks they agree).
`RefinementConfig.previous_algorithm()` is the 0.7.x configuration, the default until then.
- `max_full_gaphack_size` (1000): Maximum sequences for full gapHACk refinement
- `close_threshold`: Distance threshold for finding nearby clusters
- `max_iterations` (100, or 10 when `accept` is "all"): Maximum refinement iterations
- `k_neighbors` (20): K-NN graph parameter
- `search_method` ("vsearch"): vsearch or BLAST for proximity graph
- `num_threads` (None: every core): workers for the alignments and threads for the searches;
  passed to the store, the cluster graph and partial placement. Results must not depend on it
- `random_seed`: ignored; the seed order is fixed (`--random-seed` is deprecated and has no effect)

**Defaults since 0.8.0** (command and library):
- `refine_distances.py`: context-free affine pairwise distances in a sparse store, with near
  lists from a vsearch self-search (radius = max_lump + placement margin, no per-query hit
  limit: a limit truncates the lists in dense species). Keep this path independent of input
  order, header names and cluster ids: every ordering choice (scope rows, numbering of new
  clusters, seed and neighbour ties, final stages) goes through `content_ranks` /
  `cluster_ranks` in `cluster_refinement.py` or `PairwiseDistanceStore.rank`
- The saved distance cache (`--distance-cache`) is trusted only for the same sequences,
  settings, `DISTANCE_VERSION` and `scorer_versions()` (adjusted-identity and Biopython). Its
  near lists are reused only under the same `NEAR_VERSION` and `near_search_versions()`
  (vsearch and edlib, which choose the candidate pairs); otherwise they are rebuilt from the
  saved distances. Bump
  `DISTANCE_VERSION` with any change to alignment or scoring in `refine_distances.py`: a cache
  written by development code under the same number loads silently, and that has already
  contaminated baselines once (about 0.4% of distances off by 1-3 mismatches)
- `PairwiseDistanceStore.save` writes a temporary file named for the process and replaces the
  cache with it, so runs that share a cache folder do not collide (with one fixed temporary
  name, runs on the same input failed with `FileNotFoundError`, once after refinement had
  finished: fixed in 0.9.0). The last to finish wins, which is safe because only the same
  fingerprint gives the same name. The commands save through `save_or_warn`: a cache that
  cannot be written is a warning, never the end of a run
- `refine_acceptance.py`: `hybrid:3` accepts everything for 3 iterations, then only strict
  improvements of the whole-set local gap, which is what makes refinement terminate
- `cluster_refinement.py::apply_full_gaphack_to_scope_with_metadata`: **fallback cut**. When a
  scope's best global gap is not positive, gapHACk's own choice (the least negative gap) is in
  practice a cut at min_split, which shatters wide species. The scope is clustered again as a
  plain cut at `fallback_cut` mismatches (default 8), by a second clustering with min_split
  = max_lump = the cut, unless it merged into one cluster. On by default
  (`--no-fallback-cut`, `RefinementConfig(fallback_cut=False)`). `core.py` and the other tools
  are not involved
- `refine_nogap.py`: **merge after the cut, and two output levels**. A fixed cut cannot suit
  every lineage (on the fidelity sets Mycenaceae wanted 12 mismatches and Cortinariaceae 8), and
  ITS distances do not tell one wide species from a group of close ones. So after the fallback
  cut, `merge_without_gap` joins the scope's clusters that no barcode gap separates (P5 between
  minus the larger P95 width under one mismatch, P95 linkage within max_lump; worst gap first,
  ties in row order). The clusters are these merged groups; `cluster_pieces` cuts each finished
  cluster alone at the fallback cut for the second level (`cluster_pieces.tsv`), and
  `describe_clusters` gives width, nearest cluster and gap (`cluster_summary.tsv`). Neither
  level is right for every family: score both (the harness's `score_levels.py`).
  On by default whenever the cut is (`--no-fallback-merge`,
  `RefinementConfig(fallback_merge=False)`)
- `gap_histogram.py::HistogramGapClustering` clusters every scope. It is `GapOptimizedClustering`
  with the global gap read from counts of each distinct distance instead of sorted lists of all
  distances: the same merges and the same result, without the steep cost of a large scope (300
  sequences: 0.06 s instead of 150 s). It overrides four steps of `GapOptimizedClustering.cluster()`
  (`_find_next_merge_candidate`, `_perform_cluster_merge`, `_make_gap_calculator`,
  `_find_best_gap_merge`), so a change to that loop or to the percentile arithmetic in `core.py`
  must keep the two in step; `tests/test_gap_histogram.py` compares them. Runs it cannot describe
  (local gap, asymmetric or non-float64 matrix, infinite distances, more than 4,096 distinct
  values) go through the parent class unchanged. `gaphack` uses it too, so its
  `--gap-method global` runs in one process whatever `--threads` says; the local gap still
  builds sorted lists
- `refine_final.py`: gap-checked split pass, then singleton placement
- `refine_partials.py`: opt-in set-aside and placement of partial sequences
- `--search-method vsearch` builds the proximity graph
- `--max-scope-size` defaults to 1000 (`RefinementConfig.max_full_gaphack_size`). At 300
  a species with more sequences could never share one scope, and results depended on the limit;
  from 750 up they did not. `--split-max-size` (300) keeps the split pass, which uses the slow
  local gap, from following it
- `refine_thresholds.py`: **CLI thresholds are whole numbers of mismatches** (min-split 5, 4 before 0.9.0,
  max-lump 12, close = max-lump, placement margin 4, fallback cut 8). Store distances are mismatches / median
  length, so a fractional threshold lands on different counts at nearby lengths. On the fidelity
  sets, one mismatch of min-split moves results more than any other setting. Defaults apply at
  median 500-699 bp and scale with length elsewhere; explicit counts never scale. Partial
  placement stays proportional because its distances are per pair overlap. `refine_clusters`
  takes `thresholds` (default `MismatchThresholds()`); fractions are accepted only without the
  fallback cut, as in `RefinementConfig.previous_algorithm()` (`min_split` is then rounded by
  `fast_merge_threshold` when the distances are the pairwise ones)

### Invariants of the Refinement Loop
Each of these was broken once without any error, so each now has a check or a test
(`tests/test_refine_no_loss.py`, `tests/test_two_pass_refinement.py`):

- **Every input sequence is in the result.** `refine_clusters` compares the input headers with
  the final clusters and raises if any is missing. A loss is otherwise silent: what remains is
  still a valid partition, and the conflict check passes.
- **A new cluster never takes the id of a live one.** New ids come from one `ClusterIDGenerator`,
  which `refine_clusters` and `iterative_refinement` first move past every id in the input
  (`reserve`). Clusters read from a checkpoint or from `--preserve-ids` output carry ids from an
  earlier run; numbering from 1 again replaced live clusters (45 of 4,610 sequences lost on a
  resumed run). `execute_refinement_operations` raises rather than overwrite.
- **A result is a change only if the core clusters change.** A scope holds core clusters and,
  when close is above max_lump, context clusters that never move. A result that only regroups
  context is not applied: applying it reissued the core's ids, and the loop tracks seeds by id.
- **Clusters that share a sequence always count as a change.** They are not a partition, so
  `compute_ami_for_refinement` compares them with the output as sets of clusters, not by labels
  (a shared sequence would take the label of whichever cluster a set happened to yield last).
- **`unassigned.fasta` passes through.** Its records take no part in refinement; the command
  reads their sequences separately (`load_unassigned_sequences`) and writes them back.

Checkpoints are `<output>/<timestamp>_iterNNN/` (clusters plus `state.json`), written every
iteration by the command (`--checkpoint-frequency`, library default 0). A run resumes when its
input folder holds a `state.json`; the final folder does not, so it starts a new run.

### Result Tracking and Reproducibility
The `ProcessingStageInfo` dataclass (`refinement_types.py`) provides comprehensive tracking:

**Stage Information**:
- `stage_name`: Name of the processing stage (e.g., "Iterative Refinement")
- `clusters_before`: Cluster state before stage
- `clusters_after`: Cluster state after stage
- `components_processed`: Details about each component refined
- `summary_stats`: Aggregate statistics (counts, changes, timing, iterations, convergence)

**Cluster ID Management** (`refinement_types.py::ClusterIDGenerator`):
- Generates globally unique cluster IDs with stage suffixes
- Format: `cluster_{NNNNN}{SUFFIX}` where SUFFIX is I (initial) or R1/R2/R3... (refinement iterations)
- Helper functions: `format_cluster_id()`, `parse_cluster_id()`, `get_next_cluster_number()`

### Cluster Graph Infrastructure
**Purpose**: Efficient proximity queries for finding nearby clusters during refinement (`cluster_graph.py`)

**ClusterGraph Implementation**:
- **BLAST-based K-NN graph**: Uses BLAST to find K nearest neighbors for each cluster medoid
- **Complexity**: O(K) rather than O(C) for proximity queries (C = total clusters)
- **Medoid caching**: Computes and caches cluster medoids (sequence with minimum total distance to others)
- **Dynamic updates**: Graph can be updated as clusters merge or split during refinement

**Key Parameters**:
- `k_neighbors` (default: 20): Number of nearest neighbors to maintain per cluster
- `blast_evalue` (default: 1e-5): BLAST e-value threshold
- `blast_identity` (default: 90.0): Minimum BLAST identity percentage

**Usage in Post-Processing**:
- Finds clusters within distance threshold for close cluster refinement
- Enables efficient "expand context" operations by quickly finding nearby clusters
- Scalable to 100K+ sequences with thousands of clusters

## Testing Infrastructure

### Test Suite
`pytest` runs about 1,040 tests in two to four minutes. Most are unit tests on small constructed
inputs; about 20 carry `@pytest.mark.integration` and run a command or the refinement loop on
a Russula subset. The suite needs SPOA, vsearch and BLAST+ on the PATH (tests that need a
missing program are skipped or fail, depending on the test).

**Markers** (declared in `pyproject.toml`):
- `integration`, `slow`: in use
- `quality`: one test, skipped (it was never given its ground-truth scoring)
- `performance`, `memory`, `scalability`: declared, no test carries them

The modules that used them (`test_phase4_integration.py`, `test_phase4_quality.py`) were removed
in October 2025 together with gaphack-decompose. The two documents that described that suite
(`tests/PHASE4_SUMMARY.md`, `tests/BASELINE_UPDATE.md`) were removed in 0.8.0; git history has them.

### Real Biological Validation
**Russula Dataset**: 1,429 fungal ITS sequences with 143 ground truth groups
- Power-law size distribution (largest group: 105 sequences)
- Taxonomic and geographic annotations for coherence analysis
- Located in: `examples/data/Russula_INxx.fasta`

**Test Subsets** (for faster iteration):
- `tests/test_data/russula_diverse_50.fasta` (50 sequences)
- `tests/test_data/russula_diverse_100.fasta` (100 sequences)
- `tests/test_data/russula_diverse_200.fasta` (200 sequences)
- `tests/test_data/russula_diverse_300.fasta` (300 sequences)
- `tests/test_data/russula_diverse_500.fasta` (500 sequences)
- `tests/test_data/russula_300.fasta` (300 sequences, older subset)

### Performance Baselines
No test checks run time or memory. The limits once listed here (100 sequences under 60 s, 500
under 10 minutes, the full Russula file under 4 GB) came from the removed phase-4 tests and
are far above current run times: `gaphack --gap-method global` on 500 sequences takes about
8 s, most of it the alignment. Measure before and after a change instead (the CHANGELOG
entries for 0.8.0 show the form).

### Quality Metrics
No test checks agreement with names either. The figures once listed here (ARI 0.948,
homogeneity 0.972, completeness 0.969 on the 300-sequence Russula subset) were measured on an
early version, at the old homopolymer setting and thresholds, and nothing enforces them now.
Current quality evidence:
- **gaphack-refine**: the fidelity harness (outside this repository, see Testing in the
  Quick Reference) scores a run against a
  supertree of the same sequences (well-supported clades cut) and against curated names
  (ARI, per-name F1), with bootstrap intervals; `score_levels.py` scores both output levels
- **gaphack and gaphack-blast**: the measurements behind the default thresholds (section
  "Default Thresholds of the Core Tools" above, and "Default thresholds" in the README)
- **The Russula files carry some records on the reverse strand** (21 of 1,429 in
  `examples/data/Russula_INxx.fasta`, 6 of 500 in `russula_diverse_500.fasta`, 2 of 50 in
  `russula_diverse_50.fasta`, by pyitsx). On the 50-sequence file the two form a cluster of
  their own unless `--organism F` is given, so agreement with header names on these files is
  probably capped below 1 in every comparison. Not measured on the larger files

### Testing Best Practices
- Gap-based greedy with gap heuristic is functionally equivalent to beam search with beam_width=1
- Current approach finds optimal gap within the greedy search path (not globally optimal)
- Runs to completion rather than early termination, ensuring full exploration of valid merge space
- N+N pruning effectiveness can be tested by comparing gaps with different context ratios
- Context expansion effectiveness validated by tracking gap improvement across iterations

## Future Work and Experimental Features

### Incremental Clustering (Not Implemented)
Adding new sequences to an existing clustering without refining all of it. Nothing in the code
supports this yet: the `incremental_search_distance` and `max_closest_clusters` parameters
that earlier notes described do not exist in `RefinementConfig`.

**Use Case**: Online clustering where sequences arrive over time

**Design Considerations**:
- New sequences can be assigned to existing clusters via proximity search
- Only nearby clusters need reconsideration (O(K) via ClusterGraph)
- Maintains global clustering quality while processing incrementally
- Would require additional logic for determining when full refinement is needed

### gaphack-blast: Alternative Groupings (`alt_gaps`, Since 0.9.0)
Proposed 2026-12-15 after a user-reported BLAST page, built 2026-12-16. A single answer hides the
alternative: on that page one specimen lies about 13 mismatches from a tight group of 41, with the
next group about 37 away. Target mode keeps the widest gap (the specimen alone 2.05%, with the 41
3.48%), so it lumps whenever max-lump admits the first of the 41 (0.7.x did; 0.8.0 splits only
because 13 is past max-lump 12), while a phylogenetic placement puts the query as sister to the 41
at four times the group's diameter. Distances alone do not decide it.

**What is listed** (`target_clustering.prominent_peaks`, `TargetModeClustering(alternative_min_gap,
alternatives_max_lump)`, `info['alternatives']`; gaphack-blast's `AltGap`, JSON `alt_gaps`): the
configurations along the growth path nest by construction, and each has a gap. An alternative is a
peak of the gap among the candidates (no merge within min_split right after it): a gap of at least
1 mismatch (the refine bar), at least the previous candidate's and more than the next one's (a
plateau's last), rising at least 1 mismatch above the lowest gap between it and the nearest higher
gap on either side; the chosen configuration is left out. Nearest the query first, each marked
`inside` or `around` the query cluster. By default only within max-lump;
`--alt-gaps-max-lump-mismatches N` (gaphack-blast, `gaphack --target`) grows past max-lump to N
for alternatives only (`beyond_max_lump`), and the choice never goes past max-lump.

**Measured** (2026-12-16, fidelity harness, outside this repository; 5,700 pages, P95): viable
candidates alone (gap of 1 mismatch or more) give 3 or more on a quarter of pages, mostly the
shoulders of one peak; peaks with prominence leave 0 to 2 almost everywhere. Alternatives within
max-lump: none on 92% of pages, one on 7.6%, two on 0.7%, more on 2 pages. Where the nearest peak
differs from the chosen one it is smaller (median 14 against 22) and better against names on 22-35%
of those pages, worse on 40-46% (supertree agreement favours the chosen); taking it instead would
leave mean per-name F1 level (-0.0031 [-0.0067, +0.0002] / +0.0002), so the widest gap stays the
answer. A grouping beyond max-lump turns up on 25-31% of pages and beats the chosen one against
names on about one in eight of them, so it is opt-in. The library reproduces the measured peaks
on 5,699 of 5,700 pages; the other was a tie between equal gaps that rounding decided, which led
to the tie tolerance below. The case above shows its group of 41 only with `--alt-gaps-max-lump-mismatches` of 13+.

**Related**: `--nearest-cluster` shows the neighbouring group when the query is split; an `around`
alternative shows the larger grouping when there is a gap around it. Single sequences: see "Single
Sequences and Record Count" under Technical Debt.

### Algorithm Research Opportunities

**Beam Search Re-exploration**:
- Current greedy approach finds optimal gap within its path (not globally optimal)
- Beam search implementation exists in git history
- Could provide ~10% better gaps with beam width 10
- Trade-off: 2-3x slower but explores multiple paths
- Consider if: dataset has complex taxonomy requiring better solution quality

**Alternative Heuristics**:
- Current: gap-based heuristic (maximize barcode gap at each step)
- Alternative 1: Mixed heuristic (distance + gap weighted combination)
- Alternative 2: Lookahead heuristic (consider next N merges before deciding)
- Alternative 3: Hierarchical heuristic (optimize different percentiles at different levels)

**Refinement Scope Optimization**:
- Current: Fixed thresholds for scope expansion
- Alternative: Adaptive thresholds based on cluster density
- Could reduce over-refinement in sparse regions
- Could increase refinement in dense regions (subspecies complexes)

### Known Limitations and Improvement Opportunities

**Current Constraints**:
1. **Split pass size limit**: the split pass re-clusters clusters of up to 300 sequences with
   the local gap, which still builds sorted distance lists (minutes and gigabytes for one
   300-sequence cluster). Larger clusters are not checked
   - The count technique of `gap_histogram.py` would work for the local gap too
   - Scope size is no longer the limit: scopes use the global gap from distance counts

2. **Fixed K for K-NN graph**: Currently k=20 for all datasets
   - Dense datasets might benefit from higher K
   - Sparse datasets might benefit from lower K
   - Could adapt K based on dataset characteristics


### Performance Optimization Opportunities

**Potential Improvements**:
1. **Proximity graph per iteration**: every refinement iteration searches all cluster
   medoids again (BLAST or vsearch, up to 8 threads)
   - Reusing the previous graph where no cluster changed might shorten late iterations,
     when few clusters change. Not measured

2. **Incremental medoid updates**: Done - `iterative_refinement` passes one
   `medoid_computation_cache` to every `ClusterGraph` it builds, so only clusters
   whose membership changed are realigned

3. **Approximate nearest neighbor search**: Currently exact BLAST K-NN
   - LSH or other ANN methods could speed up very large datasets
   - Trade-off: approximation vs. speed

4. **GPU acceleration**: Distance calculations are embarrassingly parallel
   - Could offload to GPU for 10-100x speedup on large matrices
   - Useful for datasets with 10K+ sequences in single refinement scope