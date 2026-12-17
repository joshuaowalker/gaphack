# BLAST Analysis Integration Guide

## Overview

`gaphack-blast` analyzes BLAST search results to identify **conspecific sequences** - sequences that belong to the same species as your query. It uses gap-optimized clustering to find a natural boundary between "same species" and "different species" hits.

> **Terminology note**: Terms like "species" and "conspecific" are used as shorthand throughout this document. In practice, gaphack operates on sequence clusters (OTUs - Operational Taxonomic Units), not formal species definitions. The barcode gap approach identifies natural clusters in sequence space, which often correspond to species boundaries but may represent finer or coarser taxonomic units depending on the marker and organism group.

**Primary use case**: You have a query sequence and ~100 BLAST hits. Which hits are truly the same species as your query?

## Quick Start

```bash
# Basic usage - query is first sequence in FASTA
cat query.fa blast_hits.fa | gaphack-blast > results.json

# From file
gaphack-blast combined_sequences.fasta -o results.json

# Human-readable output
gaphack-blast sequences.fasta --format text
```

## Input Format

**FASTA format, query sequence first.** The first sequence is treated as the query; all others are candidate hits to classify.

```fasta
>Query_sequence
ATCGATCG...
>Hit_1_from_BLAST
ATCGATCG...
>Hit_2_from_BLAST
ATCGATCC...
```

**Typical workflow**:
1. Run BLAST search with your query
2. Download top N hits as FASTA
3. Prepend your query sequence
4. Pipe to `gaphack-blast`

## Output Formats

### JSON (default)

```bash
gaphack-blast input.fasta --format json
```

```json
{
  "query": {
    "id": "Query_7113999",
    "length": 650
  },
  "summary": {
    "total_sequences": 101,
    "query_cluster_size": 14,
    "barcode_gap_found": true,
    "gap_size_percent": 0.82,
    "medoid_id": "ON561472",
    "medoid_index": 3,
    "intra_cluster_identity": {
      "min": 98.50,
      "p5": 98.80,
      "median": 99.20,
      "p95": 99.70,
      "max": 100.00
    },
    "nearest_non_member_identity": 97.68
  },
  "sequences": [
    {
      "index": 0,
      "id": "Query_7113999",
      "in_query_cluster": true,
      "identity_to_query": 100.0,
      "identity_to_query_normalized": 100.0,
      "identity_to_medoid_normalized": 99.85,
      "identity_to_nearest_non_member_normalized": 97.52
    }
  ],
  "diagnostics": {
    "method": "gap-optimized-target-clustering",
    "min_split": 0.00923,
    "max_lump": 0.01846,
    "min_split_mismatches": 6,
    "max_lump_mismatches": 12,
    "presumed_width": 0.00462,
    "presumed_width_mismatches": 3.0,
    "alt_gaps_max_lump_mismatches": null,
    "target_percentile": 95,
    "normalization_length": 650,
    "distance_method": "affine",
    "identity_metric": "MycoBLAST-adjusted (homopolymer-normalized, indel-normalized)",
    "warnings": [],
    "histograms": {
      "intra_cluster": {
        "bin_width_percent": 0.5,
        "bin_starts": [98.5, 99.0, 99.5, 100.0],
        "counts": [2, 15, 42, 12],
        "frequencies": [0.0282, 0.2113, 0.5915, 0.1690]
      },
      "inter_cluster": {
        "bin_width_percent": 0.5,
        "bin_starts": [92.0, 92.5, 93.0, 94.5, 95.0, 97.5],
        "counts": [3, 8, 2, 1, 5, 1],
        "frequencies": [0.15, 0.4, 0.1, 0.05, 0.25, 0.05]
      }
    }
  },
  "alt_gaps": []
}
```

`alt_gaps` is a top-level list next to `summary`, `sequences` and `diagnostics`, always present
and usually empty (see [Alternative Groupings](#alternative-groupings-alt_gaps)).

### TSV

```bash
gaphack-blast input.fasta --format tsv
```

Tab-separated, one row per sequence. Suitable for spreadsheets or pandas.

### Text

```bash
gaphack-blast input.fasta --format text
```

Human-readable report for debugging.

## Field Reference

### Summary Fields

| Field | Type | Description |
|-------|------|-------------|
| `total_sequences` | int | Total input sequences including query |
| `query_cluster_size` | int | Sequences classified as conspecific (including query) |
| `barcode_gap_found` | bool | Whether a clear species boundary was detected: the query cluster was chosen by a barcode gap, and `gap_size_percent` is positive (see below) |
| `gap_size_percent` | float or null | Gap magnitude in percentage points (see below); `null` when it cannot be measured |
| `medoid_id` | string or null | ID of the most representative sequence in query cluster (null only for an empty input) |
| `medoid_index` | int or null | 0-based index of the medoid, likewise |
| `intra_cluster_identity` | object | Distribution (min, p5, median, p95, max) of the members' identities **to the query**; every value is null for a query alone |
| `nearest_non_member_identity` | float or null | Highest identity of any non-member to query; null when no hit lies outside the query cluster |

### Per-Sequence Fields

| Field | Type | Description |
|-------|------|-------------|
| `index` | int | 0-based position in input (0 = query) |
| `id` | string | FASTA header/ID |
| `in_query_cluster` | bool | **Primary result**: Is this sequence conspecific? |
| `identity_to_query` | float or null | Pairwise identity % to query (comparable to BLAST); null when the pair has no usable overlap |
| `identity_to_query_normalized` | float or null | Normalized identity % (used by clustering algorithm), likewise |
| `identity_to_medoid_normalized` | float or null | Identity % to the cluster medoid, likewise |
| `identity_to_nearest_non_member_normalized` | float or null | For members only: identity % to nearest non-member; null for non-members and when no hit lies outside |

### Diagnostic Fields

| Field | Type | Description |
|-------|------|-------------|
| `method` | string | Always "gap-optimized-target-clustering" |
| `min_split` | float | Distance up to which sequences always merge: `min_split_mismatches` divided by `normalization_length`, or the fraction given |
| `max_lump` | float | Distance above which sequences never merge, likewise |
| `min_split_mismatches` | int or null | The min-split threshold in whole mismatches; null when thresholds were given as fractions |
| `max_lump_mismatches` | int or null | The max-lump threshold in whole mismatches, likewise |
| `presumed_width_mismatches` | float or null | The width presumed for a query cluster too tight to show its own (a query alone, or near-identical records), in mismatches; no query cluster is taken as narrower. Null in a result that analyzed nothing |
| `presumed_width` | float or null | The same as a fraction of `normalization_length` |
| `alt_gaps_max_lump_mismatches` | int or null | How far alternatives were looked for (`--alt-gaps-max-lump-mismatches`); null: within max-lump only |
| `target_percentile` | int | Linkage/gap percentile used to grow the cluster(s) |
| `normalization_length` | int | Median sequence length used for normalization |
| `distance_method` | string | How pairs were aligned: `affine` (each pair on its own, the default) or `spoa` (one alignment of all sequences) |
| `identity_metric` | string | Description of identity calculation method |
| `warnings` | array | Any issues encountered during analysis |
| `histograms` | object | Identity distribution histograms (see below); each is null when there is nothing to bin |

### Histogram Fields

The `histograms` object contains pre-binned identity distributions for visualization:

| Field | Type | Description |
|-------|------|-------------|
| `intra_cluster` | object | Distribution of identities within query cluster |
| `inter_cluster` | object | Distribution of identities from cluster members to non-members |
| `nearest_cluster_intra` | object | With `--nearest-cluster`: identities of all pairs within the nearest cluster |
| `between_clusters` | object | With `--nearest-cluster`: identities of every query-cluster member to every nearest-cluster member |

Each histogram object contains:

| Field | Type | Description |
|-------|------|-------------|
| `bin_width_percent` | float | Width of each bin in identity percentage points (0.5%) |
| `bin_starts` | array | Starting identity % for each non-empty bin |
| `counts` | array | Raw count of values in each bin |
| `frequencies` | array | Normalized frequencies (sum to 1.0) |

**Note**: Empty bins are omitted from the output for compactness.

### Nearest Cluster Fields (`--nearest-cluster`)

These appear only when the nearest cluster is requested, so the default output is
unchanged. When requested, `nearest_cluster` is `null` if no nearest cluster could be
formed (every sequence is in the query cluster, or no outside sequence has usable
distances to it; a warning says which), and each sequence gets `in_nearest_cluster`
(`null` when there is no nearest cluster). TSV output gains a trailing
`in_nearest_cluster` column and text output a "Nearest Cluster" section.

How it is formed: the **seed** is the sequence outside the query cluster with the
smallest linkage distance to it (the `target_percentile` of its distances to the
members, the same measure target mode uses to choose its next merge; earliest input
position wins ties). The nearest cluster is then grown from the seed by target mode over
the sequences outside the query cluster, with the same thresholds and the same
alignment and distances. Sequences in neither cluster are the "other" sequences.

| Field | Type | Description |
|-------|------|-------------|
| `seed_id`, `seed_index` | string, int | The closest sequence outside the query cluster |
| `seed_linkage_identity` | float | Identity % of the seed to the query cluster (linkage) |
| `size` | int | Sequences in the nearest cluster |
| `medoid_id`, `medoid_index` | string, int | Medoid of the nearest cluster |
| `pairwise_identity` | object | Identities of all pairs within the nearest cluster |
| `comparison.query_cluster_pairwise_identity` | object | Identities of all pairs within the query cluster |
| `comparison.between_clusters_identity` | object | Identities of every query-cluster member to every nearest-cluster member |
| `comparison.gaps` | object | Barcode gap at `p90`, `p95` and `p100` (below) |

Each identity distribution has `count`, `min`, `p5`, `p10`, `p25`, `median`, `p75`,
`p90`, `p95`, `max` and `mean` (identity %, normalized; `null` when there are no pairs).

Each gap entry has `intra_lower_identity`, `inter_upper_identity`, `gap_size_percent`
and `gap_exists`, or is `null` when there are no pairs between the clusters. The query
cluster's side is taken as no higher than 100% less the presumed width, and a query alone in
its cluster as exactly that (before 0.8.1 its gaps were `null`).
At percentile P the query cluster's within-cluster identities are cut at their
(100−P)th percentile and the between-cluster identities at their Pth percentile, so
`p100` compares the lowest identity within the query cluster with the highest identity
between the clusters. `gap_size_percent` is signed: negative means the distributions
overlap at that percentile. Percentiles interpolate linearly (numpy's default).

This is a different measure from the summary `gap_size_percent`, which compares the
members' and non-members' identities **to the query**.

### Alternative Groupings (`alt_gaps`)

`alt_gaps` (a top-level list of the JSON result; a section of the text output when it is not
empty) lists the other groupings of the query that a barcode gap marks out, nearest the
query first; on most pages it is empty. The query's cluster grows one hit at a time, closest
first, and every size along the way is scored by its gap (all pairs within against all pairs
across, at the target percentile). The query cluster is the size with the widest gap; an
alternative is another peak of that gap:
- its gap is at least one mismatch, and at least that of the size before and more than that of
  the size after (a single group's members joining one by one raise the gap until the last
  joins, so the sizes around a peak repeat the same boundary);
- it rises at least one mismatch above the lowest gap between it and the nearest wider gap on
  either side;
- it leaves no hit within min-split outside (the rule the query cluster follows).

The sizes nest, so an alternative lies inside the query cluster (a tighter grouping, often the
query's own specimen) or around it (a wider one).

| Field | Type | Description |
|-------|------|-------------|
| `size` | int | Sequences in the grouping, the query included |
| `relation` | string | `inside` or `around` the query cluster |
| `beyond_max_lump` | bool | Found only by looking past max-lump (`--alt-gaps-max-lump-mismatches`) |
| `gap_percent` | object | The gap in identity points at the target percentile (`p95` by default) and at `p100` |
| `lowest_identity_to_query` | float or null | Normalized identity % of the member farthest from the query |
| `member_indices` | array | 0-based input positions, sorted |

By default alternatives are looked for within max-lump only. `--alt-gaps-max-lump-mismatches N`
looks up to N mismatches (at least max-lump) and flags what it finds there; the query cluster
itself never goes beyond max-lump. On 5,700 test pages (85 family-level ITS sets) at P95,
`alt_gaps` within max-lump is empty on 92% of pages, holds one grouping on 7.6%, two on 0.7%,
and more on 2 pages. Where the nearest grouping differs from the query cluster it is smaller (a
median of 14 sequences against 22); against the names it is better on 22-35% of those pages and
worse on 40-46%, so the widest gap stays the query cluster and the nearest is shown beside it. A
grouping beyond max-lump turns up on 25-31% of pages; against the names it is better than the
query cluster on about one in eight of those and worse on three in five, so it is looked for
only on request.

## Understanding the Metrics

### Identity vs Distance

All metrics are reported as **identity percentages** (higher = more similar). Internally, the algorithm uses distances (`distance = 1 - identity/100`), but output uses identity for intuitive interpretation.

### Pairwise vs Normalized Identity

| Metric | Denominator | Use Case |
|--------|-------------|----------|
| `identity_to_query` | Pairwise overlap length | Comparable to BLAST percent identity |
| `identity_to_query_normalized` | Median sequence length | Used by clustering algorithm; consistent across comparisons |

**Why two metrics?** Pairwise identity varies with overlap length (short overlaps inflate identity). Normalized identity uses a fixed denominator (median length), making distances comparable across all sequence pairs in the analysis.

### The Barcode Gap

The **barcode gap** is the separation between intra-species and inter-species identity:

```
gap_size_percent = min(intra_cluster_identity.min, 100 - presumed width %) - nearest_non_member_identity
presumed width % = 100 * presumed_width_mismatches / normalization_length
```

(`intra_cluster_identity.min` is null for a query alone; the presumed width stands in for it.)

- **Positive gap**: Clear species boundary exists
- **Zero/negative gap**: No clear boundary; classification is uncertain
- **`barcode_gap_found`** is `true` only if `gap_size_percent` is positive and the query
  cluster was chosen by a barcode gap. The cluster is grown hit by hit, and each size is scored
  by the gap between all pairs within it and all pairs across, at the target percentile. When
  no size within max-lump has a positive gap, the cluster is chosen by default (the size with
  the least negative gap, or every hit within reach); the identities to the query can then
  still separate by chance, and `gap_size_percent` is positive while `barcode_gap_found` is
  `false`. The text output says so on the "Barcode gap found" line. (Before 0.8.1 only
  `gap_size_percent` decided.)
- **The presumed width**: the lowest identity within the query cluster counts as at most
  100% less `presumed_width_mismatches` (as a percentage of `normalization_length`), and a
  query alone in its cluster as exactly that, as if a second record of it lay that far away.
  So `gap_size_percent = min(intra_cluster_identity.min, 100 - presumed width) -
  nearest_non_member_identity`. (Before 0.8.1 a query alone used its identity to itself, 100%,
  and its gap was the whole distance to the nearest hit.)
- **`null`**: no hit lies outside the query cluster, so there is nothing to compare with.
  `barcode_gap_found` is then `false`.

Example:
- Intra-cluster min: 98.5% (most distant conspecific)
- Nearest non-member: 97.68% (closest non-conspecific)
- Gap: 98.5 - 97.68 = **0.82%**

### Histograms for Visualization

The `diagnostics.histograms` field provides pre-binned identity distributions for rendering barcode gap visualizations:

- **`intra_cluster`**: Pairwise identities among sequences within the query cluster (O(N²) comparisons)
- **`inter_cluster`**: Identities from each cluster member to the nearest non-member (O(N) comparisons)

**Bin structure**: Fixed 0.5% bin width. Each bin is defined by its starting identity percentage. Empty bins are omitted for compactness.

**Counts vs Frequencies**: Both raw counts and normalized frequencies are provided:
- Use **counts** when you need the actual number of comparisons
- Use **frequencies** when overlaying intra and inter distributions on the same chart (since they have different sample sizes: N² vs N)

**Visualization example**: Render both distributions as overlapping histograms with different colors. A clear barcode gap appears as separation between the two distributions.

```
Identity %    intra_cluster (blue)    inter_cluster (red)
100.0         ████████
99.5          ████████████████████
99.0          ██████
98.5          ██
98.0
97.5                                  █
...
93.0                                  ██
92.5                                  ████████████████
92.0                                  ██████
              ↑ cluster members       ↑ nearest non-members
```

### Medoid

The **medoid** is the sequence with minimum total distance to all other cluster members - the most "central" or representative sequence. Useful for:
- Selecting a representative sequence for downstream analysis
- Quality checking: if medoid is very different from query, the cluster may be problematic

### Cluster Membership Decision

A sequence is classified as `in_query_cluster: true` if:
1. The **95th percentile** of its distances to the cluster's members is within threshold
   (`--target-percentile P` takes the Pth percentile; 100 is the maximum, complete linkage,
   which was the default before 0.8.0)
2. Adding it doesn't destroy the barcode gap

The algorithm explores all possible merges up to `max_lump` and returns the configuration
with the best gap among those that leave no sequence within `min_split` of the cluster
outside it: sequences that close always join the cluster, even when leaving one out would
give a wider gap. (From 0.7.2 to 0.8.0 every configuration before the last merge within
`min_split` was excluded. With percentile linkage, the last members of a large
neighbouring group can fall within `min_split` of the grown cluster while far from the
query, so that rule could throw away a query cluster that left nothing close outside.)

## Algorithm Parameters

| Parameter | Default | CLI Flag | Effect |
|-----------|---------|----------|--------|
| `min_split_mismatches` | 6 on full ITS | `--min-split-mismatches` | Sequences up to this many mismatches from the cluster always join it |
| `max_lump_mismatches` | 12 on full ITS | `--max-lump-mismatches` | Sequences more than this many mismatches away never join it |
| `alt_gaps_max_lump_mismatches` | not set | `--alt-gaps-max-lump-mismatches` | Look for alternative groupings (`alt_gaps`) up to this many mismatches, beyond max-lump |
| `presumed_width_mismatches` | half of min-split (3 on full ITS) | `--presumed-width-mismatches` | No query cluster is taken as narrower: one record and a few near-identical ones are treated alike. Identical sequences are always counted once |
| `min_split`, `max_lump` | not set | `--min-split`, `--max-lump` | Deprecated: the same thresholds as fractions of the median length. If either is given both are fractions (the other at 0.01 or 0.02), and no count may be given |
| `target_percentile` | 95 | `--target-percentile` | Linkage/gap percentile, as in `gaphack --target`; 100 is complete linkage, the default before 0.8.0 |
| `find_nearest_cluster` | False | `--nearest-cluster` | Also form and report the nearest cluster |
| `distance_method` | `"affine"` | `--distance` | How pairs are aligned; see [Alignment and Speed](#alignment-and-speed) |

**Tuning guidance**:
- Decrease `min_split_mismatches` for more conservative clustering (fewer false positives)
- Increase `max_lump_mismatches` to consider more distant sequences as potential conspecifics

**The thresholds are whole numbers of mismatches** at the median length of the sequences
analyzed (`normalization_length`). The defaults, 6 and 12, are for full ITS (medians of 500 to
699 bp); at other median lengths they scale with the length, and counts given are used as
given. Releases before 0.8.0 took fractions of the median length (0.005 and 0.02), which mean
different counts at nearby lengths: 0.01 is 5 mismatches at 582 bp and 6 at 600.

**Why 6** (the earlier 0.005 is about 3): since 0.8.0 a length difference in a homopolymer run
shorter than 6 counts as a mismatch, which puts close sequences about 2 mismatches farther
apart on ITS. On 480 simulated result pages (240 queries with their 50 or 100 nearest
sequences), F1 of the query's cluster against the query's curated name was 0.882 in 0.7.2 at
`target_percentile=95` and 0.899 in 0.8.0 at its defaults. Those are the pages the defaults
were chosen on. On 240 pages from two families held out from that choice the two were level:
0.882 and 0.887 (0.888 for 0.7.2 at `target_percentile=100`). The README's "Default
thresholds" section has the details.

To keep the 0.7.x alignment, distances, thresholds and linkage, pass
`--distance spoa --hp-normalize-min-length 1 --min-split 0.005 --target-percentile 100`, or
`BlastAnalyzer(min_split=0.005, target_percentile=100, hp_normalize_min_length=1,
distance_method="spoa")`.

## Alignment and Speed

Since 0.8.0 every pair of sequences is aligned on its own (`distance_method="affine"`,
`--distance affine`): an affine-gap pairwise alignment with free end gaps. A pair's mismatches
then depend only on the two sequences, not on the other hits of the page or on their order,
and they are the same as in the other gapHACk tools. No external program is needed.

It is slower than the one SPOA alignment of the page that releases before 0.8.0 made. Only the
pairs the analysis needs are aligned, about half the pairs of a page, in the calling process.
On 480 simulated result pages, one core:

| Page | `affine` (default) | `spoa` |
|------|--------------------|--------|
| 50 hits | 1.5 s at the median, 2.6 s for 19 pages in 20, 3.8 s at most | 0.1 s |
| 100 hits | 3.5 s at the median, 10 s for 19 pages in 20, 14 s at most | 0.3 s, 0.6 s at most |

The clusters are about the same. At the default `target_percentile=95`, F1 against the query's
curated name was 0.899 with either (0.887 with either on 240 held-out pages), and the two gave
the same cluster on 409 of the 480 pages;
at 100 it was 0.906 against 0.902. So where response time matters more than agreement with the other tools,
`distance_method="spoa"` (`--distance spoa`) is a reasonable choice. It needs SPOA installed,
and its distances depend on the order of the hits.

Those pages had no two identical sequences. Identical sequences are aligned once, so a page of
BLAST hits with many identical records costs less than these figures.

## Integration Patterns

### Web Service Integration

```python
import subprocess
import json

def analyze_blast_results(query_fasta: str, hits_fasta: str) -> dict:
    """Analyze BLAST results and return structured classification."""
    combined = query_fasta + "\n" + hits_fasta

    result = subprocess.run(
        ["gaphack-blast", "--format", "json"],
        input=combined,
        capture_output=True,
        text=True,
        timeout=60  # Typical analysis takes <10s for 100 sequences
    )

    if result.returncode != 0:
        raise RuntimeError(f"gaphack-blast failed: {result.stderr}")

    return json.loads(result.stdout)
```

### In-Process (Python) Integration

Calling the analyzer directly avoids a subprocess and gives the unrounded values,
including every pairwise identity behind the nearest-cluster statistics:

```python
from gaphack.blast_analysis import BlastAnalyzer

analyzer = BlastAnalyzer(show_progress=False, find_nearest_cluster=True)
result = analyzer.analyze(sequences, headers)   # first sequence is the query

query_ids = [s.id for s in result.sequences if s.in_query_cluster]
nearest = result.nearest_cluster
if nearest is not None:
    nearest_ids = [headers[i] for i in nearest.member_indices]
    other_ids = [s.id for s in result.sequences
                 if not s.in_query_cluster and not s.in_nearest_cluster]
    p95 = nearest.gaps[95]                # PercentileGap or None
    between = nearest.between.values      # identity % of every between-cluster pair
    within = nearest.query_pairwise.values

payload = result.to_dict()                # the same JSON the CLI writes
```

### Extracting Conspecific Sequences

```python
def get_conspecific_ids(result: dict) -> list[str]:
    """Extract IDs of sequences in the query cluster."""
    return [
        seq["id"]
        for seq in result["sequences"]
        if seq["in_query_cluster"]
    ]
```

### Checking for Clear Species Boundary

```python
def has_clear_boundary(result: dict, min_gap: float = 0.5) -> bool:
    """Check if there's a clear barcode gap."""
    summary = result["summary"]
    return (
        summary["barcode_gap_found"] and
        summary["gap_size_percent"] is not None and
        summary["gap_size_percent"] >= min_gap
    )
```

### Rendering Barcode Gap Visualization

```python
def get_histogram_data(result: dict) -> tuple[dict, dict]:
    """Extract histogram data for visualization."""
    histograms = result["diagnostics"]["histograms"]
    return histograms["intra_cluster"], histograms["inter_cluster"]

def render_histogram_chart(result: dict):
    """Example: render overlapping histograms with matplotlib."""
    import matplotlib.pyplot as plt

    intra, inter = get_histogram_data(result)

    # Use frequencies for normalized comparison
    fig, ax = plt.subplots()

    # Intra-cluster (blue)
    ax.bar(intra["bin_starts"], intra["frequencies"],
           width=0.4, alpha=0.7, label="Intra-cluster", color="blue")

    # Inter-cluster (red)
    ax.bar(inter["bin_starts"], inter["frequencies"],
           width=0.4, alpha=0.7, label="Inter-cluster", color="red")

    ax.set_xlabel("Identity %")
    ax.set_ylabel("Frequency")
    ax.legend()

    # Mark the gap region (gap_size_percent below the lowest identity within the cluster, which
    # counts as at most 100% less the presumed width); null when no hit lies outside
    summary, diagnostics = result["summary"], result["diagnostics"]
    gap = summary["gap_size_percent"]
    if gap is not None and gap > 0:
        ceiling = 100 - 100 * diagnostics["presumed_width_mismatches"] / diagnostics["normalization_length"]
        lowest = summary["intra_cluster_identity"]["min"]
        gap_end = ceiling if lowest is None else min(lowest, ceiling)
        ax.axvspan(gap_end - gap, gap_end, alpha=0.2, color="green", label="Gap")

    return fig
```

### Handling Edge Cases

```python
def interpret_result(result: dict) -> str:
    """Generate human-readable interpretation."""
    summary = result["summary"]
    warnings = result["diagnostics"]["warnings"]

    issues = [w for w in warnings if w != "Query has no close matches"]
    if issues:
        return f"Analysis had issues: {'; '.join(issues)}"

    if summary["query_cluster_size"] == 1:
        if summary["barcode_gap_found"]:     # since 0.8.1 a query alone can be set apart by a gap
            return f"Query stands apart from every hit ({summary['gap_size_percent']:.1f}% barcode gap)"
        return "Query has no close matches in the database"

    if not summary["barcode_gap_found"]:
        return "No clear species boundary - all sequences may be conspecific or taxonomy is unclear"

    gap = summary["gap_size_percent"]
    n = summary["query_cluster_size"]
    return f"Found {n} conspecific sequences with {gap:.1f}% barcode gap"
```

## Concurrency

`gaphack-blast` is single-threaded by design. For web services, run multiple instances in parallel rather than parallelizing within a single call.

## Common Warnings

| Warning | Meaning | Action |
|---------|---------|--------|
| "Query has no close matches" | Query alone in its cluster: no hit within min-split | Check query quality; may be a novel species. `barcode_gap_found` says whether a barcode gap sets it apart (since 0.8.1 a query alone can be chosen by one) |
| "N sequences had insufficient overlap" | Short/divergent sequences | May need to filter input |
| "MSA alignment failed" | Only with `distance_method="spoa"`: SPOA couldn't align the sequences, or is not installed | Check for chimeras or non-homologous sequences |
| "No sequences outside the query cluster; no nearest cluster" | `--nearest-cluster` with every sequence in the query cluster | None needed |
| "No sequence outside the query cluster has usable distances to it; no nearest cluster" | `--nearest-cluster`, but every outside sequence lacks overlap with some member | May need to filter input |

### Exit Status

The `gaphack-blast` command exits 0 when it wrote a result, including a result with warnings,
and 1 when it could not: no sequences in the input, contradictory thresholds, or
`--distance spoa` without SPOA installed. In that last case it writes nothing and says so on
stderr (before 0.8.0, where SPOA was the only way, it exited 0 with the query alone in its
cluster and an "MSA alignment failed" warning). The default distances need no SPOA.

`BlastAnalyzer(distance_method="spoa").analyze()` called from Python does not check for SPOA.
An alignment that cannot be made, for whatever reason, gives a result with the "MSA alignment
failed" warning, and the warning names a missing SPOA. Check `diagnostics.warnings` before
using such a result. With the default distances there is no such failure.

## Comparison with BLAST Identity

`gaphack-blast` identity differs from raw BLAST percent identity:

| Aspect | BLAST | gaphack-blast |
|--------|-------|---------------|
| Alignment | Pairwise local | Pairwise global with free end gaps (or one SPOA multiple alignment with `--distance spoa`) |
| Gap handling | Affine gap penalty | Homopolymer normalization |
| Normalization | Alignment length | Median sequence length |

**Practical implication**: gaphack-blast identities are typically 0.5-2% lower than BLAST due to stricter gap handling. The clustering algorithm was trained on these adjusted identities.

## Logging

Logs go to stderr; output goes to stdout. Control verbosity:

```bash
# Quiet mode - only warnings/errors
gaphack-blast input.fasta -q > results.json

# Verbose mode - debug information
gaphack-blast input.fasta -v > results.json 2> debug.log
```
