# gapHACk Examples

This directory contains example datasets and results for testing and demonstrating the gapHACk clustering algorithm.

## Example Datasets

### collybia_nuda_test.fasta

A curated dataset of 91 ITS (Internal Transcribed Spacer) sequences from *Collybia nuda* (Wood Blewit) and related species, obtained from public iNaturalist observations.

**Dataset characteristics:**
- 91 sequences total
- Strong clustering structure with clear species boundaries
- Contains IUPAC ambiguous nucleotide codes (R, K, Y)
- Excellent test case for barcode gap optimization

**Expected results** (`gaphack` 0.9.0 at its defaults):
- 3 clusters, of 64, 20 and 3 records
- 4 singletons
- The best local gap is 1.29 (`best_config.gap_size` in the `--export-metrics` file): a score of
  the local gap, not a percentage. With `--gap-method global` the gap at P95 is 0.0097, about
  0.97% identity (3 clusters of 65, 20 and 3, and 3 singletons)
- The log counts distinct sequences first (91 records hold 52 distinct sequences, and identical
  sequences are clustered once), then records

## Running Examples

### Basic Usage

Run gapHACk on the example dataset using the default adjusted-identity alignment:

```bash
# Creates separate FASTA files for each cluster (default)
gaphack examples/data/collybia_nuda_test.fasta

# Or output to TSV format
gaphack examples/data/collybia_nuda_test.fasta --format tsv -o output.tsv
```

### With Detailed Metrics

Export detailed gap analysis metrics:

```bash
gaphack examples/data/collybia_nuda_test.fasta \
    -o results/clusters \
    --export-metrics metrics.json \
    --verbose
```

This will create:
- `results/clusters.cluster_001.fasta`
- `results/clusters.cluster_002.fasta`
- `results/clusters.cluster_003.fasta`
- `results/clusters.singletons.fasta`
- `metrics.json` with gap analysis

### Custom Parameters

Experiment with different clustering parameters:

```bash
# Other thresholds, in whole mismatches (the defaults are 6 and 12)
gaphack examples/data/collybia_nuda_test.fasta \
    --min-split-mismatches 3 \
    --max-lump-mismatches 18 \
    -o custom_clusters

# Target a different percentile for gap optimization (a setting of the global gap method)
gaphack examples/data/collybia_nuda_test.fasta \
    --gap-method global \
    --target-percentile 90 \
    -o p90_clusters

# Output as TSV for analysis
gaphack examples/data/collybia_nuda_test.fasta \
    --gap-method global \
    --target-percentile 90 \
    --format tsv \
    -o p90_results.tsv
```

## Output Files

When running gapHACk in FASTA format (default), the output files will be:

- `basename.cluster_001.fasta`: First cluster sequences
- `basename.cluster_002.fasta`: Second cluster sequences
- `basename.cluster_NNN.fasta`: Additional clusters (zero-padded)
- `basename.singletons.fasta`: Unclustered sequences

Cluster numbers are zero-padded (e.g., 001, 002, 003) to ensure proper sorting in file listings.

## Data Attribution

The *Collybia nuda* sequences are from public iNaturalist observations and are used here for educational and testing purposes under fair use principles. Each sequence ID includes the iNaturalist observation number for reference.

## Adding Your Own Examples

To test gapHACk with your own data:

1. Ensure your sequences are in FASTA format
2. DNA sequences should contain only standard nucleotides (ATCG) and IUPAC ambiguous codes
3. Sequence headers should be unique identifiers
4. For best results, include sequences from multiple related species to test gap detection