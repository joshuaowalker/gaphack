"""
Command-line interface for gaphack-blast.

Analyzes BLAST results to identify conspecific sequences (same species as query).
"""

import argparse
import json
import logging
import shutil
import sys
from typing import List, Tuple

from Bio import SeqIO

from .version import __version__


def setup_logging(verbose: bool = False, quiet: bool = False):
    """Configure logging based on verbosity level."""
    if quiet:
        level = logging.WARNING
    elif verbose:
        level = logging.DEBUG
    else:
        level = logging.INFO

    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        stream=sys.stderr  # Log to stderr so stdout is clean for output
    )


def load_sequences_from_stdin() -> Tuple[List[str], List[str]]:
    """Load sequences from stdin in FASTA format."""
    sequences = []
    headers = []

    try:
        for record in SeqIO.parse(sys.stdin, "fasta"):
            sequences.append(str(record.seq).upper())
            headers.append(record.id)
    except Exception as e:
        logging.error(f"Error reading FASTA from stdin: {e}")
        raise

    return sequences, headers


def load_sequences_from_file(path: str) -> Tuple[List[str], List[str]]:
    """Load sequences from a FASTA file."""
    sequences = []
    headers = []

    try:
        for record in SeqIO.parse(path, "fasta"):
            sequences.append(str(record.seq).upper())
            headers.append(record.id)
    except Exception as e:
        logging.error(f"Error reading FASTA file: {e}")
        raise

    return sequences, headers


def main():
    """Main entry point for gaphack-blast CLI."""
    parser = argparse.ArgumentParser(
        description='Analyze BLAST results to identify conspecific sequences',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage - read from stdin, first sequence is query
  cat blast_results.fasta | gaphack-blast > results.json

  # From file (first sequence is query)
  gaphack-blast blast_results.fasta -o results.json

  # Human-readable output
  gaphack-blast blast_results.fasta --format text

  # Tab-separated output for spreadsheets
  gaphack-blast blast_results.fasta --format tsv

  # Adjust clustering thresholds, in whole mismatches (defaults 6 and 12)
  gaphack-blast blast_results.fasta --min-split-mismatches 4 --max-lump-mismatches 16

  # Also find the cluster nearest to the query's and compare the two
  gaphack-blast blast_results.fasta --nearest-cluster

Output fields:
  - in_query_cluster: Whether the sequence clusters with the query
  - identity_to_query: MycoBLAST-adjusted identity (e.g., 99.63%)
  - gap_size_percent: Barcode gap magnitude in percentage points (null when
    no hit lies outside the query cluster)
  - barcode_gap_found: whether the query cluster was chosen by a positive gap
    and its members' identities to the query all exceed the others'
  - alt_gaps: other groupings of the query with a barcode gap (top level)
  - nearest_cluster (with --nearest-cluster): the nearest cluster, and the gap
    between it and the query cluster at P90, P95 and P100
        """
    )

    # Input
    parser.add_argument(
        'input',
        nargs='?',
        help='Input FASTA file (default: stdin). First sequence is the query.'
    )

    # Output
    parser.add_argument(
        '-o', '--output',
        help='Output file (default: stdout)'
    )
    parser.add_argument(
        '--format', '-f',
        choices=['json', 'text', 'tsv'],
        default='json',
        help='Output format (default: json)'
    )

    # Algorithm parameters
    parser.add_argument(
        '--min-split-mismatches',
        type=int,
        default=None,
        metavar='N',
        help='Sequences up to this many mismatches from the cluster of the query always join it (default: 6 on full ITS). A whole number of mismatches at the median '
             'sequence length. The default is for medians of 500 to 699 bp and is scaled with '
             'the length elsewhere; a number given is used as given'
    )
    parser.add_argument(
        '--max-lump-mismatches',
        type=int,
        default=None,
        metavar='N',
        help='Sequences more than this many mismatches from the cluster of the query never join it (default: 12 on full ITS)'
    )
    parser.add_argument(
        '--presumed-width-mismatches',
        type=float,
        default=None,
        metavar='W',
        help='The width presumed for a query cluster too tight to show its own: a query alone, or '
             'identical or near-identical records. No query cluster is taken as narrower, so one '
             'record and a few close records are treated alike (default: half of min-split, 3 on '
             'full ITS; need not be whole). Identical sequences are always counted once'
    )
    parser.add_argument(
        '--alt-gaps-max-lump-mismatches',
        type=int,
        default=None,
        metavar='N',
        help='Also look for other groupings of the query with a barcode gap (alt_gaps) up to N '
             'mismatches, beyond --max-lump-mismatches; they are flagged as beyond max-lump. '
             'Default: only within max-lump. The query cluster itself never goes beyond max-lump'
    )
    parser.add_argument(
        '--min-split',
        type=float,
        default=None,
        metavar='FRACTION',
        help='Deprecated: min-split as a fraction of the median length (0.01 before these were '
             'counts). With this or --max-lump both thresholds are fractions, and no count may be given'
    )
    parser.add_argument(
        '--max-lump',
        type=float,
        default=None,
        metavar='FRACTION',
        help='Deprecated: max-lump as a fraction of the median length (0.02 before these were counts)'
    )
    parser.add_argument(
        '--target-percentile',
        type=int,
        default=95,
        choices=range(50, 101),
        metavar='[50-100]',
        help='Percentile for linkage and gap optimization when growing a cluster '
             '(default: 95, as in gaphack --target; it was 100, complete linkage, before 0.8.0)'
    )
    parser.add_argument(
        '--nearest-cluster',
        action='store_true',
        help='Also grow the cluster nearest to the query cluster from the closest '
             'outside sequence, and report the gap between the two at P90, P95 and P100'
    )

    parser.add_argument(
        '--hp-normalize-min-length',
        type=int,
        default=6,
        metavar='N',
        help='Minimum homopolymer run length for normalization (default: 6 = preserve short-run HP signal; 1 = normalize all)'
    )
    parser.add_argument(
        '--distance',
        choices=['affine', 'spoa'],
        default='affine',
        help='How pairs of sequences are aligned (default: affine). affine aligns every pair on its '
             'own, in this process, when the analysis needs it: a distance does not depend on the '
             'other sequences or on input order, and no external program is needed. spoa reads all '
             'distances from one SPOA alignment of the input, as releases before 0.8.0 did: several '
             'times faster on a page of hits, but dependent on input order, and SPOA must be installed.'
    )
    parser.add_argument(
        '--organism',
        type=str,
        default=None,
        metavar='CODE',
        help='ITSx organism group code for pyitsx sequence orientation (e.g., "F" for Fungi). '
             'If set, sequences are oriented to consistent strand before analysis.'
    )

    # Verbosity
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose logging (to stderr)'
    )
    parser.add_argument(
        '-q', '--quiet',
        action='store_true',
        help='Suppress progress output'
    )
    parser.add_argument(
        '--version',
        action='version',
        version=f'%(prog)s {__version__}'
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.verbose, args.quiet)

    if args.presumed_width_mismatches is not None:
        from .refine_thresholds import ThresholdError, check_presumed_width
        try:
            check_presumed_width(args.presumed_width_mismatches)
        except ThresholdError as e:
            logging.error(f"Error: --presumed-width-mismatches: {e}")
            sys.exit(1)

    # --distance spoa aligns nothing without SPOA. The analysis would still hand back a result,
    # the query alone in its cluster with the reason only among its warnings, and the command
    # would exit 0. A missing program must not look like an answer
    if args.distance == 'spoa' and shutil.which('spoa') is None:
        from .utils import spoa_failure_reasons
        logging.error(f"Error: --distance spoa needs SPOA to align the sequences, and {spoa_failure_reasons()}. "
                      f"The default, --distance affine, needs no external program.")
        sys.exit(1)

    try:
        # Load sequences
        if args.input:
            logging.info(f"Loading sequences from {args.input}")
            sequences, headers = load_sequences_from_file(args.input)
        else:
            logging.info("Reading sequences from stdin")
            sequences, headers = load_sequences_from_stdin()

        if not sequences:
            logging.error("No sequences found in input")
            sys.exit(1)

        logging.info(f"Loaded {len(sequences)} sequences")

        if args.organism:
            from .utils import orient_sequences
            query_header = headers[0]
            sequences, headers, orient_warnings = orient_sequences(
                sequences, headers, organism=args.organism
            )
            for w in orient_warnings:
                logging.warning(w)
            if not sequences:
                logging.error("No sequences remaining after orientation filtering")
                sys.exit(1)
            if headers[0] != query_header:
                # Orientation leaves out records it cannot place; without this check the first
                # hit would be analyzed as if it were the query
                logging.error(f"The query (the first record, {query_header}) was left out by "
                              f"orientation: pyitsx could not orient it or reports it as "
                              f"chimeric. Check the record, or run without --organism.")
                sys.exit(1)

        logging.info(f"Query: {headers[0]}")

        # Import analysis module (deferred to speed up --help)
        from .blast_analysis import BlastAnalyzer, format_text_output, format_tsv_output

        # Run analysis
        if args.min_split is not None or args.max_lump is not None:
            logging.warning("--min-split and --max-lump take fractions of the median length and are "
                            "deprecated: use --min-split-mismatches and --max-lump-mismatches "
                            "(defaults 6 and 12)")
        analyzer = BlastAnalyzer(
            min_split=args.min_split,
            max_lump=args.max_lump,
            min_split_mismatches=args.min_split_mismatches,
            max_lump_mismatches=args.max_lump_mismatches,
            presumed_width_mismatches=args.presumed_width_mismatches,
            alt_gaps_max_lump_mismatches=args.alt_gaps_max_lump_mismatches,
            target_percentile=args.target_percentile,
            show_progress=not args.quiet,
            find_nearest_cluster=args.nearest_cluster,
            hp_normalize_min_length=args.hp_normalize_min_length,
            distance_method=args.distance
        )

        result = analyzer.analyze(sequences, headers)

        # Format output
        if args.format == 'json':
            output = json.dumps(result.to_dict(), indent=2)
        elif args.format == 'text':
            output = format_text_output(result)
        elif args.format == 'tsv':
            output = format_tsv_output(result)

        # Write output
        if args.output:
            with open(args.output, 'w') as f:
                f.write(output)
                if not output.endswith('\n'):
                    f.write('\n')
            logging.info(f"Results written to {args.output}")
        else:
            print(output)

        # Report summary to stderr
        if not args.quiet:
            logging.info(f"Analysis complete: {result.query_cluster_size}/{result.total_sequences} sequences in query cluster")
            if result.barcode_gap_found:
                logging.info(f"Barcode gap found: {result.gap_size_percent:.2f}%")
            else:
                logging.info("No barcode gap found")
            if args.nearest_cluster and result.nearest_cluster is not None:
                gap = result.nearest_cluster.gaps.get(95)
                gap_text = f", P95 gap {gap.gap_size_percent:.2f}%" if gap else ""
                logging.info(f"Nearest cluster: {len(result.nearest_cluster.member_indices)} sequences "
                             f"(seed {result.nearest_cluster.seed_id}){gap_text}")

    except KeyboardInterrupt:
        logging.info("Interrupted by user")
        sys.exit(1)
    except Exception as e:
        logging.error(f"Error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
