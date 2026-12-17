"""
Command-line interface for gapHACk.
"""

import argparse
import logging
import os
import numpy as np
import json
import sys
from pathlib import Path
from typing import Optional

from .gap_histogram import HistogramGapClustering
from .target_clustering import TargetModeClustering
from .version import __version__
from .utils import (
    load_sequences_from_fasta,
    orient_sequences,
    calculate_distance_matrix,
    save_clusters_to_file,
    validate_sequences,
    thread_count
)


def _tie_break_epsilon_type(value: str):
    """Parse --tie-break-epsilon: a non-negative float or the string 'auto'."""
    if value == 'auto':
        return 'auto'
    return float(value)


def setup_logging(verbose: bool = False):
    """Configure logging based on verbosity level."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def _match_targets(sequences, headers, target_sequences, target_headers):
    """The target sequences found in the input, by content.

    One dict per target found: ``target_header``, ``input_header`` and ``index`` (of the first
    input record with that sequence). A target that is not in the input is logged and left out.
    """
    first_index = {}
    for i, seq in enumerate(sequences):
        first_index.setdefault(seq.upper().strip(), i)
    matched = []
    for target_header, target_seq in zip(target_headers, target_sequences):
        index = first_index.get(target_seq.upper().strip())
        if index is None:
            logging.warning(f"Target sequence '{target_header}' not found in input sequences")
            continue
        matched.append({'target_header': target_header, 'input_header': headers[index], 'index': index})
        logging.debug(f"Matched target '{target_header}' to input sequence {index} '{headers[index]}'")
    return matched


def main():
    """Main entry point for the gapHACk CLI."""
    parser = argparse.ArgumentParser(
        description='gapHACk: Gap-Optimized Hierarchical Agglomerative Clustering for DNA barcoding',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  gaphack input.fasta                          # Creates input.cluster_001.fasta, etc.
  gaphack input.fasta -o output_base           # Creates output_base.cluster_001.fasta, etc.
  gaphack *.fasta -o combined                  # Load all FASTA files, cluster together
  gaphack input.fasta --format tsv -o results.tsv
  gaphack input.fasta --min-split-mismatches 4 --max-lump-mismatches 16
  gaphack input.fasta --export-metrics gap_analysis.json -v
  gaphack input.fasta --target seeds.fasta    # Target mode: grow cluster from seeds.fasta
        """
    )

    # Required arguments
    parser.add_argument(
        'input',
        nargs='+',
        help='Input FASTA file(s) containing DNA sequences. Multiple files will be concatenated.'
    )
    
    # Output options
    parser.add_argument(
        '-o', '--output',
        help='Output base path for clustering results (default: input basename). A folder in the '
             'path is created if missing; a path ending in / is a folder, and the files in it are '
             'named after the input'
    )
    parser.add_argument(
        '--format',
        choices=['fasta', 'tsv', 'text'],
        default='fasta',
        help='Output format (default: fasta)'
    )
    
    # Algorithm parameters
    parser.add_argument(
        '--min-split-mismatches',
        type=int,
        default=None,
        metavar='N',
        help='Sequences and clusters up to this many mismatches apart are lumped together (default: 6 on full ITS). A whole number of mismatches at the median '
             'sequence length. The default is for medians of 500 to 699 bp and is scaled with '
             'the length elsewhere; a number given is used as given'
    )
    parser.add_argument(
        '--max-lump-mismatches',
        type=int,
        default=None,
        metavar='N',
        help='Clusters more than this many mismatches apart are kept split (default: 12 on full ITS)'
    )
    parser.add_argument(
        '--presumed-width-mismatches',
        type=float,
        default=None,
        metavar='W',
        help='The width presumed for a cluster too tight to show its own (a single sequence, or '
             'identical or near-identical records): no cluster is taken as narrower, so one record '
             'and a few close records are treated alike. Target mode and the local gap (default: '
             'half of min-split, 3 on full ITS; need not be whole). Identical sequences are always '
             'counted once'
    )
    parser.add_argument(
        '--alt-gaps-max-lump-mismatches',
        type=int,
        default=None,
        metavar='N',
        help='Target mode: also look for other groupings of the targets with a barcode gap up to N '
             'mismatches, beyond --max-lump-mismatches (default: only within max-lump). They are '
             'logged and exported with --export-metrics; the target cluster never goes beyond max-lump'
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
        help='Percentile gap to optimize (default: 95). In target mode (--target) it is the '
             'percentile for linkage and gap. Otherwise it is only used with --gap-method global: '
             'the local gap method uses a hardcoded multi-percentile calculation [90, 95, 100].'
    )
    parser.add_argument(
        '--gap-method',
        choices=['global', 'local'],
        default='local',
        help='Gap calculation method (default: local). '
             'Local gap evaluates each cluster relative to its nearest neighbor and is more robust '
             'to high-variance datasets. Global gap is provided for comparison to literature '
             '(e.g., Wilson et al. 2023).'
    )
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.0,
        help='Parsimony parameter for local gap method (only used with --gap-method local). '
             'Controls preference for fewer clusters via score = local_gap / (num_clusters^alpha). '
             '0.0=no parsimony (maximize total gap, default), 1.0=mean gap per cluster (strong parsimony), '
             '0.5=moderate balance.'
    )

    # Target mode clustering
    parser.add_argument(
        '--target',
        help='FASTA file containing target/seed sequences for target mode clustering. '
             'If specified, algorithm will grow one cluster starting from these sequences.'
    )
    
    # Sequence preprocessing
    parser.add_argument(
        '--organism',
        type=str,
        default=None,
        metavar='CODE',
        help='ITSx organism group code for pyitsx sequence orientation '
             '(e.g., "F" for Fungi, "T" for Tracheophyta). '
             'If set, sequences are oriented to consistent strand and '
             'chimeric/undetectable sequences are discarded. Requires pyitsx.'
    )

    # Distance scoring options
    parser.add_argument(
        '--hp-normalize-min-length',
        type=int,
        default=6,
        metavar='N',
        help='Minimum homopolymer run length for normalization. '
             'HP runs shorter than N are counted as edits instead of being normalized away. '
             'Default 6 preserves signal from short homopolymer differences '
             '(per-position HP error stays at the non-HP baseline through run length 5). '
             'Use 1 to normalize all HP length differences.'
    )
    parser.add_argument(
        '--distance',
        choices=['affine', 'spoa'],
        default='affine',
        help='How pairs of sequences are aligned (default: affine). affine aligns every pair on its '
             'own (affine gaps, free end gaps): a distance does not depend on the other sequences '
             'or on input order, and no external program is needed. spoa reads all distances from '
             'one SPOA alignment of the input, as releases before 0.8.0 did: much faster, but '
             'dependent on input order, and SPOA must be installed.'
    )
    parser.add_argument(
        '--tie-break-epsilon',
        type=_tie_break_epsilon_type,
        default='auto',
        metavar='E',
        help='Gap-score quantum for merge tie-breaking. Candidate merges whose gap '
             'scores fall in the same epsilon-wide bucket are ranked by smaller merge '
             'distance, resolving knife-edge near-ties in favor of merging clusters '
             'that are actually close. Default "auto" derives epsilon as half the '
             'distance-lattice quantum, 1/(2 x median sequence length). '
             'Use 0.0 for the historical pure-gap behavior.'
    )

    # Additional options
    parser.add_argument(
        '--export-metrics',
        help='Export gap metrics and optimization history to JSON file'
    )
    parser.add_argument(
        '--distance-matrix',
        help='Use a pre-computed distance matrix (CSV, one row and one column per input sequence, '
             'in the order of the input) instead of aligning the sequences. The input FASTA is still '
             'read: for the names in the output, for FASTA output, and to find the --target sequences'
    )
    parser.add_argument(
        '-t', '--threads',
        type=thread_count,
        help='Number of worker processes, for the pairwise alignments and for the local gap search '
             '(default: auto-detect, 0: single-process)'
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    parser.add_argument(
        '--version',
        action='version',
        version=f'%(prog)s {__version__}'
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.verbose)

    # Validate parameter combinations
    if args.gap_method == 'global' and args.alpha != 0.0:
        logging.error("Error: --alpha can only be used with --gap-method local")
        sys.exit(1)

    # Target mode grows one cluster and takes the percentile for its linkage and gap, whatever
    # the gap method; only full clustering with the local gap has no use for it
    if not args.target and args.gap_method == 'local' and args.target_percentile != 95:
        logging.error("Error: --target-percentile can only be used with --gap-method global or --target. "
                     "Local gap uses hardcoded multi-percentile calculation [90, 95, 100].")
        sys.exit(1)

    if args.alt_gaps_max_lump_mismatches is not None and not args.target:
        logging.error("Error: --alt-gaps-max-lump-mismatches can only be used with --target")
        sys.exit(1)
    if args.alt_gaps_max_lump_mismatches is not None and args.alt_gaps_max_lump_mismatches < 0:
        logging.error("Error: --alt-gaps-max-lump-mismatches must be 0 or more")
        sys.exit(1)

    if args.presumed_width_mismatches is not None:
        if not args.target and args.gap_method == 'global':
            logging.error("Error: --presumed-width-mismatches is used by target mode and the local gap; "
                          "the global gap pools the distances within all clusters and has no per-cluster width")
            sys.exit(1)
        from .refine_thresholds import ThresholdError, check_presumed_width
        try:
            check_presumed_width(args.presumed_width_mismatches)
        except ThresholdError as e:
            logging.error(f"Error: --presumed-width-mismatches: {e}")
            sys.exit(1)

    # What can be said about the thresholds before the median length is known
    from .refine_thresholds import (CORE_FRACTION_MAX_LUMP, CORE_FRACTION_MIN_SPLIT, SCALED_DEFAULTS_WARNING,
                                    ThresholdError, core_threshold_mode, resolve_core_thresholds)
    try:
        threshold_mode = core_threshold_mode(args.min_split_mismatches, args.max_lump_mismatches,
                                             args.min_split, args.max_lump)
    except ThresholdError as e:
        logging.error(f"Error: {e} (--min-split-mismatches, --max-lump-mismatches, --min-split, --max-lump)")
        sys.exit(1)
    if threshold_mode == "fractions":
        low = CORE_FRACTION_MIN_SPLIT if args.min_split is None else args.min_split
        high = CORE_FRACTION_MAX_LUMP if args.max_lump is None else args.max_lump
        if low < 0 or high <= 0 or low >= high:
            logging.error(f"Error: --min-split ({low:g}) must be >= 0 and strictly less than "
                          f"--max-lump ({high:g}, which must be > 0). The default --min-split is "
                          f"0.01, so give a smaller one together with a --max-lump at or below it.")
            sys.exit(1)

    try:
        # Validate input files
        input_paths = [Path(f) for f in args.input]
        for input_path in input_paths:
            if not input_path.exists():
                logging.error(f"Input file not found: {input_path}")
                sys.exit(1)

        # Validate target file if specified
        target_sequences = None
        target_headers = None
        target_indices = None
        matched_targets = None   # filled before orientation when --organism is given
        if args.target:
            target_path = Path(args.target)
            if not target_path.exists():
                logging.error(f"Target file not found: {args.target}")
                sys.exit(1)
            
            # Load target sequences
            logging.info(f"Loading target sequences from {args.target}")
            target_sequences, target_headers, _ = load_sequences_from_fasta(str(target_path))
            logging.info(f"Loaded {len(target_sequences)} target sequences")
            
            # Validate target sequences
            is_valid, errors = validate_sequences(target_sequences)
            if not is_valid:
                logging.error("Invalid target sequences found:")
                for error in errors:
                    logging.error(f"  {error}")
                sys.exit(1)
        
        # Set default output path based on input if not specified
        # Output goes to current working directory using first input's basename
        if args.output is None:
            if args.format == 'fasta':
                # For FASTA, use first input basename without extension
                args.output = input_paths[0].stem
            else:
                # For TSV/text, add appropriate extension
                ext = '.tsv' if args.format == 'tsv' else '.txt'
                args.output = input_paths[0].stem + ext
        elif args.output.endswith(('/', os.sep)):
            # A folder: name the files after the first input, inside it
            ext = {'tsv': '.tsv', 'text': '.txt'}.get(args.format, '')
            args.output = str(Path(args.output) / (input_paths[0].stem + ext))

        # Make the output folder now: a missing one would otherwise stop the run only after
        # the clustering had finished
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)

        if args.distance_matrix and not Path(args.distance_matrix).exists():
            logging.error(f"Distance matrix file not found: {args.distance_matrix}")
            sys.exit(1)

        # Load sequences from FASTA file(s). A distance matrix replaces only the alignment:
        # the sequences still give the names in the output, the FASTA output and the targets
        sequences = []
        headers = []
        for input_path in input_paths:
            logging.info(f"Loading sequences from {input_path}")
            file_sequences, file_headers, _ = load_sequences_from_fasta(str(input_path))
            sequences.extend(file_sequences)
            headers.extend(file_headers)
            logging.info(f"Loaded {len(file_sequences)} sequences from {input_path.name}")

        if len(input_paths) > 1:
            logging.info(f"Total: {len(sequences)} sequences from {len(input_paths)} files")

        def resolve_thresholds():
            """The thresholds at the median length the distances are divided by; called once the
            sequences are final (after orientation) and before anything is aligned."""
            median_length = int(np.median([len(s) for s in sequences]))
            try:
                resolved = resolve_core_thresholds(median_length, args.min_split_mismatches,
                                                   args.max_lump_mismatches, args.min_split, args.max_lump)
            except ThresholdError as e:
                logging.error(f"Error: {e}")
                sys.exit(1)
            if resolved.scaled_defaults:
                logging.warning(SCALED_DEFAULTS_WARNING.format(length=median_length))
            if threshold_mode == "fractions":
                logging.warning(f"--min-split and --max-lump take fractions of the median length and are "
                                f"deprecated: use --min-split-mismatches and --max-lump-mismatches "
                                f"(defaults 6 and 12). At this input's median length of {median_length} bp, "
                                f"{resolved.min_split:g} and {resolved.max_lump:g} are "
                                f"{resolved.min_split * median_length:.1f} and "
                                f"{resolved.max_lump * median_length:.1f} mismatches.")
            logging.info(f"Thresholds: {resolved.describe()}")
            if args.distance_matrix and resolved.in_mismatches:
                logging.info(f"The matrix is taken to hold mismatches divided by that length: its cutoffs "
                             f"are {resolved.min_split:.6f} and {resolved.max_lump:.6f}. For other "
                             f"distances give --min-split and --max-lump.")
            return resolved

        if args.distance_matrix:
            logging.info(f"Loading distance matrix from {args.distance_matrix}")
            distance_matrix = np.atleast_2d(np.loadtxt(args.distance_matrix, delimiter=','))
            rows, columns = distance_matrix.shape
            if rows != columns:
                logging.error(f"The distance matrix in {args.distance_matrix} is not square "
                              f"({rows} rows, {columns} columns)")
                sys.exit(1)
            if rows != len(sequences):
                logging.error(f"The distance matrix has {rows} rows and the input has {len(sequences)} "
                              f"sequences. It needs one row and one column per input sequence, in the "
                              f"order of the input.")
                sys.exit(1)
            logging.info(f"Loaded {rows} x {rows} distance matrix")
            if args.organism:
                # Orientation could drop sequences, and the rows of the matrix would no longer
                # be theirs. Nothing is aligned here, so the strand does not matter either
                logging.warning("--organism is ignored with --distance-matrix: the distances are "
                                "already computed, so no sequence is oriented or left out")
            thresholds = resolve_thresholds()
        else:
            # Validate sequences
            is_valid, errors = validate_sequences(sequences)
            if not is_valid:
                logging.error("Invalid sequences found:")
                for error in errors:
                    logging.error(f"  {error}")
                sys.exit(1)

            # Orient sequences if organism is specified
            if args.organism:
                # Targets are matched to the input by content. Orientation turns some records
                # around and leaves some out, so match first and follow the records by name
                if args.target:
                    matched_targets = _match_targets(sequences, headers, target_sequences, target_headers)
                sequences, headers, orient_warnings = orient_sequences(
                    sequences, headers, organism=args.organism
                )
                for w in orient_warnings:
                    logging.warning(w)
                if not sequences:
                    logging.error("No sequences remaining after orientation filtering")
                    sys.exit(1)
                if args.target:
                    position = {h: i for i, h in enumerate(headers)}
                    for match in matched_targets:
                        if match['input_header'] not in position:
                            logging.warning(f"Target sequence '{match['target_header']}' was left out by "
                                            f"orientation (input record '{match['input_header']}')")
                    matched_targets = [dict(match, index=position[match['input_header']])
                                       for match in matched_targets if match['input_header'] in position]

            thresholds = resolve_thresholds()

            # Conditional distance calculation - only full matrix for non-target mode
            if not args.target:
                logging.info(f"Calculating pairwise distances (--distance {args.distance})...")

                distance_matrix = calculate_distance_matrix(
                    sequences, hp_normalize_min_length=args.hp_normalize_min_length,
                    distance_method=args.distance, num_threads=args.threads)
                logging.info("Distance calculation complete")
        
        # If target mode, find matching target sequences using sequence-based matching
        if args.target:
            if matched_targets is None:
                matched_targets = _match_targets(sequences, headers, target_sequences, target_headers)
            target_indices = [match['index'] for match in matched_targets]

            if not target_indices:
                logging.error("No target sequences found matching input sequences")
                sys.exit(1)
            
            logging.info(f"Found {len(target_indices)} target sequences matching input sequences")
        
        # Choose clustering mode and run
        if args.target:
            # Target mode clustering with MSA-based distance calculation
            logging.info("Running target mode clustering...")
            presumed_width = thresholds.presumed_width(args.presumed_width_mismatches)
            logging.info(f"Presumed width: {thresholds.presumed_width_mismatches(args.presumed_width_mismatches):g} "
                         f"mismatches ({presumed_width:.6f})")
            from .refine_distances import mismatch_threshold
            from .refine_nogap import MERGE_MIN_GAP
            alternatives_max_lump = None
            if args.alt_gaps_max_lump_mismatches is not None:
                alternatives_max_lump = mismatch_threshold(args.alt_gaps_max_lump_mismatches, thresholds.length)
                if alternatives_max_lump < thresholds.max_lump:
                    logging.error(f"Error: --alt-gaps-max-lump-mismatches ({args.alt_gaps_max_lump_mismatches}) "
                                  f"must be at least max-lump ({thresholds.describe()})")
                    sys.exit(1)
            clustering = TargetModeClustering(
                min_split=thresholds.min_split,
                max_lump=thresholds.max_lump,
                target_percentile=args.target_percentile,
                presumed_width=presumed_width,
                alternative_min_gap=(MERGE_MIN_GAP - 1e-6) / thresholds.length,
                alternatives_max_lump=alternatives_max_lump,
            )

            if args.distance_matrix:
                from .distance_providers import PrecomputedDistanceProvider
                distance_provider = PrecomputedDistanceProvider(distance_matrix)
            elif args.distance == 'affine':
                # Every pair aligned on its own, when the growing cluster first needs it
                from .distance_providers import PairwiseDistanceProvider
                distance_provider = PairwiseDistanceProvider(
                    sequences,
                    headers,
                    hp_normalize_min_length=args.hp_normalize_min_length,
                    num_threads=args.threads
                )
            else:
                # One SPOA alignment of the input, and distances read from it
                from .distance_providers import MSACachedDistanceProvider
                logging.info(f"Creating MSA for {len(sequences)} sequences...")
                distance_provider = MSACachedDistanceProvider(
                    sequences,
                    headers,
                    hp_normalize_min_length=args.hp_normalize_min_length
                )

            try:
                target_cluster, remaining_sequences, metrics = clustering.cluster(distance_provider, target_indices, sequences)
            finally:
                if hasattr(distance_provider, 'close'):
                    distance_provider.close()
            for alternative in metrics.get('alternatives', []):
                gap = alternative['gap_size']
                logging.info(f"Alternative grouping {alternative['relation']} the target cluster: "
                             f"{len(alternative['target_cluster'])} sequences, gap "
                             f"{'undefined' if gap is None else f'{gap * thresholds.length:.1f} mismatches'}"
                             f"{' (beyond max-lump)' if alternative['beyond_max_lump'] else ''}")
            
            # Log optimization statistics
            if hasattr(distance_provider, 'get_cache_stats'):
                stats = distance_provider.get_cache_stats()
                if stats['theoretical_max'] > 0:
                    coverage_pct = 100.0 * stats['cached_distances'] / stats['theoretical_max']
                    logging.info(f"Distance computation optimization: {stats['cached_distances']} computed "
                               f"out of {stats['theoretical_max']} possible "
                               f"({coverage_pct:.1f}% coverage)")
                else:
                    logging.info(f"Distance computation optimization: {stats['cached_distances']} computed "
                               f"(no pairwise distances needed)")
            
            # The target cluster is always cluster 1, also when it is a seed on its own: since
            # 0.9.0 the presumed width gives a lone seed a gap, so that is a result like any other
            clusters = [target_cluster]
            singletons = remaining_sequences
            logging.info(f"Target cluster: {len(target_cluster)} sequence{'s' if len(target_cluster) != 1 else ''}"
                         f"{' (the seed on its own)' if len(target_cluster) == 1 else ''}; "
                         f"{len(remaining_sequences)} outside it")
        else:
            # Full mode clustering (original behavior)
            logging.info("Running full clustering...")
            # GapOptimizedClustering, with the global gap read from counts of each distinct
            # distance where the matrix allows it: the same result, far faster. The local gap
            # runs through GapOptimizedClustering unchanged.
            clustering = HistogramGapClustering(
                min_split=thresholds.min_split,
                max_lump=thresholds.max_lump,
                target_percentile=args.target_percentile,
                num_threads=args.threads,
                gap_method=args.gap_method,
                alpha=args.alpha,
                tie_break_epsilon=args.tie_break_epsilon,
                presumed_width=thresholds.presumed_width(args.presumed_width_mismatches),
            )

            # Normalization length (median input length) lets tie_break_epsilon="auto"
            # derive the distance-lattice quantum; unavailable for precomputed matrices
            normalization_length = None
            if not args.distance_matrix and sequences:
                normalization_length = int(np.median([len(s) for s in sequences]))

            # With the sequences, identical ones count once and the rows are clustered in
            # content order, so the result does not depend on input order
            clusters, singletons, metrics = clustering.cluster(
                distance_matrix, normalization_length=normalization_length, sequences=sequences)
        
        # Results are already reported by core module, no need to repeat
        
        # Save results
        if args.format == 'fasta':
            logging.info(f"Writing output files to: {args.output}.cluster_*.fasta")
        else:
            logging.info(f"Writing results to: {args.output}")
        
        # Need sequences for FASTA format
        sequences_for_output = sequences if args.format == 'fasta' else None
        
        # Use appropriate label for singletons vs unclustered
        singleton_label = "unclustered" if args.target else "singleton"
        
        save_clusters_to_file(
            clusters, 
            singletons, 
            args.output,
            headers=headers,
            sequences=sequences_for_output,
            format=args.format,
            singleton_label=singleton_label
        )
        
        # Export metrics if requested
        if args.export_metrics:
            logging.info(f"Exporting metrics to {args.export_metrics}")
            # Convert numpy types to Python types for JSON serialization

            
            def convert_to_json_serializable(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, (np.integer, np.floating)):
                    return float(obj)
                elif isinstance(obj, np.bool_):
                    return bool(obj)
                elif isinstance(obj, dict):
                    return {k: convert_to_json_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_json_serializable(item) for item in obj]
                return obj
            
            metrics_json = convert_to_json_serializable(metrics)
            with open(args.export_metrics, 'w') as f:
                json.dump(metrics_json, f, indent=2)
        
        logging.debug("Done!")
        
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