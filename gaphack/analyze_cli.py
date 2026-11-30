"""
Command-line interface for gaphack-analyze.

This tool analyzes pre-clustered FASTA files to provide distance distributions 
and barcode gap metrics.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

from .analyze import (
    calculate_cluster_distances,
    calculate_intra_cluster_distances,
    calculate_inter_cluster_distances,
    calculate_percentiles,
    calculate_barcode_gap_metrics,
    create_histogram,
    create_combined_histogram,
    format_analysis_report
)
from .utils import load_sequences_from_fasta, orient_sequences, thread_count
from .version import __version__


def setup_logging(verbose: bool = False):
    """Configure logging based on verbosity level."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def validate_fasta_files(fasta_paths: List[str]) -> List[Path]:
    """
    Validate that all provided paths are existing FASTA files.
    
    Args:
        fasta_paths: List of FASTA file path strings
        
    Returns:
        List of validated Path objects
        
    Raises:
        SystemExit: If any file doesn't exist or isn't readable
    """
    validated_paths = []
    
    for path_str in fasta_paths:
        path = Path(path_str)
        if not path.exists():
            logging.error(f"File not found: {path}")
            sys.exit(1)
        if not path.is_file():
            logging.error(f"Not a file: {path}")
            sys.exit(1)
        validated_paths.append(path)
    
    return validated_paths


def load_cluster(fasta_path: Path, organism: Optional[str] = None) -> Dict[str, Any]:
    """
    Read one FASTA file as a cluster, orienting its sequences if an organism code is given.

    Returns a dictionary with 'filename', 'sequences', 'headers', 'n_discarded' when oriented,
    and 'error' when the file could not be read.
    """
    logging.info(f"Loading cluster: {fasta_path.name}")
    try:
        sequences, headers, _ = load_sequences_from_fasta(str(fasta_path))
    except Exception as e:
        logging.error(f"Error loading {fasta_path}: {e}")
        return {'filename': fasta_path.name, 'error': str(e), 'sequences': [], 'headers': []}

    # Orient to one strand. A failure here (pyitsx missing, unknown organism code) is not this
    # file's fault, so it is not caught: it ends the run
    cluster = {'filename': fasta_path.name}
    if organism:
        n_loaded = len(sequences)
        if sequences:
            sequences, headers, orient_warnings = orient_sequences(sequences, headers, organism=organism)
            for warning in orient_warnings:
                logging.warning(f"{fasta_path.name}: {warning}")
        cluster['n_discarded'] = n_loaded - len(sequences)
    cluster.update(sequences=sequences, headers=headers)
    return cluster


def cluster_result(cluster: Dict[str, Any], distances: np.ndarray) -> Dict[str, Any]:
    """The report entry of a loaded cluster, given its within-cluster distances."""
    result = {
        'filename': cluster['filename'],
        'n_sequences': len(cluster['sequences']),
        'n_distances': len(distances),
        'distances': distances,
        'percentiles': calculate_percentiles(distances),
        'sequences': cluster['sequences'],
        'headers': cluster['headers'],
    }
    for key in ('error', 'n_discarded'):
        if key in cluster:
            result[key] = cluster[key]
    return result


def analyze_single_cluster(fasta_path: Path, hp_normalize_min_length: int = 6,
                           organism: Optional[str] = None, distance_method: str = "affine",
                           num_threads: Optional[int] = 0) -> Dict[str, Any]:
    """
    Analyze a single FASTA file as a cluster, on its own.

    Its distances are divided by its own median length. The command does not use this: it
    puts all clusters on one scale (``calculate_cluster_distances``).

    Args:
        fasta_path: Path to FASTA file
        hp_normalize_min_length: Shortest homopolymer run whose length differences are ignored
        organism: ITSx organism group code. If given, the sequences are oriented to one
            strand first, and those found chimeric or not orientable are left out
            (counted in the result as 'n_discarded')
        distance_method: "affine" (every pair aligned on its own, the default) or "spoa"
        num_threads: Worker processes for the pairwise alignments (0: this process)

    Returns:
        Dictionary with cluster analysis results
    """
    logging.info(f"Analyzing cluster: {fasta_path.name}")

    # Load sequences
    try:
        sequences, headers, _ = load_sequences_from_fasta(str(fasta_path))
    except Exception as e:
        logging.error(f"Error loading {fasta_path}: {e}")
        return {
            'filename': fasta_path.name,
            'error': str(e),
            'n_sequences': 0,
            'n_distances': 0,
            'distances': np.array([]),
            'percentiles': {}
        }

    # Orient to one strand. A failure here (pyitsx missing, unknown organism code) is not this
    # file's fault, so it is not caught: it ends the run
    n_loaded = len(sequences)
    if organism and sequences:
        sequences, headers, orient_warnings = orient_sequences(sequences, headers, organism=organism)
        for warning in orient_warnings:
            logging.warning(f"{fasta_path.name}: {warning}")

    # Calculate intra-cluster distances
    distances = calculate_intra_cluster_distances(sequences, hp_normalize_min_length=hp_normalize_min_length,
                                                  distance_method=distance_method, num_threads=num_threads)

    # Calculate percentiles
    percentiles = calculate_percentiles(distances)

    result = {
        'filename': fasta_path.name,
        'n_sequences': len(sequences),
        'n_distances': len(distances),
        'distances': distances,
        'percentiles': percentiles,
        'sequences': sequences,  # Keep for global analysis
        'headers': headers
    }
    if organism:
        result['n_discarded'] = n_loaded - len(sequences)
    return result


def create_output_directory(output_dir: str) -> Path:
    """
    Create output directory if it doesn't exist.
    
    Args:
        output_dir: Output directory path
        
    Returns:
        Path object for the output directory
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def main():
    """Main entry point for gaphack-analyze."""
    parser = argparse.ArgumentParser(
        description='Analyze pre-clustered FASTA files for distance distributions and barcode gaps',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  gaphack-analyze cluster1.fasta cluster2.fasta cluster3.fasta
  gaphack-analyze *.fasta -o analysis_results
  gaphack-analyze cluster*.fasta -v
  gaphack-analyze clusters/*.fasta --no-plots --format tsv
        """
    )
    
    # Required arguments
    parser.add_argument(
        'fasta_files',
        nargs='+',
        help='FASTA files to analyze (each file assumed to contain one cluster)'
    )
    
    # Output options
    parser.add_argument(
        '-o', '--output',
        default='gaphack_analysis',
        help='Output directory for results (default: gaphack_analysis)'
    )
    parser.add_argument(
        '--format',
        choices=['text', 'json', 'tsv'],
        default='text',
        help='Output format for results (default: text)'
    )
    parser.add_argument(
        '--no-plots',
        action='store_true',
        help='Skip generating histogram plots'
    )

    # Analysis parameters
    parser.add_argument(
        '--bins',
        type=int,
        default=50,
        help='Number of histogram bins (default: 50)'
    )
    parser.add_argument(
        '--gap-percentiles',
        nargs='+',
        type=int,
        default=[90, 95],
        help='Percentiles for barcode gap analysis (default: 90 95)'
    )
    
    # Sequence preprocessing and distance scoring, as in gaphack
    parser.add_argument(
        '--organism',
        type=str,
        default=None,
        metavar='CODE',
        help='ITSx organism group code for pyitsx sequence orientation '
             '(e.g., "F" for Fungi, "T" for Tracheophyta). '
             'If set, the sequences of each file are oriented to consistent strand and '
             'chimeric/undetectable sequences are left out of the analysis. Requires pyitsx.'
    )
    parser.add_argument(
        '--hp-normalize-min-length',
        type=int,
        default=6,
        metavar='N',
        help='Minimum homopolymer run length for normalization. '
             'HP runs shorter than N are counted as edits instead of being normalized away '
             '(default: 6, the default of the other gapHACk tools). '
             'Use 1 to normalize all HP length differences, as releases before 0.8.0 did.'
    )

    parser.add_argument(
        '--distance',
        choices=['affine', 'spoa'],
        default='affine',
        help='How pairs of sequences are aligned (default: affine). affine aligns every pair on its '
             'own (affine gaps, free end gaps): a distance does not depend on the other sequences '
             'or on input order, and no external program is needed. spoa reads all distances from '
             'one SPOA alignment, as releases before 0.8.0 did: much faster, but dependent on input '
             'order, and SPOA must be installed.'
    )
    parser.add_argument(
        '-t', '--threads',
        type=thread_count,
        help='Number of worker processes for the pairwise alignments '
             '(default: auto-detect, 0: single-process)'
    )

    # Other options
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

    if args.bins <= 0:
        logging.error("--bins must be a positive integer")
        sys.exit(1)

    for p in args.gap_percentiles:
        if p < 1 or p > 100:
            logging.error(f"--gap-percentiles values must be between 1 and 100 (got {p})")
            sys.exit(1)

    # Validate input files
    fasta_paths = validate_fasta_files(args.fasta_files)
    logging.info(f"Analyzing {len(fasta_paths)} FASTA files")
    
    # Create output directory
    output_dir = create_output_directory(args.output)
    logging.info(f"Output directory: {output_dir}")

    try:
        # Load every cluster first: all distances are divided by one length, the median of
        # all the sequences, so that within and between clusters are on one scale
        loaded = [load_cluster(fasta_path, organism=args.organism) for fasta_path in fasta_paths]
        intra_by_cluster, all_inter_distances, normalization_length = calculate_cluster_distances(
            [cluster['sequences'] for cluster in loaded],
            hp_normalize_min_length=args.hp_normalize_min_length,
            distance_method=args.distance, num_threads=args.threads)
        cluster_results = [cluster_result(cluster, distances)
                           for cluster, distances in zip(loaded, intra_by_cluster)]

        # Generate individual cluster histograms
        if not args.no_plots:
            logging.info("Generating individual cluster histograms...")
            for i, result in enumerate(cluster_results):
                if result['n_distances'] > 0:
                    fig = create_histogram(
                        result['distances'],
                        title=f"Intra-cluster Distances: {result['filename']}",
                        bins=args.bins,
                        save_path=output_dir / f"cluster_{i+1:02d}_{Path(result['filename']).stem}_histogram.png"
                    )
                    plt.close(fig)
        
        # Global analysis
        logging.info("Performing global analysis...")
        
        # Calculate global intra-cluster distances
        intra_arrays = [r['distances'] for r in cluster_results if len(r['distances']) > 0]
        if not intra_arrays:
            logging.error("No pairwise distances could be calculated. Do all clusters have at least 2 sequences?")
            sys.exit(1)
        all_intra_distances = np.concatenate(intra_arrays)
        
        # Calculate global statistics
        global_stats = {
            'total_sequences': sum(r['n_sequences'] for r in cluster_results),
            'normalization_length': normalization_length,
            'n_intra': len(all_intra_distances),
            'n_inter': len(all_inter_distances),
            'intra_percentiles': calculate_percentiles(all_intra_distances),
            'inter_percentiles': calculate_percentiles(all_inter_distances)
        }
        
        # Calculate barcode gap metrics
        gap_metrics = calculate_barcode_gap_metrics(
            all_intra_distances, 
            all_inter_distances,
            target_percentiles=args.gap_percentiles
        )
        
        # Generate global histogram
        if not args.no_plots:
            logging.info("Generating global distance histogram...")
            fig = create_combined_histogram(
                all_intra_distances,
                all_inter_distances,
                title="Global Distance Distribution (All Clusters)",
                bins=args.bins,
                save_path=output_dir / "global_distances_histogram.png"
            )
            plt.close(fig)
        
        # Generate report
        if args.format == 'text':
            report = format_analysis_report(cluster_results, global_stats, gap_metrics)
            report_path = output_dir / "analysis_report.txt"
            with open(report_path, 'w') as f:
                f.write(report)
            logging.info(f"Text report saved to {report_path}")
            print(report)  # Also print to stdout
        
        elif args.format == 'json':
            import json
            
            # Prepare JSON-serializable data
            json_data = {
                'individual_clusters': [
                    {k: v for k, v in result.items() 
                     if k not in ['distances', 'sequences', 'headers']}  # Exclude numpy arrays
                    for result in cluster_results
                ],
                'global_statistics': global_stats,
                'barcode_gap_metrics': gap_metrics,
                'analysis_parameters': {
                    'gap_percentiles': args.gap_percentiles,
                    'hp_normalize_min_length': args.hp_normalize_min_length,
                    'organism': args.organism,
                    'distance': args.distance
                }
            }
            
            # Convert numpy types to Python types for JSON serialization
            def convert_numpy_types(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.bool_):
                    return bool(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, dict):
                    return {k: convert_numpy_types(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_numpy_types(item) for item in obj]
                return obj
            
            json_data = convert_numpy_types(json_data)
            
            report_path = output_dir / "analysis_report.json"
            with open(report_path, 'w') as f:
                json.dump(json_data, f, indent=2)
            logging.info(f"JSON report saved to {report_path}")
        
        elif args.format == 'tsv':
            # Create TSV with key statistics
            tsv_lines = ["cluster_file\tn_sequences\tn_distances\tP5\tP25\tP50\tP75\tP95\tmean\tstd"]
            
            for result in cluster_results:
                if result['n_distances'] > 0:
                    distances = result['distances']
                    line = f"{result['filename']}\t{result['n_sequences']}\t{result['n_distances']}"
                    for p in ['P5', 'P25', 'P50', 'P75', 'P95']:
                        line += f"\t{result['percentiles'][p]:.6f}"
                    line += f"\t{np.mean(distances):.6f}\t{np.std(distances):.6f}"
                else:
                    line = f"{result['filename']}\t{result['n_sequences']}\t0\tNA\tNA\tNA\tNA\tNA\tNA\tNA"
                tsv_lines.append(line)
            
            report_path = output_dir / "analysis_report.tsv"
            with open(report_path, 'w') as f:
                f.write('\n'.join(tsv_lines))
            logging.info(f"TSV report saved to {report_path}")
        
        logging.info("Analysis complete!")
        
    except KeyboardInterrupt:
        logging.info("Analysis interrupted by user")
        sys.exit(1)
    except Exception as e:
        logging.error(f"Analysis failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()