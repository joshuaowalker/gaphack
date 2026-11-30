"""
Utility functions for gapHACk.

This module provides helper functions for sequence processing and distance calculations.
"""

import numpy as np
from dataclasses import dataclass
from typing import Callable, List, Tuple, Optional, Literal, Dict
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
import logging
from tqdm import tqdm
import hashlib
from itertools import islice
import subprocess
import tempfile
import os


def load_sequences_from_fasta(fasta_path: str) -> Tuple[List[str], List[str], Dict[str, str]]:
    """
    Load sequences from a FASTA file.
    
    Args:
        fasta_path: Path to the FASTA file
        
    Returns:
        Tuple of (sequences, headers, header_mapping) where:
        - sequences is a list of DNA strings
        - headers is a list of sequence identifiers  
        - header_mapping is a dict from sequence ID to full header (ID + description)
    """
    sequences = []
    headers = []
    header_mapping = {}
    
    try:
        for record in SeqIO.parse(fasta_path, "fasta"):
            sequences.append(str(record.seq).upper())
            seq_id = record.id
            headers.append(seq_id)
            
            # Preserve full header: ID + description if present
            full_header = record.description if record.description else record.id
            header_mapping[seq_id] = full_header
    except Exception as e:
        logging.error(f"Error reading FASTA file: {e}")
        raise
    
    return sequences, headers, header_mapping


def orient_sequences(sequences: List[str], headers: List[str],
                     organism: str = "F") -> Tuple[List[str], List[str], List[str]]:
    """Orient sequences to consistent strand using pyitsx HMM-based detection.

    Args:
        sequences: List of DNA sequences
        headers: List of sequence identifiers
        organism: ITSx organism group code (default "F" for Fungi)

    Returns:
        Tuple of (oriented_sequences, oriented_headers, warnings) where
        warnings lists any discarded chimeric/failed sequences.
    """
    try:
        import pyitsx
    except ImportError:
        raise ImportError(
            "pyitsx is required for sequence orientation but is not installed. "
            "Install with: pip install pyitsx\n"
            "ITSx HMM profiles must also be available (install ITSx or set PYITSX_HMM_DIR)."
        )

    try:
        db = pyitsx.ProfileDB(organism=organism)
    except Exception as e:
        raise RuntimeError(
            f"Failed to initialize pyitsx ProfileDB for organism '{organism}': {e}\n"
            "Ensure ITSx is installed and HMM profiles are accessible."
        ) from e

    logging.info(f"Orienting {len(sequences)} sequences using pyitsx (organism={organism})...")

    seq_tuples = list(zip(headers, sequences))
    results = pyitsx.orient(seq_tuples, db)

    header_to_idx = {h: i for i, h in enumerate(headers)}
    oriented_sequences = []
    oriented_headers = []
    warnings = []
    reverse_complemented = 0
    already_correct = 0
    failed = 0
    chimeric = 0

    for result in results:
        seq_id = result.seq_id
        idx = header_to_idx[seq_id]

        if result.chimeric:
            chimeric += 1
            warnings.append(f"Chimeric sequence discarded: {seq_id}")
            continue
        elif result.strand is None:
            failed += 1
            warnings.append(f"Orientation failed (discarded): {seq_id}")
            continue
        elif result.strand == pyitsx.Strand.MINUS:
            oriented_sequences.append(str(Seq(sequences[idx]).reverse_complement()))
            oriented_headers.append(seq_id)
            reverse_complemented += 1
        else:
            oriented_sequences.append(sequences[idx])
            oriented_headers.append(seq_id)
            already_correct += 1

    logging.info(f"Orientation complete: {already_correct} kept, "
                f"{reverse_complemented} reverse-complemented, "
                f"{failed} failed, {chimeric} chimeric")

    return oriented_sequences, oriented_headers, warnings


def load_sequences_with_deduplication(fasta_path: str) -> Tuple[List[str], List[str], Dict[str, List[str]]]:
    """
    Load sequences from a FASTA file with content-based deduplication.

    Args:
        fasta_path: Path to the FASTA file

    Returns:
        Tuple of (unique_sequences, hash_ids, hash_to_headers_map) where:
        - unique_sequences is a list of deduplicated DNA strings
        - hash_ids is a list of hash identifiers for each unique sequence
        - hash_to_headers_map is a dict from hash_id to list of original headers
    """
    sequence_to_hash = {}  # normalized_seq -> hash_id
    unique_sequences = []
    hash_to_headers = {}   # hash_id -> [original_header1, original_header2, ...]

    try:
        for record in SeqIO.parse(fasta_path, "fasta"):
            # Normalize sequence (uppercase, strip whitespace)
            normalized_seq = str(record.seq).upper().strip()

            # Create deterministic hash for sequence content
            if normalized_seq not in sequence_to_hash:
                # Use SHA-256 for a robust hash, truncated to 16 chars for readability
                seq_hash = hashlib.sha256(normalized_seq.encode()).hexdigest()[:16]
                hash_id = f"seq_{seq_hash}"

                # Handle hash collisions (extremely unlikely but robust)
                collision_counter = 1
                base_hash_id = hash_id
                while hash_id in hash_to_headers:
                    hash_id = f"{base_hash_id}_{collision_counter}"
                    collision_counter += 1

                sequence_to_hash[normalized_seq] = hash_id
                unique_sequences.append(normalized_seq)
                hash_to_headers[hash_id] = []

            # Add this header to the hash mapping
            hash_id = sequence_to_hash[normalized_seq]

            # Preserve full header: ID + description if present
            full_header = record.description if record.description else record.id
            hash_to_headers[hash_id].append(full_header)

    except Exception as e:
        logging.error(f"Error reading FASTA file: {e}")
        raise

    # Create list of hash_ids in same order as unique_sequences
    hash_ids = [sequence_to_hash[seq] for seq in unique_sequences]

    # Log deduplication statistics
    total_sequences = sum(len(headers) for headers in hash_to_headers.values())
    duplicates = total_sequences - len(unique_sequences)
    if duplicates > 0:
        logging.info(f"Deduplicated {total_sequences} sequences to {len(unique_sequences)} unique sequences "
                    f"({duplicates} duplicates removed)")

    return unique_sequences, hash_ids, hash_to_headers


def run_spoa_msa(sequences: List[str]) -> Optional[List[str]]:
    """Run SPOA to create multiple sequence alignment.

    Args:
        sequences: List of DNA sequences

    Returns:
        List of aligned sequences (with gaps) in same order as input, or None if SPOA fails
    """
    if not sequences:
        return None

    with tempfile.NamedTemporaryFile(mode='w', suffix='.fasta', delete=False) as temp_input:
        try:
            # Write sequences to temporary file with simple numeric IDs
            seq_records = [
                SeqRecord(Seq(seq), id=str(i), description="")
                for i, seq in enumerate(sequences)
            ]
            SeqIO.write(seq_records, temp_input, "fasta")
            temp_input.flush()

            # Local alignment with SPOA default (convex) gap penalties.
            # Local (-l 0) because input sequences may have ragged edges from
            # different primers or mixed loci (e.g., ITS2 vs full ITS).
            # Default penalties (m5 n-4 g-8 e-6 q-10 c-4), as in the tools this is
            # used with; the 2026-08-21 gap-scoring benchmark
            # showed identical partitions vs linear on every labeled set with
            # 2-4x better per-pair fidelity in the decision zone.
            result = subprocess.run(
                ['spoa', temp_input.name,
                 '-r', '2',   # FASTA alignment output
                 '-l', '0',   # local alignment (Smith-Waterman)
                 ],
                capture_output=True,
                text=True,
                check=True
            )

            # Parse aligned sequences from SPOA output
            aligned_sequences = {}
            lines = result.stdout.strip().split('\n')
            current_id = None
            current_seq = []

            for line in lines:
                if line.startswith('>'):
                    if current_id is not None and not current_id.startswith('Consensus'):
                        aligned_sequences[current_id] = ''.join(current_seq)
                    current_id = line[1:].strip()
                    current_seq = []
                elif line.strip():
                    current_seq.append(line.strip())

            # Add the last sequence (skip if consensus)
            if current_id is not None and not current_id.startswith('Consensus'):
                aligned_sequences[current_id] = ''.join(current_seq)

            # Return sequences in original order
            result_sequences = []
            for i in range(len(sequences)):
                if str(i) in aligned_sequences:
                    result_sequences.append(aligned_sequences[str(i)])
                else:
                    logging.warning(f"SPOA did not return alignment for sequence {i}")
                    return None

            return result_sequences

        except subprocess.CalledProcessError as e:
            logging.warning(f"SPOA alignment failed: {e}")
            return None
        except Exception as e:
            logging.warning(f"Error running SPOA: {e}")
            return None
        finally:
            # Clean up temporary file
            if os.path.exists(temp_input.name):
                os.unlink(temp_input.name)


def replace_terminal_gaps(aligned_sequences: List[str]) -> List[str]:
    """Replace leading and trailing '-' gaps with '.' to mark terminal gaps.

    Args:
        aligned_sequences: List of aligned sequences with gap characters

    Returns:
        List of sequences with terminal gaps marked as '.'
    """
    processed = []

    for seq in aligned_sequences:
        seq_list = list(seq)

        # Find first non-gap character
        first_base = None
        for i, char in enumerate(seq_list):
            if char != '-':
                first_base = i
                break

        # Find last non-gap character
        last_base = None
        for i in range(len(seq_list) - 1, -1, -1):
            if seq_list[i] != '-':
                last_base = i
                break

        # Replace leading gaps with '.'
        if first_base is not None:
            for i in range(first_base):
                if seq_list[i] == '-':
                    seq_list[i] = '.'

        # Replace trailing gaps with '.'
        if last_base is not None:
            for i in range(last_base + 1, len(seq_list)):
                if seq_list[i] == '-':
                    seq_list[i] = '.'

        processed.append(''.join(seq_list))

    return processed


# Coverage threshold for alignment trimming
MSA_COVERAGE_THRESHOLD = 0.5


class MSAAlignmentError(Exception):
    """Raised when MSA alignment processing fails."""
    pass


@dataclass
class MSADistanceResult:
    """Result of MSA-based distance calculation.

    Attributes:
        distance_normalized: Distance using global normalization length
                            (mismatches / median_sequence_length). Used by clustering.
        distance_pairwise: Distance using pairwise overlap length
                          (mismatches / pairwise_overlap). Comparable to BLAST.
        mismatches: Number of adjusted mismatches found
        pairwise_overlap: Length of the pairwise overlap region
        is_valid: Whether the distance calculation succeeded
    """
    distance_normalized: float
    distance_pairwise: float
    mismatches: int
    pairwise_overlap: int
    is_valid: bool = True


def trim_alignment_by_coverage(aligned_sequences: List[str],
                               coverage_threshold: float = MSA_COVERAGE_THRESHOLD) -> List[str]:
    """Trim alignment to region where sufficient sequences have data.

    Finds the leftmost and rightmost positions where at least
    coverage_threshold fraction of sequences have non-terminal-gap
    characters (bases or internal gaps '-'), then trims all sequences
    to this region. Terminal gaps ('.' characters) indicate missing data.

    This addresses issues where different noisy sequence tails cause
    SPOA to open large gaps, which penalizes pairwise distances between
    sequences with different tail patterns.

    Args:
        aligned_sequences: List of aligned sequences with terminal gaps marked as '.'
        coverage_threshold: Minimum fraction of sequences that must have data at
                          a position for it to be included (default: 0.5)

    Returns:
        Trimmed aligned sequences

    Raises:
        MSAAlignmentError: If no positions meet the coverage threshold
    """
    if not aligned_sequences:
        raise MSAAlignmentError("Cannot trim empty alignment")

    n_sequences = len(aligned_sequences)
    alignment_length = len(aligned_sequences[0])
    min_coverage = int(coverage_threshold * n_sequences)

    # Count sequences with data (non-terminal-gap) at each position
    coverage_counts = []
    for pos in range(alignment_length):
        count = sum(1 for seq in aligned_sequences if seq[pos] != '.')
        coverage_counts.append(count)

    # Find first position that meets threshold
    first_valid = None
    for pos in range(alignment_length):
        if coverage_counts[pos] >= min_coverage:
            first_valid = pos
            break

    # Find last position that meets threshold
    last_valid = None
    for pos in range(alignment_length - 1, -1, -1):
        if coverage_counts[pos] >= min_coverage:
            last_valid = pos
            break

    # Check if we found a valid region
    if first_valid is None or last_valid is None or first_valid > last_valid:
        raise MSAAlignmentError(
            f"No alignment region with >={coverage_threshold:.0%} coverage found. "
            f"Alignment has {n_sequences} sequences with {alignment_length}bp length, "
            f"requiring >={min_coverage} sequences with data at each position. "
            f"This indicates extremely divergent sequences with insufficient overlap."
        )

    # Trim all sequences to the valid region
    trimmed_sequences = [seq[first_valid:last_valid + 1] for seq in aligned_sequences]

    # Log trimming information
    original_length = alignment_length
    trimmed_length = last_valid - first_valid + 1
    left_trim = first_valid
    right_trim = original_length - last_valid - 1

    logging.debug(
        f"Trimmed alignment from {original_length}bp to {trimmed_length}bp "
        f"({original_length - trimmed_length}bp removed: "
        f"{left_trim}bp left, {right_trim}bp right) "
        f"using {coverage_threshold:.0%} coverage threshold"
    )

    return trimmed_sequences


# Byte values of the two gap characters used in processed alignments
_TERMINAL_GAP = ord('.')
_INDEL_GAP = ord('-')


def _filter_msa_positions_python(seq1_aligned: str, seq2_aligned: str) -> Tuple[str, str]:
    """Reference implementation of filter_msa_positions (one position at a time)."""
    cleaned_seq1 = []
    cleaned_seq2 = []

    for i in range(len(seq1_aligned)):
        # Skip if either has terminal gap
        if seq1_aligned[i] == '.' or seq2_aligned[i] == '.':
            continue
        # Skip if both have indel gaps
        if seq1_aligned[i] == '-' and seq2_aligned[i] == '-':
            continue

        cleaned_seq1.append(seq1_aligned[i])
        cleaned_seq2.append(seq2_aligned[i])

    return ''.join(cleaned_seq1), ''.join(cleaned_seq2)


def filter_msa_positions(seq1_aligned: str, seq2_aligned: str) -> Tuple[str, str]:
    """Remove positions unsuitable for pairwise scoring from MSA.

    Removes positions where:
    - Either sequence has a terminal gap ('.') - represents missing data
    - Both sequences have indel gaps ('-') - no information to compare

    Args:
        seq1_aligned: First aligned sequence (with gaps)
        seq2_aligned: Second aligned sequence (with gaps)

    Returns:
        Tuple of (cleaned_seq1, cleaned_seq2) ready for scoring
    """
    # This runs once per sequence pair, so it is done as a single vectorized mask
    # rather than a per-character Python loop. Anything the fast path cannot
    # represent (non-ASCII input, unequal lengths) goes to the reference loop.
    if len(seq1_aligned) == len(seq2_aligned):
        try:
            a = np.frombuffer(seq1_aligned.encode('ascii'), dtype=np.uint8)
            b = np.frombuffer(seq2_aligned.encode('ascii'), dtype=np.uint8)
        except UnicodeEncodeError:
            pass
        else:
            keep = ((a != _TERMINAL_GAP) & (b != _TERMINAL_GAP) &
                    ((a != _INDEL_GAP) | (b != _INDEL_GAP)))
            return a[keep].tobytes().decode('ascii'), b[keep].tobytes().decode('ascii')

    return _filter_msa_positions_python(seq1_aligned, seq2_aligned)


# One mismatch counter per homopolymer threshold
_mismatch_counters: Dict[int, Callable[[str, str], int]] = {}


def _get_mismatch_counter(hp_normalize_min_length: int) -> Callable[[str, str], int]:
    """Return a function (seq1_clean, seq2_clean) -> adjusted mismatch count.

    Uses the standardized MycoBLAST-style adjustment parameters:
    end_skip=0, all normalizations=True, max_repeat=1, plus the given
    homopolymer threshold (adjusted-identity's hp_normalize_min_length).

    Distance calculation only needs the mismatch count, so it uses
    adjusted_identity.score_alignment_metrics() (adjusted-identity 0.2.10+), which
    returns the same metrics as score_alignment() without building the annotated
    alignment strings.
    """
    counter = _mismatch_counters.get(hp_normalize_min_length)
    if counter is not None:
        return counter

    try:
        import adjusted_identity
    except ImportError:
        raise ImportError(
            "adjusted-identity package is required. "
            "Install it with: pip install adjusted-identity"
        )

    score_metrics = getattr(adjusted_identity, 'score_alignment_metrics', None)
    if score_metrics is None:
        raise ImportError(
            "adjusted-identity 0.2.10 or later is required (score_alignment_metrics). "
            "Upgrade it with: pip install --upgrade adjusted-identity"
        )

    params = adjusted_identity.AdjustmentParams(
        end_skip_distance=0,
        normalize_homopolymers=True,
        handle_iupac_overlap=True,
        normalize_indels=True,
        max_repeat_motif_length=1,
        hp_normalize_min_length=hp_normalize_min_length
    )

    def count_mismatches(seq1_clean: str, seq2_clean: str) -> int:
        return score_metrics(seq1_clean, seq2_clean, params).mismatches

    _mismatch_counters[hp_normalize_min_length] = count_mismatches
    return count_mismatches


def _read_int_env(name: str, default: int) -> int:
    """Read a non-negative integer setting from the environment."""
    try:
        return max(0, int(os.environ.get(name, default)))
    except ValueError:
        logging.warning(f"Ignoring invalid {name}={os.environ.get(name)!r}; using {default}")
        return default


class PairScoreCache:
    """Bounded cache of pairwise scoring results, keyed by the aligned pair.

    For a pair of aligned sequences, the scored overlap and the adjusted mismatch
    count depend only on the two aligned strings and the homopolymer threshold (the
    other adjustment parameters are fixed), so keys are (seq1_aligned, seq2_aligned,
    hp_normalize_min_length) and a result is reused whenever the same pair is scored
    again with the same threshold. That happens a lot: refinement rebuilds the same alignments on every
    iteration (cluster medoids, converging scopes), and analysis repeats the
    alignment of an unchanged set of sequences.

    Keys hold references to the aligned strings rather than copies, so an entry
    costs little beyond the alignment it came from. When full, the oldest quarter
    of the entries is dropped.

    Each value is (overlap_len, mismatches); mismatches is None when the pair has
    been filtered but not (successfully) scored.
    """

    def __init__(self, max_entries: int):
        self.max_entries = max_entries
        self._entries: Dict[Tuple[str, str, int], Tuple[int, Optional[int]]] = {}
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: Tuple[str, str, int]) -> bool:
        return key in self._entries

    def get(self, key: Tuple[str, str, int]) -> Optional[Tuple[int, Optional[int]]]:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
        else:
            self.hits += 1
        return entry

    def put(self, key: Tuple[str, str, int], overlap_len: int, mismatches: Optional[int]) -> None:
        if self.max_entries <= 0:
            return
        if key not in self._entries and len(self._entries) >= self.max_entries:
            # dicts iterate in insertion order, so these are the oldest entries
            for old_key in list(islice(self._entries, max(1, self.max_entries // 4))):
                del self._entries[old_key]
        self._entries[key] = (overlap_len, mismatches)

    def clear(self) -> None:
        self._entries.clear()
        self.hits = 0
        self.misses = 0


# Process-wide cache used by compute_msa_distance_detailed().
# GAPHACK_PAIR_CACHE_SIZE sets the maximum number of pairs kept (0 disables it).
pair_score_cache = PairScoreCache(_read_int_env("GAPHACK_PAIR_CACHE_SIZE", 200_000))


def compute_msa_distance_detailed(seq1_aligned: str, seq2_aligned: str,
                                   original_len1: Optional[int] = None,
                                   original_len2: Optional[int] = None,
                                   normalization_length: Optional[int] = None,
                                   hp_normalize_min_length: int = 6,
                                   use_cache: bool = True) -> MSADistanceResult:
    """Compute distance between two sequences from an MSA, returning detailed results.

    Uses standardized MycoBLAST-style adjustment parameters to score a
    pre-existing alignment. Returns both normalized and pairwise distances.

    Args:
        seq1_aligned: First aligned sequence (with gaps: '-' and '.')
        seq2_aligned: Second aligned sequence (with gaps: '-' and '.')
        original_len1: Length of first original sequence (before alignment).
                      If not provided, will be calculated from aligned sequence.
        original_len2: Length of second original sequence (before alignment).
                      If not provided, will be calculated from aligned sequence.
        normalization_length: Length to use for normalized distance (typically
                             median sequence length in MSA). Required.
        hp_normalize_min_length: adjusted-identity's homopolymer threshold: length
                             differences in shorter runs count as edits.
        use_cache: Look the pair up in, and add it to, ``pair_score_cache``. Right for rows
                   of a shared alignment, where the same strings come back. Pass False for
                   a pair aligned on its own: its two rows exist nowhere else, so the cache
                   could never hit and would only keep them alive. The result is the same
                   either way.

    Returns:
        MSADistanceResult with both distance metrics, or invalid result if
        alignment failed (insufficient overlap or no scoreable positions)
    """
    # Minimum overlap fraction required for valid alignment
    MIN_OVERLAP_FRACTION = 0.5

    # Invalid result for failure cases
    def invalid_result():
        return MSADistanceResult(
            distance_normalized=np.nan,
            distance_pairwise=np.nan,
            mismatches=0,
            pairwise_overlap=0,
            is_valid=False
        )

    count_mismatches = _get_mismatch_counter(hp_normalize_min_length)

    # Calculate original sequence lengths if not provided
    # Original length = count of non-gap characters (excluding both '.' and '-')
    if original_len1 is None:
        original_len1 = sum(1 for c in seq1_aligned if c not in ['.', '-'])
    if original_len2 is None:
        original_len2 = sum(1 for c in seq2_aligned if c not in ['.', '-'])

    # Handle empty sequences
    if original_len1 == 0 or original_len2 == 0:
        logging.debug("Empty sequence detected in MSA alignment")
        return invalid_result()

    # Reuse the result if this exact aligned pair has been scored before (with the same
    # homopolymer threshold, which changes the mismatch count)
    cache_key = (seq1_aligned, seq2_aligned, hp_normalize_min_length)
    cached = pair_score_cache.get(cache_key) if use_cache else None
    if cached is not None:
        overlap_len, mismatches = cached
        seq1_clean = seq2_clean = None
    else:
        # Filter positions unsuitable for scoring
        seq1_clean, seq2_clean = filter_msa_positions(seq1_aligned, seq2_aligned)
        overlap_len = len(seq1_clean)
        mismatches = None
        if use_cache:
            pair_score_cache.put(cache_key, overlap_len, None)

    # Check minimum overlap - must be ≥50% of the shorter sequence
    min_required_overlap = min(original_len1, original_len2) * MIN_OVERLAP_FRACTION
    if overlap_len < min_required_overlap:
        logging.debug(
            f"Insufficient overlap: {overlap_len}bp < {min_required_overlap:.0f}bp "
            f"(original lengths: {original_len1}bp, {original_len2}bp)"
        )
        return invalid_result()

    if overlap_len == 0:
        # No positions to score (should be caught by min_required_overlap check, but defensive)
        return invalid_result()

    if mismatches is None:
        if seq1_clean is None:
            seq1_clean, seq2_clean = filter_msa_positions(seq1_aligned, seq2_aligned)
        try:
            # Score the pre-aligned sequences (MycoBLAST-style adjusted mismatch count)
            mismatches = count_mismatches(seq1_clean, seq2_clean)
        except Exception as e:
            logging.warning(f"Alignment scoring failed: {e}")
            return invalid_result()
        if use_cache:
            pair_score_cache.put(cache_key, overlap_len, mismatches)

    # Calculate both distance metrics
    if normalization_length is not None and normalization_length > 0:
        distance_normalized = mismatches / normalization_length
    else:
        # Fallback to pairwise if no normalization length
        distance_normalized = mismatches / overlap_len

    distance_pairwise = mismatches / overlap_len

    return MSADistanceResult(
        distance_normalized=distance_normalized,
        distance_pairwise=distance_pairwise,
        mismatches=mismatches,
        pairwise_overlap=overlap_len,
        is_valid=True
    )


def compute_msa_distance(seq1_aligned: str, seq2_aligned: str,
                         original_len1: Optional[int] = None,
                         original_len2: Optional[int] = None,
                         normalization_length: Optional[int] = None,
                         hp_normalize_min_length: int = 6) -> float:
    """Compute distance between two sequences from an MSA.

    Uses standardized MycoBLAST-style adjustment parameters to score a
    pre-existing alignment.

    Distance is normalized using median sequence length from the MSA to ensure
    consistent scaling when comparing sequences of different lengths (e.g.,
    full ITS vs ITS2-only sequences).

    Args:
        seq1_aligned: First aligned sequence (with gaps: '-' and '.')
        seq2_aligned: Second aligned sequence (with gaps: '-' and '.')
        original_len1: Length of first original sequence (before alignment).
                      If not provided, will be calculated from aligned sequence.
        original_len2: Length of second original sequence (before alignment).
                      If not provided, will be calculated from aligned sequence.
        normalization_length: Length to use for distance normalization (typically
                             median sequence length in MSA). If not provided,
                             uses pairwise overlap (legacy behavior).

    Returns:
        Distance value (edits / normalization_length), or np.nan if alignment failed
        (insufficient overlap or no scoreable positions)
    """
    result = compute_msa_distance_detailed(
        seq1_aligned, seq2_aligned,
        original_len1, original_len2,
        normalization_length,
        hp_normalize_min_length
    )

    if not result.is_valid:
        return np.nan

    return result.distance_normalized


def spoa_failure_reasons() -> str:
    """What may have gone wrong when run_spoa_msa returned nothing, for an error message."""
    import shutil
    if shutil.which('spoa') is None:
        return ("the spoa program was not found on the PATH. Install SPOA "
                "(for example: conda install -c bioconda spoa)")
    return ("this could be due to: empty sequence list, extremely divergent sequences, "
            "SPOA subprocess error, or incomplete alignment output")


DISTANCE_METHODS = ("affine", "spoa")


def check_distance_method(distance_method: str) -> str:
    """The method, or a ValueError that names the two there are."""
    if distance_method not in DISTANCE_METHODS:
        raise ValueError(f"Unknown distance method {distance_method!r}: use 'affine' (every pair "
                         f"aligned on its own, the default) or 'spoa' (one alignment of all sequences)")
    return distance_method


# With fewer pairs than this, starting worker processes costs more than it saves
PAIRS_WORTH_A_POOL = 300


def _pairwise_distance_matrix(sequences: List[str], show_progress: bool,
                              hp_normalize_min_length: int, num_threads: Optional[int],
                              normalization_length: Optional[int] = None) -> np.ndarray:
    """All context-free pairwise distances of the sequences (see refine_distances)."""
    from .refine_distances import PairwiseDistanceStore

    n = len(sequences)
    distance_matrix = np.zeros((n, n))
    if n < 2:
        return distance_matrix

    rows, columns = np.triu_indices(n, k=1)
    total = len(rows)
    in_process = num_threads == 0 or total < PAIRS_WORTH_A_POOL
    store = PairwiseDistanceStore([str(i) for i in range(n)], sequences, hp_normalize_min_length,
                                  workers=num_threads or None, in_process=in_process,
                                  length=normalization_length)
    where = "in this process" if in_process else f"on {store.workers} worker processes"
    logging.info(f"Aligning every pair of {n} sequences ({store.n_rows} distinct) {where}; "
                 f"normalization length (median): {store.length}bp")

    pbar = None
    if show_progress:
        pbar = tqdm(total=total, desc="Calculating pairwise distances", unit=" comparisons")
    try:
        # In batches, only so that progress can be shown
        batch = max(1000, total // 50)
        for start in range(0, total, batch):
            stop = min(start + batch, total)
            distance_matrix[rows[start:stop], columns[start:stop]] = store.pair_distances(
                rows[start:stop], columns[start:stop])
            if pbar:
                pbar.update(stop - start)
    finally:
        store.close()
        if pbar:
            pbar.close()

    distance_matrix[columns, rows] = distance_matrix[rows, columns]
    return distance_matrix


def calculate_distance_matrix(sequences: List[str],
                            show_progress: bool = True,
                            hp_normalize_min_length: int = 6,
                            distance_method: str = "affine",
                            num_threads: Optional[int] = 0,
                            normalization_length: Optional[int] = None) -> np.ndarray:
    """
    Calculate the pairwise distance matrix for sequences.

    By default every pair is aligned on its own (``distance_method="affine"``: an affine-gap
    pairwise alignment with free end gaps), so a pair's distance does not depend on the other
    sequences or on their order. It is the distance of every gapHACk tool, and needs no
    external program. It costs a few milliseconds per pair of full ITS sequences.

    ``distance_method="spoa"`` reads all distances from one SPOA multiple sequence alignment
    instead, as releases before 0.8.0 did: far cheaper, but the distances depend on which
    sequences are aligned together and on their order, and SPOA must be installed.

    Both use standardized MycoBLAST-style adjustment parameters and divide the adjusted
    mismatches by the median sequence length. A pair that cannot be scored is NaN.

    Args:
        sequences: List of DNA sequences as strings
        show_progress: Whether to show progress bar for distance calculations
        hp_normalize_min_length: Shortest homopolymer run whose length differences are ignored
        distance_method: "affine" (default) or "spoa"
        num_threads: Worker processes for the pairwise alignments. 0 (default) aligns in
            this process; None uses every core; N uses N. Worker processes need the calling
            script to have a ``__main__`` guard (macOS and Windows). Ignored for "spoa".
        normalization_length: Divide the mismatches by this instead of the median length of
            ``sequences``, to put a subset's distances on the scale of the whole set

    Returns:
        Numpy array of pairwise distances (n x n)

    Raises:
        ValueError: If the distance method is not one of the two
        RuntimeError: If SPOA fails to create multiple sequence alignment
    """
    if check_distance_method(distance_method) == "affine":
        return _pairwise_distance_matrix(sequences, show_progress, hp_normalize_min_length, num_threads,
                                         normalization_length)

    n = len(sequences)
    distance_matrix = np.zeros((n, n))

    # Use SPOA for MSA-based distance calculation
    logging.info("Creating MSA using SPOA for distance calculation...")
    aligned_sequences = run_spoa_msa(sequences)

    if aligned_sequences is None:
        raise RuntimeError(
            f"Failed to create multiple sequence alignment for {n} sequences using SPOA: "
            f"{spoa_failure_reasons()}."
        )

    # Successfully created MSA
    logging.info(f"SPOA alignment successful for {n} sequences")

    # Replace terminal gaps with '.'
    aligned_sequences = replace_terminal_gaps(aligned_sequences)

    # Trim alignment to region with sufficient coverage
    aligned_sequences = trim_alignment_by_coverage(aligned_sequences)

    # Compute median sequence length for distance normalization
    sequence_lengths = [len(seq) for seq in sequences]
    if normalization_length is None:
        normalization_length = int(np.median(sequence_lengths))
    logging.info(
        f"MSA normalization length: {normalization_length}bp "
        f"(range: {min(sequence_lengths)}-{max(sequence_lengths)}bp)"
    )

    # Calculate total number of comparisons for progress bar
    total_comparisons = (n * (n - 1)) // 2

    # Create progress bar if requested
    pbar = None
    if show_progress and total_comparisons > 0:
        pbar = tqdm(total=total_comparisons,
                    desc="Calculating MSA-based distances",
                    unit=" comparisons")

    # Compute pairwise distances from MSA
    for i in range(n):
        for j in range(i + 1, n):
            dist = compute_msa_distance(
                aligned_sequences[i],
                aligned_sequences[j],
                original_len1=len(sequences[i]),
                original_len2=len(sequences[j]),
                normalization_length=normalization_length,
                hp_normalize_min_length=hp_normalize_min_length
            )
            distance_matrix[i, j] = dist
            distance_matrix[j, i] = dist
            if pbar:
                pbar.update(1)

    if pbar:
        pbar.close()

    return distance_matrix




def format_cluster_output(clusters: List[List[int]], 
                         singletons: List[int],
                         headers: Optional[List[str]] = None) -> str:
    """
    Format clustering results for output.
    
    Args:
        clusters: List of clusters, each containing sequence indices
        singletons: List of singleton sequence indices
        headers: Optional list of sequence headers/names
        
    Returns:
        Formatted string representation of clusters
    """
    output_lines = []
    
    # Format clusters
    for i, cluster in enumerate(clusters, 1):
        cluster_members = []
        for idx in cluster:
            if headers:
                cluster_members.append(headers[idx])
            else:
                cluster_members.append(f"seq_{idx}")
        
        output_lines.append(f"Cluster {i} ({len(cluster)} sequences):")
        for member in cluster_members:
            output_lines.append(f"  - {member}")
    
    # Format singletons
    if singletons:
        output_lines.append(f"\nSingletons ({len(singletons)} sequences):")
        for idx in singletons:
            if headers:
                output_lines.append(f"  - {headers[idx]}")
            else:
                output_lines.append(f"  - seq_{idx}")
    
    return "\n".join(output_lines)


def save_clusters_to_file(clusters: List[List[int]], 
                         singletons: List[int],
                         output_path: str,
                         headers: Optional[List[str]] = None,
                         sequences: Optional[List[str]] = None,
                         format: str = "fasta",
                         singleton_label: str = "singleton"):
    """
    Save clustering results to files.
    
    Args:
        clusters: List of clusters, each containing sequence indices
        singletons: List of singleton sequence indices
        output_path: Path to output file (or base path for FASTA format)
        headers: Optional list of sequence headers/names
        sequences: Optional list of sequences (required for FASTA format)
        format: Output format ("fasta", "tsv", or "text")
        singleton_label: Label for singleton sequences ("singleton" or "unclustered")
    """
    if format == "fasta":
        # FASTA format: create one file per cluster and one for singletons
        if sequences is None:
            raise ValueError("Sequences are required for FASTA format output")
        
        from pathlib import Path
        from Bio import SeqIO
        from Bio.Seq import Seq
        from Bio.SeqRecord import SeqRecord
        
        # Get base path without extension
        output_base = Path(output_path)
        if output_base.suffix.lower() == '.fasta' or output_base.suffix.lower() == '.fa':
            output_base = output_base.with_suffix('')
        
        # Calculate padding width based on number of clusters
        total_clusters = len(clusters) + (1 if singletons else 0)  # +1 for singletons file
        pad_width = max(3, len(str(total_clusters)))  # At least 3 digits
        
        # Write each cluster to a separate FASTA file
        for cluster_idx, cluster in enumerate(clusters, 1):
            cluster_name = f"cluster_{str(cluster_idx).zfill(pad_width)}"
            cluster_file = f"{output_base}.{cluster_name}.fasta"
            
            records = []
            for seq_idx in cluster:
                header = headers[seq_idx] if headers else f"seq_{seq_idx}"
                # Add cluster info to header
                record = SeqRecord(
                    Seq(sequences[seq_idx]),
                    id=header,
                    description=f"{cluster_name}"
                )
                records.append(record)
            
            with open(cluster_file, 'w') as f:
                SeqIO.write(records, f, "fasta-2line")
            
            logging.debug(f"Wrote {len(records)} sequences to {cluster_file}")
        
        # Write singletons/unclustered to a separate file
        if singletons:
            singleton_file = f"{output_base}.{singleton_label}s.fasta"
            records = []
            for seq_idx in singletons:
                header = headers[seq_idx] if headers else f"seq_{seq_idx}"
                record = SeqRecord(
                    Seq(sequences[seq_idx]),
                    id=header,
                    description=singleton_label
                )
                records.append(record)
            
            with open(singleton_file, 'w') as f:
                SeqIO.write(records, f, "fasta-2line")
            
            logging.debug(f"Wrote {len(records)} {singleton_label} sequences to {singleton_file}")
    
    elif format == "tsv":
        # Tab-separated format: sequence_id<tab>cluster_id
        with open(output_path, 'w') as f:
            f.write("sequence_id\tcluster_id\n")
            
            # Write clusters
            for cluster_id, cluster in enumerate(clusters, 1):
                for idx in cluster:
                    seq_id = headers[idx] if headers else f"seq_{idx}"
                    f.write(f"{seq_id}\tcluster_{cluster_id}\n")
            
            # Write singletons/unclustered
            for idx in singletons:
                seq_id = headers[idx] if headers else f"seq_{idx}"
                f.write(f"{seq_id}\t{singleton_label}\n")
    
    else:  # text format
        output_text = format_cluster_output(clusters, singletons, headers)
        with open(output_path, 'w') as f:
            f.write(output_text)


def thread_count(value: str) -> int:
    """argparse type of -t / --threads: a whole number, 0 or more."""
    import argparse
    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a whole number")
    if count < 0:
        raise argparse.ArgumentTypeError(f"{value!r} must be 0 or more")
    return count


def validate_sequences(sequences: List[str]) -> Tuple[bool, List[str]]:
    """
    Validate DNA sequences.
    
    Args:
        sequences: List of DNA sequences
        
    Returns:
        Tuple of (is_valid, error_messages)
    """
    # Include IUPAC ambiguous nucleotide codes
    valid_bases = set('ATCGNRYKMSWBDHV-')
    errors = []
    
    if not sequences:
        return False, ["No sequences provided"]
    
    for i, seq in enumerate(sequences):
        if not seq:
            errors.append(f"Sequence {i+1} is empty")
            continue
        
        invalid_chars = set(seq.upper()) - valid_bases
        if invalid_chars:
            errors.append(f"Sequence {i+1} contains invalid characters: {invalid_chars}")
    
    return len(errors) == 0, errors