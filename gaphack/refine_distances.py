"""Context-free pairwise distances, the default of every gapHACk tool.

With one SPOA alignment of a set of sequences, the distance between two of them depends on
which other sequences are in the set and on their order. Here a pair's distance depends only
on the two sequences: an affine-gap pairwise alignment with free end gaps, scored by gaphack's
usual MSA path (adjusted-identity metrics, adjusted mismatches / whole-set median length).
``score_pair`` is that one definition. ``PairwiseDistanceStore`` (this module) and
``PairwiseDistanceProvider`` (distance_providers) both go through it.

In the store, pairs are computed on demand and kept in a sparse table, since refinement
touches only about 2% of all pairs. Identical sequences share one row. Rows are in sorted
sequence order, so a pair is always aligned in the same orientation and a saved cache is
independent of input order and of headers.

The store uses a process pool unless it is made with ``in_process=True``: call it from a
script with a ``__main__`` guard (macOS spawn).
"""
import hashlib
import logging
import os
import re
import subprocess
import tempfile
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

# Match, mismatch, gap open (includes the first gap position), gap extend; end gaps are free
AFFINE_SCORES = (5, -4, -12, -1)
# Bump when alignment or scoring changes, so saved caches are not reused
DISTANCE_VERSION = 1
# Candidate pairs farther than this by the cheap edlib distance (the smaller of the two
# orientations, since edlib's result depends on which sequence comes first) are not aligned
EDLIB_PREFILTER = 0.06
# Candidates vsearch may reject per query before moving on. Enough to find nearly every pair
# within the near radius on the test sets, and it keeps the search close to linear in the
# sequences.
VSEARCH_MAXREJECTS = 32
# Hits vsearch may accept per query; 0 is no limit. A limit cuts the near lists short wherever
# more sequences than that lie within the search identity of each other: at 200, a third of the
# pairs within the near radius were missing in a family with species of several hundred
# sequences.
VSEARCH_MAXACCEPTS = 0
# Bump when near lists from an older search must not be reused (2: no per-query hit limit).
# Saved distances stay valid; only the near lists are rebuilt.
NEAR_VERSION = 2

_FIB = np.uint64(0x9E3779B97F4A7C15)


class MissingProgramError(RuntimeError):
    """An external program the chosen options need is not on the PATH."""


# gaphack-refine's defaults use vsearch three times: for these distances' near lists, for the
# proximity graph, and for placing partials. This is the one combination that needs none of them
WITHOUT_VSEARCH = ("vsearch was not found on the PATH, and the default distances, final stages and "
                   "proximity graph need it. Install vsearch, or run without it on BLAST+ and SPOA: "
                   "--search-method blast --distance spoa --accept all --no-split-pass --no-placement")


def scorer_versions() -> str:
    """The installed versions of the libraries that decide a pair's distance.

    Biopython chooses the alignment and adjusted-identity counts its mismatches, so another
    version of either may give other distances. A saved cache records this string and is not
    reused under a different one.
    """
    from importlib import metadata
    found = []
    for package in ("adjusted-identity", "biopython"):
        try:
            found.append(f"{package} {metadata.version(package)}")
        except metadata.PackageNotFoundError:
            found.append(f"{package} unknown")
    return ", ".join(found)


def _vsearch_version() -> str:
    """The version number vsearch reports, or "unknown" when it cannot be run."""
    try:
        result = subprocess.run(["vsearch", "--version"], capture_output=True, text=True)
    except OSError:
        return "unknown"
    found = re.search(r"vsearch v(\d+(?:\.\d+)+)", result.stdout + result.stderr)
    return found.group(1) if found else "unknown"


def near_search_versions() -> str:
    """The installed versions of the programs that choose which pairs enter the near lists.

    vsearch proposes the candidate pairs and edlib (the aligner behind adjusted-identity's
    quick distance) drops those clearly too far, so another version of either may leave a pair
    out or let one in. The distances themselves depend on neither. A saved cache records this
    string, and under a different one its near lists are built again from its distances.
    """
    from importlib import metadata
    try:
        edlib = metadata.version("edlib")
    except metadata.PackageNotFoundError:
        edlib = "unknown"
    return f"vsearch {_vsearch_version()}, edlib {edlib}"


def mismatch_threshold(mismatches: int, length: int) -> float:
    """A distance cutoff that admits pairs up to ``mismatches`` apart and no more.

    It sits just above that count, so it works for gapHACk's strict fast-merge comparison and
    for comparisons with <=.
    """
    return (mismatches + 1e-6) / length


def fast_merge_threshold(min_split: float, length: int) -> Tuple[float, int]:
    """``min_split`` as a whole number of mismatches: (value to give gapHACk, mismatches).

    These distances are mismatches / length, and gapHACk fast-merges strictly below
    ``min_split``. Compared directly, 0.005 allows 3 mismatches at length 609 but only 2 at
    length 600 or 582, and that one mismatch changes results substantially. Rounding
    ``min_split * length`` gives the same cutoff across nearby lengths.
    """
    if min_split <= 0:
        return min_split, 0
    mismatches = int(np.floor(min_split * length + 0.5))
    return mismatch_threshold(mismatches, length), mismatches


_worker_sequences: Optional[List[str]] = None
_worker_length: Optional[int] = None
_worker_hp: Optional[int] = None
_worker_aligner = None
_worker_edlib_params = None


def make_aligner():
    """The aligner behind every context-free distance: global, affine gaps, free end gaps."""
    from Bio import Align
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score, aligner.mismatch_score = AFFINE_SCORES[0], AFFINE_SCORES[1]
    aligner.open_gap_score, aligner.extend_gap_score = AFFINE_SCORES[2], AFFINE_SCORES[3]
    aligner.end_gap_score = 0
    return aligner


def make_edlib_params(hp_normalize_min_length: int):
    """Scoring of the quick (edlib) distance that prefilters near-list candidates."""
    import adjusted_identity as ai
    return ai.AdjustmentParams(
        end_skip_distance=0, normalize_homopolymers=True, handle_iupac_overlap=True,
        normalize_indels=True, max_repeat_motif_length=1,
        hp_normalize_min_length=hp_normalize_min_length)


def _init_worker(sequences: List[str], length: int, hp_normalize_min_length: int) -> None:
    global _worker_sequences, _worker_length, _worker_hp, _worker_aligner, _worker_edlib_params
    from .utils import pair_score_cache

    # A worker aligns each pair once, so the pair-score cache would never hit here, and it
    # would hold up to its full size in aligned strings in every worker
    pair_score_cache.max_entries = 0
    pair_score_cache.clear()

    _worker_sequences, _worker_length, _worker_hp = sequences, length, hp_normalize_min_length
    _worker_aligner = make_aligner()
    _worker_edlib_params = make_edlib_params(hp_normalize_min_length)


def _aligned_rows(a: str, b: str) -> Tuple[str, str]:
    """Best affine alignment of a and b as two gapped strings (in a worker process)."""
    return align_pair(_worker_aligner, a, b)


def align_pair(aligner, a: str, b: str) -> Tuple[str, str]:
    """Best affine alignment of a and b as two gapped strings."""
    alignment = aligner.align(a, b)[0]
    row_a, row_b = [], []
    pos_a, pos_b = 0, 0
    for end_a, end_b in zip(alignment.coordinates[0][1:], alignment.coordinates[1][1:]):
        len_a, len_b = end_a - pos_a, end_b - pos_b
        if len_a and len_b:
            row_a.append(a[pos_a:end_a])
            row_b.append(b[pos_b:end_b])
        elif len_a:
            row_a.append(a[pos_a:end_a])
            row_b.append("-" * len_a)
        else:
            row_a.append("-" * len_b)
            row_b.append(b[pos_b:end_b])
        pos_a, pos_b = end_a, end_b
    return "".join(row_a), "".join(row_b)


def check_not_empty(sequences: Sequence[str], headers: Optional[Sequence[str]] = None) -> None:
    """Raise ValueError naming the first empty sequence: a pair with one cannot be aligned."""
    for position, sequence in enumerate(sequences):
        if not sequence:
            name = f" ({headers[position]})" if headers is not None else ""
            raise ValueError(f"Sequence {position + 1}{name} is empty: every sequence needs at "
                             f"least one base")


def score_pair(aligner, a: str, b: str, length: int, hp_normalize_min_length: int):
    """The context-free distance of one pair, as an MSADistanceResult.

    ``a`` and ``b`` are upper-case, and ``a`` is the one that sorts first: the best alignment
    is not always unique, so a pair is always aligned in the same orientation. ``length``
    normalizes the distance (the median length of the set the pair belongs to).
    """
    from .utils import compute_msa_distance_detailed, replace_terminal_gaps

    row_a, row_b = replace_terminal_gaps(list(align_pair(aligner, a, b)))
    # The two rows belong to this pair alone, so the pair-score cache is left out: it could
    # never hit, and in a long-lived process it would hold up to its full size in strings
    return compute_msa_distance_detailed(row_a, row_b, len(a), len(b), length,
                                         hp_normalize_min_length=hp_normalize_min_length,
                                         use_cache=False)


def _affine_distances(chunk: List[Tuple[int, int]], sequences: List[str], length: int,
                      hp_normalize_min_length: int, aligner) -> List[float]:
    """Normalized distances for (row, row) pairs; NaN when a pair cannot be scored."""
    out = []
    for i, j in chunk:
        result = score_pair(aligner, sequences[i], sequences[j], length, hp_normalize_min_length)
        out.append(result.distance_normalized if result.is_valid else float("nan"))
    return out


def _affine_chunk(chunk: List[Tuple[int, int]]) -> List[float]:
    """_affine_distances in a worker process."""
    return _affine_distances(chunk, _worker_sequences, _worker_length, _worker_hp, _worker_aligner)


def _edlib_distances(chunk: List[Tuple[int, int]], sequences: List[str], length: int,
                     params) -> List[float]:
    """Cheap adjusted-identity (edlib) distances, used only to prefilter candidates: the smaller
    of the two orientations."""
    import adjusted_identity as ai

    out = []
    for i, j in chunk:
        a, b = sequences[i], sequences[j]
        forward = ai.align_and_score(a, b, adjustment_params=params).mismatches
        backward = ai.align_and_score(b, a, adjustment_params=params).mismatches
        out.append(min(forward, backward) / length)
    return out


def _edlib_chunk(chunk: List[Tuple[int, int]]) -> List[float]:
    """_edlib_distances in a worker process."""
    return _edlib_distances(chunk, _worker_sequences, _worker_length, _worker_edlib_params)


class _PairTable:
    """Open-addressing hash table from pair keys (uint64, never 0) to float64, with vectorized
    lookup and insert. NaN is a legitimate value (a pair that cannot be scored)."""

    def __init__(self, capacity: int = 1 << 16):
        self._allocate(capacity)
        self.size = 0

    def _allocate(self, capacity: int) -> None:
        self.capacity = capacity
        self.mask = capacity - 1
        self.shift = np.uint64(64 - int(np.log2(capacity)))
        self.keys = np.zeros(capacity, dtype=np.uint64)
        self.values = np.zeros(capacity, dtype=np.float64)

    def _slots(self, keys: np.ndarray) -> np.ndarray:
        return ((keys * _FIB) >> self.shift).astype(np.int64)

    def get(self, keys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (values, found); values are undefined where found is False."""
        values = np.empty(len(keys), dtype=np.float64)
        found = np.zeros(len(keys), dtype=bool)
        slots = self._slots(keys)
        pending = np.arange(len(keys))
        while pending.size:
            at = slots[pending]
            stored = self.keys[at]
            hit = stored == keys[pending]
            values[pending[hit]] = self.values[at[hit]]
            found[pending[hit]] = True
            pending = pending[~(hit | (stored == 0))]
            slots[pending] = (slots[pending] + 1) & self.mask
        return values, found

    def _insert(self, keys: np.ndarray, values: np.ndarray) -> None:
        slots = self._slots(keys)
        pending = np.arange(len(keys))
        while pending.size:
            at = slots[pending]
            free = self.keys[at] == 0
            taken_slots, first = np.unique(at[free], return_index=True)
            winners = pending[free][first]
            self.keys[taken_slots] = keys[winners]
            self.values[taken_slots] = values[winners]
            placed = np.zeros(len(keys), dtype=bool)
            placed[winners] = True
            pending = pending[~placed[pending]]
            slots[pending] = (slots[pending] + 1) & self.mask

    def put(self, keys: np.ndarray, values: np.ndarray) -> None:
        """Insert distinct keys that are not in the table yet."""
        if not len(keys):
            return
        needed = self.size + len(keys)
        if needed > self.capacity * 0.6:
            old_keys, old_values = self.items()
            capacity = self.capacity
            while needed > capacity * 0.6:
                capacity *= 2
            self._allocate(capacity)
            self._insert(old_keys, old_values)
        self._insert(keys, values)
        self.size = needed

    def items(self) -> Tuple[np.ndarray, np.ndarray]:
        used = self.keys != 0
        return self.keys[used], self.values[used]


class _NearLists:
    """near[i]: positions of the sequences within the store's near radius of position i."""

    def __init__(self, store: "PairwiseDistanceStore", by_row: List[np.ndarray]):
        self._store = store
        self.by_row = by_row

    def __getitem__(self, i: int) -> np.ndarray:
        store = self._store
        row = int(store.row_of[i])
        near = self.by_row[row]
        if store.n_rows == store.n:
            return store.positions_of_single[near]
        parts = [store.positions_of[r] for r in near.tolist()] + [store.positions_of[row]]
        merged = np.concatenate(parts)
        return merged[merged != i]


class PairwiseDistanceStore:
    """Whole-set, context-free distances, computed on demand and cached.

    ``index`` maps a header to its position; ``submatrix`` and ``near`` work on positions.
    """

    def __init__(self, headers: Sequence[str], sequences: Sequence[str],
                 hp_normalize_min_length: int = 6, workers: Optional[int] = None,
                 in_process: bool = False, length: Optional[int] = None):
        """``in_process``: align in this process, without a worker pool. For callers that must
        not start processes (a library call, a web request); slower by the number of cores.
        ``length``: divide mismatches by this instead of the median length of the sequences,
        for a set whose distances must be on the scale of a larger one."""
        self.headers = list(headers)
        self.index: Dict[str, int] = {h: i for i, h in enumerate(self.headers)}
        if len(self.index) != len(self.headers):
            raise ValueError("Headers must be unique")
        check_not_empty(sequences, self.headers)
        upper = [s.upper() for s in sequences]
        self.n = len(upper)
        self.length = int(np.median([len(s) for s in upper])) if length is None else length
        self.hp_normalize_min_length = hp_normalize_min_length
        self.rows: List[str] = sorted(set(upper))
        self.n_rows = len(self.rows)
        row_by_sequence = {s: r for r, s in enumerate(self.rows)}
        self.row_of = np.fromiter((row_by_sequence[s] for s in upper), dtype=np.int64, count=self.n)
        order = np.argsort(self.row_of, kind="stable")
        boundaries = np.flatnonzero(np.diff(self.row_of[order])) + 1
        self.positions_of: List[np.ndarray] = np.split(order, boundaries) if self.n else []
        self.positions_of_single = order
        self.workers = workers or os.cpu_count() or 4
        self.in_process = in_process
        self._aligner = None
        self._edlib_params = None
        self._table = _PairTable()
        self._pool: Optional[ProcessPoolExecutor] = None
        self.near: Optional[_NearLists] = None
        self.near_radius: Optional[float] = None
        self.computed = 0
        self._rank: Optional[np.ndarray] = None

    @property
    def rank(self) -> np.ndarray:
        """rank[i]: where position i falls when sequences are ordered by content, then by name.

        Stages that must pick an order (which cluster first, which part first) use it so their
        result does not depend on header names or input order. Names decide only between
        identical sequences.
        """
        if self._rank is None:
            order = sorted(range(self.n), key=lambda i: (int(self.row_of[i]), self.headers[i]))
            rank = np.empty(self.n, dtype=np.int64)
            rank[order] = np.arange(self.n)
            self._rank = rank
        return self._rank

    # --- computation -------------------------------------------------------------------

    @property
    def pool(self) -> ProcessPoolExecutor:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                self.workers, initializer=_init_worker,
                initargs=(self.rows, self.length, self.hp_normalize_min_length))
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def __getstate__(self):
        raise TypeError("PairwiseDistanceStore cannot be sent to worker processes")

    def _map(self, function, pairs: List[Tuple[int, int]]) -> np.ndarray:
        size = max(64, len(pairs) // (self.workers * 8) + 1)
        chunks = [pairs[k:k + size] for k in range(0, len(pairs), size)]
        out: List[float] = []
        for result in self.pool.map(function, chunks):
            out.extend(result)
        return np.array(out, dtype=np.float64)

    @staticmethod
    def _keys(low: np.ndarray, high: np.ndarray) -> np.ndarray:
        # Row 0 paired with row 0 is never stored, so a stored key is never 0
        return (low.astype(np.uint64) << np.uint64(32)) | high.astype(np.uint64)

    def _compute(self, keys: np.ndarray) -> None:
        """keys: distinct keys of pairs of different rows, all missing from the table."""
        if not len(keys):
            return
        low = (keys >> np.uint64(32)).astype(np.int64)
        high = (keys & np.uint64(0xFFFFFFFF)).astype(np.int64)
        pairs = list(zip(low.tolist(), high.tolist()))
        if self.in_process:
            if self._aligner is None:
                self._aligner = make_aligner()
            distances = np.array(_affine_distances(pairs, self.rows, self.length,
                                                   self.hp_normalize_min_length, self._aligner),
                                 dtype=np.float64)
        else:
            distances = self._map(_affine_chunk, pairs)
        self._table.put(keys, distances)
        self.computed += len(keys)

    def _row_distances(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Distances between rows a[k] and b[k], computing any that are missing."""
        low, high = np.minimum(a, b), np.maximum(a, b)
        keys = self._keys(low, high)
        values, found = self._table.get(keys)
        same = low == high
        values[same] = 0.0
        found[same] = True
        if not found.all():
            self._compute(np.unique(keys[~found]))
            missing = np.flatnonzero(~found)
            values[missing] = self._table.get(keys[missing])[0]
        return values

    def submatrix(self, rows: Sequence[int], cols: Optional[Sequence[int]] = None) -> np.ndarray:
        """Distances between positions (float64; NaN = cannot be scored)."""
        r = self.row_of[np.asarray(rows, dtype=np.int64)]
        c = r if cols is None else self.row_of[np.asarray(cols, dtype=np.int64)]
        a = np.repeat(r, len(c))
        b = np.tile(c, len(r))
        return self._row_distances(a, b).reshape(len(r), len(c))

    def pair_distances(self, a: Sequence[int], b: Sequence[int]) -> np.ndarray:
        """Distances between positions a[k] and b[k], computing missing pairs in one batch."""
        return self._row_distances(self.row_of[np.asarray(a, dtype=np.int64)],
                                   self.row_of[np.asarray(b, dtype=np.int64)])

    def distance(self, i: int, j: int) -> float:
        a, b = self.row_of[[i]], self.row_of[[j]]
        return float(self._row_distances(a, b)[0])

    # --- near-neighbour lists ----------------------------------------------------------

    def build_near(self, radius: float, vsearch_id: float = 0.9, maxaccepts: int = VSEARCH_MAXACCEPTS,
                   maxrejects: int = VSEARCH_MAXREJECTS, threads: Optional[int] = None,
                   prefilter: Optional[float] = EDLIB_PREFILTER) -> int:
        """Build near lists: a vsearch self-search proposes candidates, a cheap edlib distance
        drops those clearly too far, and affine distances decide. Returns the candidate count."""
        with tempfile.TemporaryDirectory() as tmp:
            fasta = Path(tmp) / "rows.fasta"
            with open(fasta, "w") as f:
                for r, s in enumerate(self.rows):
                    f.write(f">{r}\n{s}\n")
            hits = Path(tmp) / "hits.tsv"
            subprocess.run(["vsearch", "--usearch_global", str(fasta), "--db", str(fasta),
                            "--id", str(vsearch_id), "--maxaccepts", str(maxaccepts),
                            "--maxrejects", str(maxrejects), "--self", "--userout", str(hits),
                            "--userfields", "query+target",
                            "--threads", str(threads or (1 if self.in_process else self.workers)),
                            "--quiet"], check=True)
            raw = np.loadtxt(hits, dtype=np.int64, ndmin=2) if hits.stat().st_size else np.empty((0, 2), dtype=np.int64)
        if not raw.size:
            self.near = _NearLists(self, [np.empty(0, dtype=np.int64) for _ in self.rows])
            self.near_radius = radius
            return 0
        low, high = np.minimum(raw[:, 0], raw[:, 1]), np.maximum(raw[:, 0], raw[:, 1])
        distinct = low != high
        keys = np.unique(self._keys(low[distinct], high[distinct]))
        n_candidates = len(keys)
        low = (keys >> np.uint64(32)).astype(np.int64)
        high = (keys & np.uint64(0xFFFFFFFF)).astype(np.int64)
        if prefilter is not None and n_candidates:
            pairs = list(zip(low.tolist(), high.tolist()))
            if self.in_process:
                if self._edlib_params is None:
                    self._edlib_params = make_edlib_params(self.hp_normalize_min_length)
                cheap = np.array(_edlib_distances(pairs, self.rows, self.length, self._edlib_params),
                                 dtype=np.float64)
            else:
                cheap = self._map(_edlib_chunk, pairs)
            keep = cheap <= prefilter
            low, high = low[keep], high[keep]
        distances = self._row_distances(low, high)
        close = distances <= radius  # NaN compares False
        self._set_near(low[close], high[close])
        self.near_radius = radius
        return n_candidates

    def _set_near(self, low: np.ndarray, high: np.ndarray) -> None:
        a = np.concatenate([low, high])
        b = np.concatenate([high, low])
        order = np.lexsort((b, a))
        a, b = a[order], b[order]
        counts = np.bincount(a, minlength=self.n_rows)
        self.near = _NearLists(self, np.split(b, np.cumsum(counts)[:-1]))

    # --- persistence -------------------------------------------------------------------

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(repr((DISTANCE_VERSION, AFFINE_SCORES, self.hp_normalize_min_length,
                       self.length)).encode())
        for s in self.rows:
            h.update(s.encode())
            h.update(b"\n")
        return h.hexdigest()

    def cache_path(self, directory: Union[str, Path]) -> Path:
        return Path(directory) / f"refine_distances_{self.fingerprint()[:20]}.npz"

    def save(self, directory: Union[str, Path]) -> Path:
        """Write the cache to ``directory``. Runs on the same input write a cache of the same
        name, so each writes a temporary file of its own and then replaces the cache with it:
        the last to finish wins, which is safe because only the same sequences and settings
        make the same name."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = self.cache_path(directory)
        keys, values = self._table.items()
        by_row = self.near.by_row if self.near is not None else [np.empty(0, dtype=np.int64)] * self.n_rows
        lengths = np.array([len(x) for x in by_row], dtype=np.int64)
        flat = np.concatenate(by_row) if lengths.sum() else np.empty(0, dtype=np.int64)
        temporary = path.with_name(f"{path.stem}.{os.getpid()}-{uuid.uuid4().hex[:12]}.tmp.npz")
        try:
            with open(temporary, "xb") as handle:
                np.savez(handle, fingerprint=self.fingerprint(), keys=keys, values=values,
                         near_flat=flat, near_lengths=lengths, has_near=self.near is not None,
                         near_radius=self.near_radius if self.near_radius is not None else -1.0,
                         near_version=NEAR_VERSION, scorer=scorer_versions(),
                         near_tools=near_search_versions() if self.near is not None else "")
            os.replace(temporary, path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return path

    def save_or_warn(self, directory: Union[str, Path]) -> Optional[Path]:
        """``save``, but a failure to write is a warning: the cache only saves time, and a run
        must not fail for it, least of all after its work is done."""
        try:
            return self.save(directory)
        except OSError as e:
            logger.warning(f"Could not save the pairwise distances in {directory} ({e}). "
                           f"Going on without saving them.")
            return None

    def load(self, directory: Union[str, Path], radius: Optional[float] = None) -> bool:
        """Load a saved cache if it was made for exactly these sequences and settings, by the
        installed versions of the scoring libraries. Its near lists are used if they cover
        ``radius`` (trimmed to it) and come from the current near search, made with the
        installed versions of vsearch and edlib; otherwise only the distances."""
        path = self.cache_path(directory)
        if not path.exists():
            return False
        with np.load(path) as saved:
            if str(saved["fingerprint"]) != self.fingerprint():
                return False
            scorer = str(saved["scorer"]) if "scorer" in saved.files else "unrecorded versions"
            if scorer != scorer_versions():
                logger.warning(f"Not using the saved distances in {path}: they were computed with "
                               f"{scorer}, and this is {scorer_versions()}. Computing them again.")
                return False
            table = _PairTable()
            table.put(saved["keys"], saved["values"])
            self._table = table
            saved_radius = float(saved["near_radius"])
            current = "near_version" in saved.files and int(saved["near_version"]) == NEAR_VERSION
            if bool(saved["has_near"]) and current and (radius is None or saved_radius >= radius - 1e-12):
                tools = str(saved["near_tools"]) if "near_tools" in saved.files else "unrecorded versions"
                if tools == near_search_versions():
                    self.near = _NearLists(self, np.split(saved["near_flat"],
                                                          np.cumsum(saved["near_lengths"])[:-1]))
                    self.near_radius = saved_radius
                else:
                    logger.info(f"Building the near lists again: those saved in {path} were made "
                                f"with {tools}, and this is {near_search_versions()}. The saved "
                                f"distances are used.")
        if self.near is not None and radius is not None and radius < self.near_radius - 1e-12:
            self._trim_near(radius)
        return True

    def _trim_near(self, radius: float) -> None:
        by_row = self.near.by_row
        low = np.repeat(np.arange(self.n_rows), [len(x) for x in by_row])
        high = np.concatenate(by_row) if len(low) else np.empty(0, dtype=np.int64)
        upper = low < high
        low, high = low[upper], high[upper]
        close = self._row_distances(low, high) <= radius
        self._set_near(low[close], high[close])
        self.near_radius = radius

    def scope_provider(self, headers: Sequence[str]) -> "StoreScopeProvider":
        return StoreScopeProvider(self, headers)


def build_distance_store(headers: Sequence[str], sequences: Sequence[str], radius: float,
                         hp_normalize_min_length: int = 6,
                         cache_directory: Optional[Union[str, Path]] = None,
                         workers: Optional[int] = None,
                         in_process: bool = False) -> PairwiseDistanceStore:
    """A store with near-neighbour lists out to ``radius``, loaded from a matching saved cache
    when there is one. ``workers`` processes align (and as many vsearch threads search);
    ``in_process`` aligns in this process, with one vsearch thread."""
    store = PairwiseDistanceStore(headers, sequences, hp_normalize_min_length, workers,
                                  in_process=in_process)
    if cache_directory is not None and store.load(cache_directory, radius) and store.near is not None:
        logger.info(f"Loaded pairwise distances from {store.cache_path(cache_directory)}")
        return store
    try:
        candidates = store.build_near(radius)
    except FileNotFoundError as e:
        store.close()
        raise MissingProgramError(WITHOUT_VSEARCH) from e
    logger.info(f"Near-neighbour lists: {candidates} candidate pairs, {store.computed} aligned")
    if cache_directory is not None:
        store.save_or_warn(cache_directory)
    return store


class StoreScopeProvider:
    """The distances of one refinement scope, sliced from the store."""

    def __init__(self, store: PairwiseDistanceStore, headers: Sequence[str]):
        self._matrix = store.submatrix([store.index[h] for h in headers])
        self.n = len(headers)
        self.normalization_length = store.length

    def build_distance_matrix(self) -> np.ndarray:
        return self._matrix.copy()

    def get_distance(self, i: int, j: int) -> float:
        return float(self._matrix[i, j])
