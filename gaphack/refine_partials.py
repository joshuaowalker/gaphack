"""Set partial sequences aside during gaphack-refine and place them afterwards.

A short sequence covers few of the sites that separate species, so it can look close to several
of them and bridge them during clustering. Most barcodes are full ITS, so refinement can cluster
those alone and then place each partial in the cluster it clearly belongs to.

Distances here use each pair's own overlap rather than the whole-set median length, which
would make a half-length sequence look about half as far from everything. A partial that is
not clearly nearest to one cluster stays a singleton and is reported, so that a short type
sequence is never attached to a name on weak evidence.

Uses a process pool: call it from a script with a ``__main__`` guard (macOS spawn).
"""
import logging
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import refine_distances as rd

logger = logging.getLogger(__name__)

# A sequence shorter than this fraction of the median length is a partial
DEFAULT_PARTIAL_FRACTION = 0.75
# How much closer a partial must be to its cluster than to the runner-up
PARTIAL_MARGIN = 0.002
SEARCH_ID = 0.9
SEARCH_QUERY_COVERAGE = 0.8
SEARCH_MAXACCEPTS = 400
SEARCH_MAXREJECTS = 64


def split_partials(headers: Sequence[str], sequences: Sequence[str],
                   fraction: float = DEFAULT_PARTIAL_FRACTION) -> Tuple[List[str], List[str], float]:
    """(full-length headers, partial headers, length threshold)."""
    by_header = dict(zip(headers, sequences))
    threshold = fraction * float(np.median([len(s) for s in by_header.values()]))
    full = [h for h, s in by_header.items() if len(s) >= threshold]
    partial = [h for h, s in by_header.items() if len(s) < threshold]
    return full, partial, threshold


def _overlap_distances(chunk: List[Tuple[int, int]], sequences: List[str], length: int,
                       hp_normalize_min_length: int, aligner) -> List[float]:
    """Distances normalized by each pair's overlap; NaN when a pair cannot be scored."""
    out = []
    for i, j in chunk:
        a, b = sequences[i], sequences[j]
        if a > b:
            a, b = b, a
        result = rd.score_pair(aligner, a, b, length, hp_normalize_min_length)
        out.append(result.distance_pairwise if result.is_valid else float("nan"))
    return out


def _overlap_chunk(chunk: List[Tuple[int, int]]) -> List[float]:
    """_overlap_distances in a worker process, on the worker's own copy of the sequences."""
    return _overlap_distances(chunk, rd._worker_sequences, rd._worker_length, rd._worker_hp,
                              rd._worker_aligner)


def _search(partials: List[str], targets: List[str], threads: int) -> np.ndarray:
    """(query, target) index pairs from a vsearch search of the partials against the full set."""
    with tempfile.TemporaryDirectory() as tmp:
        queries, database, hits = Path(tmp) / "q.fasta", Path(tmp) / "d.fasta", Path(tmp) / "hits.tsv"
        queries.write_text("".join(f">{i}\n{s}\n" for i, s in enumerate(partials)))
        database.write_text("".join(f">{i}\n{s}\n" for i, s in enumerate(targets)))
        subprocess.run(["vsearch", "--usearch_global", str(queries), "--db", str(database),
                        "--id", str(SEARCH_ID), "--query_cov", str(SEARCH_QUERY_COVERAGE),
                        "--maxaccepts", str(SEARCH_MAXACCEPTS), "--maxrejects", str(SEARCH_MAXREJECTS),
                        "--userout", str(hits), "--userfields", "query+target",
                        "--threads", str(threads), "--quiet"], check=True)
        if not hits.stat().st_size:
            return np.empty((0, 2), dtype=np.int64)
        return np.loadtxt(hits, dtype=np.int64, ndmin=2)


def place_partials(clusters: Dict[str, List[str]], partial_headers: Sequence[str],
                   sequence_of: Dict[str, str], max_lump: float, cluster_id_generator,
                   margin: float = PARTIAL_MARGIN, hp_normalize_min_length: int = 6,
                   workers: Optional[int] = None) -> Tuple[Dict[str, List[str]], List[Dict]]:
    """Add each partial to its clearly nearest cluster, or make it a singleton.

    The link to a cluster is the median distance to the members the partial hits. Returns the
    new clusters and one record per partial, whose ``status`` is ``placed``, ``ambiguous`` (the
    runner-up is within ``margin``), ``too_far`` (beyond ``max_lump``) or ``no_hit``.

    ``workers``: None for every core, 0 to align in this process (no worker processes), or a
    number of worker processes. The result does not depend on it.
    """
    import os

    result = {cid: list(members) for cid, members in clusters.items()}
    if not partial_headers:
        return result, []
    target_headers = [h for members in clusters.values() for h in members]
    cluster_at = {h: cid for cid, members in clusters.items() for h in members}
    partial_sequences = [sequence_of[h].upper() for h in partial_headers]
    target_sequences = [sequence_of[h].upper() for h in target_headers]
    workers = (os.cpu_count() or 4) if workers is None else max(0, workers)
    pairs = _search(partial_sequences, target_sequences, max(1, workers))

    links: Dict[int, Dict[str, List[float]]] = {i: {} for i in range(len(partial_headers))}
    if len(pairs):
        offset = len(partial_sequences)
        work = [(int(q), int(t) + offset) for q, t in pairs]
        length = int(np.median([len(s) for s in target_sequences]))
        distances: List[float] = []
        if workers == 0:
            distances = _overlap_distances(work, partial_sequences + target_sequences, length,
                                           hp_normalize_min_length, rd.make_aligner())
        else:
            size = max(64, len(work) // (workers * 8) + 1)
            chunks = [work[k:k + size] for k in range(0, len(work), size)]
            with ProcessPoolExecutor(workers, initializer=rd._init_worker,
                                     initargs=(partial_sequences + target_sequences, length,
                                               hp_normalize_min_length)) as pool:
                for scored in pool.map(_overlap_chunk, chunks):
                    distances.extend(scored)
        for (q, t), distance in zip(work, distances):
            if distance == distance:  # not NaN
                links[q].setdefault(cluster_at[target_headers[t - offset]], []).append(distance)

    records = []
    for q, header in enumerate(partial_headers):
        ranked = sorted((float(np.median(v)), cid) for cid, v in links[q].items())
        record = {"header": header, "length": len(partial_sequences[q]), "cluster": "", "distance": "",
                  "runner_up": "", "runner_up_distance": ""}
        if ranked:
            record["cluster"], record["distance"] = ranked[0][1], round(ranked[0][0], 5)
        if len(ranked) > 1:
            record["runner_up"], record["runner_up_distance"] = ranked[1][1], round(ranked[1][0], 5)
        if not ranked:
            status = "no_hit"
        elif ranked[0][0] > max_lump:
            status = "too_far"
        elif len(ranked) > 1 and ranked[1][0] - ranked[0][0] < margin:
            status = "ambiguous"
        else:
            status = "placed"
        record["status"] = status
        if status == "placed":
            result[ranked[0][1]].append(header)
        else:
            singleton = cluster_id_generator.next_id()
            result[singleton] = [header]
            record["singleton"] = singleton
        records.append(record)
    return result, records
