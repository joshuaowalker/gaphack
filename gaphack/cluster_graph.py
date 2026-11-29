"""
Cluster proximity graph infrastructure for cluster refinement.

This module provides abstract interfaces and implementations for efficient
cluster proximity queries needed for scope-limited cluster refinement algorithms.
"""

import logging
import os
import tempfile
from typing import List, Dict, Tuple, Set, Optional
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from tqdm import tqdm

from .blast_neighborhood import BlastNeighborhoodFinder
from .vsearch_neighborhood import VsearchNeighborhoodFinder
from .neighborhood_finder import NeighborhoodFinder


logger = logging.getLogger(__name__)


# Global worker state for K-NN query processing (initialized once per worker)
_knn_worker_unique_sequences = None
_knn_worker_sequence_to_clusters = None
_knn_worker_sequence_lookup = None
_knn_worker_k_neighbors = None
_knn_worker_close_threshold = None
_knn_worker_hp_normalize_min_length = 6


def _init_knn_query_worker(unique_sequences: List[str],
                           sequence_to_clusters: Dict[str, List[str]],
                           sequence_lookup: Dict,
                           k_neighbors: int,
                           close_threshold: Optional[float],
                           hp_normalize_min_length: int = 6) -> None:
    """Initialize worker with shared K-NN query data.

    Called once per worker process at startup to avoid repeated serialization.
    """
    global _knn_worker_unique_sequences, _knn_worker_sequence_to_clusters
    global _knn_worker_sequence_lookup, _knn_worker_k_neighbors, _knn_worker_close_threshold
    global _knn_worker_hp_normalize_min_length
    _knn_worker_unique_sequences = unique_sequences
    _knn_worker_sequence_to_clusters = sequence_to_clusters
    _knn_worker_sequence_lookup = sequence_lookup
    _knn_worker_k_neighbors = k_neighbors
    _knn_worker_close_threshold = close_threshold
    _knn_worker_hp_normalize_min_length = hp_normalize_min_length


def _compute_medoid_worker(cluster_id: str, cluster_headers: List[str],
                          cluster_sequences: List[str], cluster_indices: List[int],
                          hp_normalize_min_length: int = 6) -> Tuple[str, int]:
    """Worker function to compute medoid for a single cluster.

    Args:
        cluster_id: Cluster identifier
        cluster_headers: List of sequence headers in this cluster
        cluster_sequences: List of sequences in this cluster (pre-looked up in main thread)
        cluster_indices: List of global indices for these sequences (for return value)

    Returns:
        Tuple of (cluster_id, medoid_global_index)
    """
    from .distance_providers import MSACachedDistanceProvider

    if len(cluster_headers) == 0:
        raise ValueError(f"Cannot find medoid of empty cluster {cluster_id}")

    if len(cluster_headers) == 1:
        return (cluster_id, cluster_indices[0])

    try:
        msa_provider = MSACachedDistanceProvider(cluster_sequences, cluster_headers,
                                                       hp_normalize_min_length=hp_normalize_min_length)

        min_total_distance = float('inf')
        medoid_idx = cluster_indices[0]

        for local_candidate_idx, global_candidate_idx in enumerate(cluster_indices):
            total_distance = 0.0

            for local_other_idx in range(len(cluster_indices)):
                if local_candidate_idx != local_other_idx:
                    distance = msa_provider.get_distance(local_candidate_idx, local_other_idx)
                    total_distance += distance

            if total_distance < min_total_distance:
                min_total_distance = total_distance
                medoid_idx = global_candidate_idx

        return (cluster_id, medoid_idx)

    except Exception as e:
        logger.warning(f"Failed to compute medoid for cluster {cluster_id}: {e}. Using first sequence.")
        return (cluster_id, cluster_indices[0])


def _process_knn_query_worker(query_header: str, query_hits: List) -> Tuple[List[str], List[Tuple[str, float]]]:
    """Worker function to process one query's K-NN neighborhood.

    Uses global worker state initialized once per worker process.

    Args:
        query_header: Query medoid header (format: "medoid_N")
        query_hits: List of BLAST/vsearch hits for this query

    Returns:
        Tuple of (query_cluster_ids, neighbors_list)
        where neighbors_list is a list of (cluster_id, distance) tuples
    """
    from .distance_providers import MSACachedDistanceProvider

    # Access global worker state
    unique_sequences = _knn_worker_unique_sequences
    sequence_to_clusters = _knn_worker_sequence_to_clusters
    sequence_lookup = _knn_worker_sequence_lookup
    k_neighbors = _knn_worker_k_neighbors
    close_threshold = _knn_worker_close_threshold

    try:
        # Extract unique sequence index from header
        query_idx = int(query_header.split("_")[1])
        query_sequence = unique_sequences[query_idx]
        query_clusters = sequence_to_clusters[query_sequence]

        # Collect all unique sequences in this query's neighborhood for MSA
        neighborhood_sequences = [query_sequence]
        neighborhood_headers = [query_header]
        neighborhood_unique_indices = [query_idx]

        for hit in query_hits:
            subject_sequence_hash = hit.sequence_hash

            if subject_sequence_hash in sequence_lookup:
                subject_sequence, subject_original_header, subject_idx = sequence_lookup[subject_sequence_hash][0]

                try:
                    subject_idx = int(subject_original_header.split("_")[1])
                    subject_sequence = unique_sequences[subject_idx]
                except (ValueError, IndexError):
                    logger.warning(f"Could not parse subject header: {subject_original_header}")
                    continue
            else:
                logger.warning(f"Subject sequence hash not found in lookup: {subject_sequence_hash}")
                continue

            # Skip self-hits
            if subject_sequence == query_sequence:
                continue

            # Add to neighborhood for MSA
            neighborhood_sequences.append(subject_sequence)
            neighborhood_headers.append(subject_original_header)
            neighborhood_unique_indices.append(subject_idx)

        msa_provider = MSACachedDistanceProvider(
            neighborhood_sequences,
            neighborhood_headers,
            hp_normalize_min_length=_knn_worker_hp_normalize_min_length
        )

        # Calculate distances using MSA-based provider
        subject_distances = []
        for local_subject_idx in range(1, len(neighborhood_sequences)):
            subject_unique_idx = neighborhood_unique_indices[local_subject_idx]
            subject_sequence = unique_sequences[subject_unique_idx]
            subject_clusters = sequence_to_clusters[subject_sequence]

            # Calculate distance from query to this subject using MSA
            distance = msa_provider.get_distance(0, local_subject_idx)

            # Map distance to all clusters that use this subject medoid
            for subject_cluster_id in subject_clusters:
                subject_distances.append((subject_cluster_id, distance))

        # Handle identical medoids (clusters with same sequence as query)
        for other_cluster_id in query_clusters:
            for same_medoid_cluster in query_clusters:
                if same_medoid_cluster != other_cluster_id:
                    subject_distances.append((same_medoid_cluster, 0.0))

        # Build neighbor list for each cluster that uses this query sequence
        # We'll return the raw neighbor list and let the main thread assign it
        neighbors = subject_distances

        # Sort by distance
        neighbors.sort(key=lambda x: x[1])

        # Apply threshold-based filtering if close_threshold is set
        if close_threshold is not None:
            within_threshold = [n for n in neighbors if n[1] <= close_threshold]
            if len(within_threshold) >= k_neighbors:
                neighbors = within_threshold
            else:
                neighbors = neighbors[:k_neighbors]
        else:
            neighbors = neighbors[:k_neighbors]

        return (query_clusters, neighbors)

    except Exception as e:
        logger.warning(f"Failed to process K-NN query {query_header}: {e}")
        try:
            query_idx = int(query_header.split("_")[1])
            query_sequence = unique_sequences[query_idx]
            query_clusters = sequence_to_clusters[query_sequence]
            return (query_clusters, [])
        except Exception:
            return (set(), [])


class ClusterGraph:
    """BLAST-based K-NN graph for scalable cluster proximity queries.

    This implementation uses BLAST to find K nearest neighbors for each cluster medoid,
    providing O(K) rather than O(C) complexity for proximity queries.
    """

    def __init__(self, clusters: Dict[str, List[str]], sequences: List[str],
                 headers: List[str], k_neighbors: int = 20,
                 blast_evalue: float = 1e-5, blast_identity: float = 90.0,
                 cache_dir: Optional[Path] = None, search_method: str = "blast",
                 show_progress: bool = False, close_threshold: Optional[float] = None,
                 medoid_computation_cache: Optional[Dict[frozenset, int]] = None,
                 hp_normalize_min_length: int = 6,
                 distance_store=None,
                 cluster_order: Optional[Dict[str, int]] = None,
                 num_threads: Optional[int] = None):
        """Initialize K-NN proximity graph.

        ``num_threads`` limits the worker processes and search threads the graph may use
        (None: every core; 0 or 1: none beside this process).

        Args:
            clusters: Dictionary mapping cluster_id -> list of sequence headers
            sequences: Full sequence list
            headers: Full header list (indices must match sequences)
            k_neighbors: Minimum number of nearest neighbors per cluster (default: 20)
            blast_evalue: BLAST e-value threshold for similarity detection
            blast_identity: Minimum BLAST/vsearch identity percentage (0-100)
            cache_dir: Directory for the search database. Its files are kept there. Without
                            one, the database is written to a temporary directory that is
                            removed as soon as the graph is built.
            search_method: Search method for K-NN: 'blast' or 'vsearch' (default: 'blast')
            show_progress: Whether to show progress bars (default: False)
            close_threshold: Distance threshold for including all neighbors (optional).
                            If set, stores ALL edges within threshold (minimum k_neighbors).
                            If None, stores exactly k_neighbors edges.
            medoid_computation_cache: Optional dict of frozenset(cluster headers) -> medoid index
                            to read from and add to. Pass the same dict to successive graphs
                            built over the same sequences/headers (e.g. one per refinement
                            iteration) so that medoids of unchanged clusters are not recomputed.
            distance_store: Optional PairwiseDistanceStore. If given, medoids and medoid-to-medoid
                            distances come from it instead of SPOA MSAs, so the graph does not
                            depend on alignment context or input order.
            cluster_order: Optional content rank per cluster. With a distance store, neighbours
                            at equal distance are listed in this order instead of by cluster id,
                            so the graph does not depend on how clusters are numbered.
        """
        self.distance_store = distance_store
        self.cluster_order = cluster_order
        self.num_threads = num_threads
        self.clusters = clusters
        self.sequences = sequences
        self.headers = headers
        self.k_neighbors = k_neighbors
        self.blast_evalue = blast_evalue
        self.blast_identity = blast_identity
        self.cache_dir = cache_dir
        self.search_method = search_method
        self.show_progress = show_progress
        self.close_threshold = close_threshold
        self.hp_normalize_min_length = hp_normalize_min_length

        # Initialize data structures
        self.header_to_index: Dict[str, int] = {h: i for i, h in enumerate(headers)}
        self.medoid_cache: Dict[str, int] = {}
        # Cache: frozenset(headers) -> medoid_idx (shared with other graphs when passed in)
        self.medoid_computation_cache: Dict[frozenset, int] = (
            medoid_computation_cache if medoid_computation_cache is not None else {}
        )
        self.knn_graph: Dict[str, List[Tuple[str, float]]] = {}
        self.neighborhood_finder: Optional[NeighborhoodFinder] = None

        # Build the K-NN graph. The search database is needed only for this, and a graph is
        # built for every refinement iteration, so without a directory of the caller's the
        # database is not left behind.
        if cache_dir is None:
            with tempfile.TemporaryDirectory(prefix="gaphack_knn_") as scratch:
                self.cache_dir = Path(scratch)
                self._build_knn_graph()
            self.cache_dir = None
        else:
            self._build_knn_graph()

        if close_threshold is not None:
            logger.info(f"Initialized {search_method.upper()} proximity graph with {len(clusters)} clusters, "
                       f"threshold={close_threshold:.4f} (min K={k_neighbors})")
        else:
            logger.info(f"Initialized {search_method.upper()} K-NN ProximityGraph with {len(clusters)} clusters, K={k_neighbors}")

    def _members_in_input_order(self, cluster_headers: List[str]) -> Tuple[List[str], List[int]]:
        """A cluster's members sorted by input position, with their global indices.

        SPOA's alignment depends on the order sequences are given, and ties in total
        distance go to the first member, so medoids are always computed from this canonical
        order: a medoid is then a function of the cluster's membership alone, which is what
        medoid_computation_cache is keyed by.
        """
        indices = sorted(self.header_to_index[h] for h in cluster_headers)
        return [self.headers[i] for i in indices], indices

    def _compute_all_medoids(self) -> None:
        """Compute medoids for all clusters and cache them."""
        logger.debug(f"Computing medoids for {len(self.clusters)} clusters")

        cluster_items = list(self.clusters.items())

        # Pre-filter cached clusters in main thread to avoid parallelization overhead
        uncached_clusters = []
        for cluster_id, cluster_headers in cluster_items:
            # Handle single-sequence clusters immediately
            if len(cluster_headers) == 1:
                medoid_idx = self.header_to_index[cluster_headers[0]]
                self.medoid_cache[cluster_id] = medoid_idx
                continue

            # Check if already cached
            cache_key = frozenset(cluster_headers)
            if cache_key in self.medoid_computation_cache:
                self.medoid_cache[cluster_id] = self.medoid_computation_cache[cache_key]
            else:
                uncached_clusters.append((cluster_id, cluster_headers))

        cached_count = len(cluster_items) - len(uncached_clusters)
        logger.debug(f"Found {cached_count} cached medoids, computing {len(uncached_clusters)} new medoids")

        if not uncached_clusters:
            logger.debug(f"All medoids retrieved from cache")
            return

        if self.distance_store is not None:
            for cluster_id, cluster_headers in uncached_clusters:
                self.medoid_cache[cluster_id] = self._find_cluster_medoid(cluster_headers)
            return

        # Use parallel execution for larger datasets
        if len(uncached_clusters) >= 20 and self._pool_size(len(uncached_clusters)) > 1:
            num_workers = self._pool_size(len(uncached_clusters))
            logger.debug(f"Using {num_workers} workers for parallel medoid computation")

            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                # Submit only uncached clusters with pre-looked-up sequences
                futures = []
                for cluster_id, cluster_headers in uncached_clusters:
                    # Look up sequences and indices in main thread (cheap operation),
                    # in the canonical (input) order
                    ordered_headers, cluster_indices = self._members_in_input_order(cluster_headers)
                    cluster_sequences = [self.sequences[idx] for idx in cluster_indices]

                    future = executor.submit(_compute_medoid_worker, cluster_id, ordered_headers,
                                           cluster_sequences, cluster_indices,
                                           self.hp_normalize_min_length)
                    futures.append(future)

                # Collect results with progress bar
                if self.show_progress:
                    iterator = tqdm(as_completed(futures), total=len(futures),
                                  desc="Computing cluster medoids", unit="cluster")
                else:
                    iterator = as_completed(futures)

                for future in iterator:
                    cluster_id, medoid_idx = future.result()
                    self.medoid_cache[cluster_id] = medoid_idx
                    # Update shared cache for future use
                    cache_key = frozenset(self.clusters[cluster_id])
                    self.medoid_computation_cache[cache_key] = medoid_idx

        else:
            # Use sequential execution for small datasets
            iterator = tqdm(uncached_clusters, desc="Computing cluster medoids", unit="cluster") if self.show_progress else uncached_clusters

            for cluster_id, cluster_headers in iterator:
                medoid_idx = self._find_cluster_medoid(cluster_headers)
                self.medoid_cache[cluster_id] = medoid_idx

        logger.debug(f"Computed medoids for all clusters")

    def _pool_size(self, tasks: int) -> int:
        """Worker processes for this many tasks, within the limit the caller set."""
        limit = (os.cpu_count() or 4) if self.num_threads is None else max(1, self.num_threads)
        return min(limit, tasks)

    def _find_cluster_medoid(self, cluster_headers: List[str]) -> int:
        """Find medoid (sequence with minimum total distance to all others in cluster).

        Args:
            cluster_headers: List of sequence headers in cluster

        Returns:
            Global index of medoid sequence
        """
        if len(cluster_headers) == 0:
            raise ValueError("Cannot find medoid of empty cluster")

        if len(cluster_headers) == 1:
            return self.header_to_index[cluster_headers[0]]

        # Check cache first
        cache_key = frozenset(cluster_headers)
        if cache_key in self.medoid_computation_cache:
            return self.medoid_computation_cache[cache_key]

        if self.distance_store is not None:
            medoid_idx = self._store_medoid(cluster_headers)
            self.medoid_computation_cache[cache_key] = medoid_idx
            return medoid_idx

        # Canonical (input) order, so the medoid depends only on membership
        cluster_headers, cluster_indices = self._members_in_input_order(cluster_headers)

        # For clusters with multiple sequences, use MSA-based distance calculation
        # This provides more consistent distances by aligning all sequences together
        from .distance_providers import MSACachedDistanceProvider

        cluster_sequences = [self.sequences[idx] for idx in cluster_indices]
        msa_provider = MSACachedDistanceProvider(cluster_sequences, cluster_headers,
                                                 hp_normalize_min_length=self.hp_normalize_min_length)

        min_total_distance = float('inf')
        medoid_idx = cluster_indices[0]

        for local_candidate_idx, global_candidate_idx in enumerate(cluster_indices):
            total_distance = 0.0

            for local_other_idx, global_other_idx in enumerate(cluster_indices):
                if local_candidate_idx != local_other_idx:
                    # Use MSA-based distance calculation
                    distance = msa_provider.get_distance(local_candidate_idx, local_other_idx)
                    total_distance += distance

            if total_distance < min_total_distance:
                min_total_distance = total_distance
                medoid_idx = global_candidate_idx

        # Cache the result
        self.medoid_computation_cache[cache_key] = medoid_idx
        return medoid_idx


    def _store_medoid(self, cluster_headers: List[str]) -> int:
        """Medoid from context-free distances: the member with the fewest mismatches to the
        other members in total.

        A partial sequence is compared over fewer positions, so its total is low for that
        reason alone, and as a medoid it would stand for a cluster by a part of the locus.
        While a cluster has full-length members (as ``--set-aside-partials`` defines them),
        only those can be its medoid. A member that cannot be scored against some other member
        ranks behind one scored against all of them, instead of gaining from the pairs it
        lacks. Totals are whole mismatch counts and ties go to the first sequence in sorted
        order, so the medoid depends only on membership.
        """
        from .refine_partials import DEFAULT_PARTIAL_FRACTION
        store = self.distance_store
        positions = [store.index[h] for h in cluster_headers]
        rows = store.row_of[positions]
        matrix = store.submatrix(positions)
        totals = np.rint(np.nansum(matrix, axis=1) * store.length).astype(np.int64)
        unscored = np.isnan(matrix).sum(axis=1)
        full_length = np.array([len(store.rows[r]) for r in rows]) >= DEFAULT_PARTIAL_FRACTION * store.length
        candidates = np.flatnonzero(full_length) if full_length.any() else np.arange(len(positions))
        best = min(candidates.tolist(), key=lambda k: (int(unscored[k]), int(totals[k]), int(rows[k])))
        return self.header_to_index[cluster_headers[best]]

    def _knn_from_store(self, search_results, unique_sequences: List[str],
                        unique_medoids: List[int], sequence_to_clusters) -> None:
        """Fill the graph from search hits, with medoid distances from the store."""
        store = self.distance_store
        lookup = self.neighborhood_finder.sequence_lookup
        position_of = np.array([store.index[self.headers[i]] for i in unique_medoids], dtype=np.int64)
        subjects_of: Dict[int, List[int]] = {}
        for query_header, query_hits in search_results.items():
            query = int(query_header.split("_")[1])
            subjects, seen = [], {query}
            for hit in query_hits:
                entry = lookup.get(hit.sequence_hash)
                if not entry:
                    logger.warning(f"Subject sequence hash not found in lookup: {hit.sequence_hash}")
                    continue
                subject = int(entry[0][1].split("_")[1])
                if subject not in seen:
                    seen.add(subject)
                    subjects.append(subject)
            subjects_of[query] = subjects
        # One batch, so missing pairs are computed together
        all_queries = [q for q, subjects in subjects_of.items() for _ in subjects]
        all_subjects = [s for subjects in subjects_of.values() for s in subjects]
        if all_queries:
            distances = store.pair_distances(position_of[all_queries], position_of[all_subjects])
        else:
            distances = np.empty(0)
        offset = 0
        for query, subjects in subjects_of.items():
            query_distances = distances[offset:offset + len(subjects)]
            offset += len(subjects)
            found = []
            for subject, distance in zip(subjects, query_distances.tolist()):
                if distance == distance:  # not NaN
                    found.extend((c, distance) for c in sequence_to_clusters[unique_sequences[subject]])
            query_clusters = sequence_to_clusters[unique_sequences[query]]
            for cluster_id in query_clusters:
                neighbors = [(c, d) for c, d in found if c != cluster_id]
                neighbors.extend((c, 0.0) for c in query_clusters if c != cluster_id)
                if self.cluster_order is not None:
                    order = self.cluster_order
                    neighbors.sort(key=lambda x: (x[1], order.get(x[0], 0), x[0]))
                else:
                    neighbors.sort(key=lambda x: (x[1], x[0]))
                if self.close_threshold is not None:
                    within = [n for n in neighbors if n[1] <= self.close_threshold]
                    self.knn_graph[cluster_id] = within if len(within) >= self.k_neighbors \
                        else neighbors[:self.k_neighbors]
                else:
                    self.knn_graph[cluster_id] = neighbors[:self.k_neighbors]

    def _build_knn_graph(self) -> None:
        """Build K-NN graph using BLAST on cluster medoid sequences."""
        logger.debug("Building BLAST K-NN graph")

        # Step 1: Compute medoids for all clusters
        self._compute_all_medoids()

        if not self.medoid_cache:
            logger.warning("No clusters found for K-NN graph construction")
            return

        # Step 2: Deduplicate medoid sequences for BLAST database
        # Create mapping from unique sequences to clusters that use them
        unique_sequences = []
        unique_headers = []
        sequence_to_clusters = {}  # Maps sequence content -> list of cluster_ids
        sequence_to_unique_idx = {}  # Maps sequence content -> index in unique arrays
        unique_medoids = []  # Global index of each unique medoid

        medoid_items = list(self.medoid_cache.items())
        if self.distance_store is not None:
            # A search database in sequence order does not depend on input order
            medoid_items.sort(key=lambda item: (self.sequences[item[1]].upper(), item[0]))

        for cluster_id, medoid_global_idx in medoid_items:
            medoid_sequence = self.sequences[medoid_global_idx]

            logger.debug(f"Cluster {cluster_id}: medoid sequence {len(medoid_sequence)} chars, "
                        f"hash={hash(medoid_sequence)}, starts with: {medoid_sequence[:100]}")

            if medoid_sequence not in sequence_to_clusters:
                # First time seeing this sequence - add to unique arrays
                unique_idx = len(unique_sequences)
                unique_sequences.append(medoid_sequence)
                unique_medoids.append(medoid_global_idx)
                unique_headers.append(f"medoid_{unique_idx}")  # Simple sequential header
                sequence_to_clusters[medoid_sequence] = []
                sequence_to_unique_idx[medoid_sequence] = unique_idx
                logger.debug(f"Added new unique medoid sequence {unique_idx} for cluster {cluster_id}")
            else:
                logger.debug(f"Cluster {cluster_id} uses existing medoid sequence (identical to previous cluster)")

            # Track which clusters use this sequence
            sequence_to_clusters[medoid_sequence].append(cluster_id)

        logger.debug(f"Created medoid sequence set with {len(unique_sequences)} unique sequences for {len(self.medoid_cache)} clusters")

        # Debug: Print the actual medoid sequences and their mappings
        for i, (header, sequence) in enumerate(zip(unique_headers, unique_sequences)):
            clusters = sequence_to_clusters[sequence]
            logger.debug(f"Unique medoid {i}: {header} -> clusters {clusters}, "
                        f"sequence: {sequence[:50]}...{sequence[-20:] if len(sequence) > 70 else ''}")

        # Step 3: Create neighborhood finder database from unique medoid sequences
        if self.search_method == "blast":
            self.neighborhood_finder = BlastNeighborhoodFinder(
                sequences=unique_sequences,
                headers=unique_headers,
                output_dir=self.cache_dir
            )
        elif self.search_method == "vsearch":
            self.neighborhood_finder = VsearchNeighborhoodFinder(
                sequences=unique_sequences,
                headers=unique_headers,
                output_dir=self.cache_dir
            )
        else:
            raise ValueError(f"Unknown search method: {self.search_method}. Choose 'blast' or 'vsearch'.")
        if self.num_threads is not None:
            self.neighborhood_finder.max_threads = max(1, self.num_threads)

        # Step 4: Batch query all unique medoid sequences against the database
        # Each unique sequence represents one or more clusters
        batch_queries = [(header, sequence) for header, sequence in zip(unique_headers, unique_sequences)]

        logger.debug(f"Running batch {self.search_method.upper()} queries for {len(batch_queries)} unique medoid sequences")

        # Run batched search with progress bar
        # Use max_targets=100 to ensure we capture all neighbors in dense regions
        if self.show_progress:
            with tqdm(total=1, desc=f"Running {self.search_method.upper()} K-NN search", unit="batch") as pbar:
                search_results = self.neighborhood_finder._get_candidates_for_sequences(
                    query_sequences=batch_queries,
                    max_targets=100,  # Sufficient for dense regions (was k_neighbors + 10)
                    e_value_threshold=self.blast_evalue,
                    min_identity=self.blast_identity
                )
                pbar.update(1)
        else:
            search_results = self.neighborhood_finder._get_candidates_for_sequences(
                query_sequences=batch_queries,
                max_targets=100,  # Sufficient for dense regions (was k_neighbors + 10)
                e_value_threshold=self.blast_evalue,
                min_identity=self.blast_identity
            )

        # Step 5: Convert search results to K-NN graph by expanding results to all clusters
        # Initialize empty neighbor lists for all clusters
        for cluster_id in self.medoid_cache.keys():
            self.knn_graph[cluster_id] = []

        if self.distance_store is not None:
            self._knn_from_store(search_results, unique_sequences, unique_medoids, sequence_to_clusters)
            return

        # Process search results for each unique medoid sequence
        search_result_items = list(search_results.items())

        # Use parallel execution for larger datasets
        if len(search_result_items) >= 20 and self._pool_size(len(search_result_items)) > 1:
            num_workers = self._pool_size(len(search_result_items))
            logger.debug(f"Using {num_workers} workers for parallel K-NN query processing")

            with ProcessPoolExecutor(max_workers=num_workers,
                                   initializer=_init_knn_query_worker,
                                   initargs=(unique_sequences, sequence_to_clusters,
                                           self.neighborhood_finder.sequence_lookup,
                                           self.k_neighbors, self.close_threshold,
                                           self.hp_normalize_min_length)) as executor:
                # Submit K-NN query processing tasks with minimal data
                futures = []
                for query_header, query_hits in search_result_items:
                    future = executor.submit(_process_knn_query_worker, query_header, query_hits)
                    futures.append(future)

                # Collect results with progress bar
                if self.show_progress:
                    iterator = tqdm(as_completed(futures), total=len(futures),
                                  desc="Building K-NN graph from results", unit="query")
                else:
                    iterator = as_completed(futures)

                for future in iterator:
                    query_clusters, neighbors = future.result()

                    # Assign neighbors to all clusters that use this query sequence
                    for query_cluster_id in query_clusters:
                        # Filter out self-edges for this cluster
                        cluster_neighbors = [(neighbor_id, dist) for neighbor_id, dist in neighbors
                                           if neighbor_id != query_cluster_id]
                        self.knn_graph[query_cluster_id] = cluster_neighbors

        else:
            # Use sequential execution for small datasets
            result_iterator = tqdm(search_result_items, desc="Building K-NN graph from results", unit="query") if self.show_progress else search_result_items

            for query_header, query_hits in result_iterator:
                # Extract unique sequence index from header (format: "medoid_N")
                query_idx = int(query_header.split("_")[1])
                query_sequence = unique_sequences[query_idx]
                query_clusters = sequence_to_clusters[query_sequence]

                logger.debug(f"Processing search results for {query_header}: {len(query_hits)} hits, "
                            f"represents clusters {query_clusters}")

                # Collect all unique sequences in this query's neighborhood for MSA
                neighborhood_sequences = [query_sequence]
                neighborhood_headers = [query_header]
                neighborhood_unique_indices = [query_idx]

                for hit in query_hits:
                    # hit.sequence_hash contains the subject sequence hash
                    subject_sequence_hash = hit.sequence_hash

                    # Look up the subject header from the finder's sequence_lookup
                    if subject_sequence_hash in self.neighborhood_finder.sequence_lookup:
                        # Get the first match (there could be multiple due to hash collisions)
                        subject_sequence, subject_original_header, subject_idx = self.neighborhood_finder.sequence_lookup[subject_sequence_hash][0]

                        # The subject_original_header is the header we used in our search database (e.g., "medoid_0")
                        # Extract the index to map back to our unique sequences
                        try:
                            subject_idx = int(subject_original_header.split("_")[1])
                            subject_sequence = unique_sequences[subject_idx]
                        except (ValueError, IndexError):
                            logger.warning(f"Could not parse subject header: {subject_original_header}")
                            continue
                    else:
                        logger.warning(f"Subject sequence hash not found in lookup: {subject_sequence_hash}")
                        continue

                    # Skip self-hits (same sequence)
                    if subject_sequence == query_sequence:
                        logger.debug(f"Skipping self-hit: {query_header} -> {subject_original_header}")
                        continue

                    # Add to neighborhood for MSA
                    neighborhood_sequences.append(subject_sequence)
                    neighborhood_headers.append(subject_original_header)
                    neighborhood_unique_indices.append(subject_idx)

                # Create MSA-based distance provider for this query's neighborhood
                # This provides consistent alignment across all medoids in the BLAST/vsearch neighborhood
                from .distance_providers import MSACachedDistanceProvider
                logger.debug(f"Creating MSA for {len(neighborhood_sequences)} medoids in {query_header}'s neighborhood")

                msa_provider = MSACachedDistanceProvider(
                    neighborhood_sequences,
                    neighborhood_headers,
                    hp_normalize_min_length=self.hp_normalize_min_length
                )

                subject_distances = []
                for local_subject_idx in range(1, len(neighborhood_sequences)):
                    subject_unique_idx = neighborhood_unique_indices[local_subject_idx]
                    subject_sequence = unique_sequences[subject_unique_idx]
                    subject_clusters = sequence_to_clusters[subject_sequence]

                    # Calculate distance from query (local index 0) to this subject using MSA
                    distance = msa_provider.get_distance(0, local_subject_idx)

                    # Map distance to all clusters that use this subject medoid
                    for subject_cluster_id in subject_clusters:
                        if subject_cluster_id in self.medoid_cache:
                            logger.debug(f"MSA distance: {query_header} -> medoid_{subject_unique_idx}, "
                                       f"distance={distance:.4f}, subject_cluster={subject_cluster_id}")
                            subject_distances.append((subject_cluster_id, distance))
                        else:
                            logger.warning(f"Could not find medoid for subject cluster {subject_cluster_id}")

                # Handle identical medoids (clusters with same sequence as query)
                for other_cluster_id in query_clusters:
                    # For identical medoids, add all other clusters with same medoid at distance 0.0
                    for same_medoid_cluster in query_clusters:
                        if same_medoid_cluster != other_cluster_id:
                            subject_distances.append((same_medoid_cluster, 0.0))

                # Assign neighbors to all clusters that use this query sequence
                for query_cluster_id in query_clusters:
                    # Get distances to all other clusters (excluding self)
                    neighbors = [(subject_id, dist) for subject_id, dist in subject_distances
                               if subject_id != query_cluster_id]

                    # Sort by distance
                    neighbors.sort(key=lambda x: x[1])

                    # Apply threshold-based filtering if close_threshold is set
                    if self.close_threshold is not None:
                        within_threshold = [n for n in neighbors if n[1] <= self.close_threshold]
                        if len(within_threshold) >= self.k_neighbors:
                            # Dense region: use all neighbors within threshold
                            self.knn_graph[query_cluster_id] = within_threshold
                            logger.debug(f"Cluster {query_cluster_id}: {len(within_threshold)} neighbors within threshold "
                                       f"(>= min K={self.k_neighbors})")
                        else:
                            # Sparse region: use at least k_neighbors for connectivity
                            self.knn_graph[query_cluster_id] = neighbors[:self.k_neighbors]
                            logger.debug(f"Cluster {query_cluster_id}: {len(within_threshold)} neighbors within threshold, "
                                       f"using min K={self.k_neighbors} for connectivity")
                    else:
                        # Original behavior: exactly K neighbors
                        self.knn_graph[query_cluster_id] = neighbors[:self.k_neighbors]

        neighbor_counts = [len(neighbors) for neighbors in self.knn_graph.values()]
        if neighbor_counts:
            logger.debug(f"Built K-NN graph: min={min(neighbor_counts)}, "
                        f"max={max(neighbor_counts)}, "
                        f"avg={np.mean(neighbor_counts):.1f} neighbors per cluster")


    def get_neighbors_within_distance(self, cluster_id: str, max_distance: float) -> List[Tuple[str, float]]:
        """Find all clusters within specified distance of given cluster."""
        if cluster_id not in self.knn_graph:
            logger.warning(f"Cluster {cluster_id} not found in K-NN graph")
            return []

        neighbors = []
        for neighbor_id, distance in self.knn_graph[cluster_id]:
            if distance <= max_distance:
                neighbors.append((neighbor_id, distance))
            else:
                # Since neighbors are sorted by distance, we can break early
                break

        return neighbors

    def get_k_nearest_neighbors(self, cluster_id: str, k: int) -> List[Tuple[str, float]]:
        """Find K nearest neighbor clusters to given cluster."""
        if cluster_id not in self.knn_graph:
            logger.warning(f"Cluster {cluster_id} not found in K-NN graph")
            return []

        # Return up to k neighbors (may be fewer if cluster has fewer neighbors)
        return self.knn_graph[cluster_id][:k]

    def find_close_pairs(self, max_distance: float) -> List[Tuple[str, str, float]]:
        """Find all cluster pairs closer than max_distance."""
        close_pairs = []
        processed_pairs = set()

        for cluster_id, neighbors in self.knn_graph.items():
            for neighbor_id, distance in neighbors:
                if distance > max_distance:
                    # Since neighbors are sorted by distance, we can break early
                    break

                # Ensure each pair is only reported once (avoid duplicates)
                pair_key = tuple(sorted([cluster_id, neighbor_id]))
                if pair_key not in processed_pairs:
                    close_pairs.append((cluster_id, neighbor_id, distance))
                    processed_pairs.add(pair_key)

        return close_pairs

    def update_cluster(self, cluster_id: str, medoid_sequence: str, medoid_index: int) -> None:
        """Update graph when cluster medoid changes."""
        # For now, we rebuild the entire graph when any cluster changes
        # This is simple but not optimal - could be improved with incremental updates
        logger.debug(f"Updating cluster {cluster_id} - rebuilding K-NN graph")

        # Update the cluster in our data structures
        if cluster_id in self.clusters:
            # Recompute medoid
            new_medoid_idx = self._find_cluster_medoid(self.clusters[cluster_id])
            self.medoid_cache[cluster_id] = new_medoid_idx

            # Rebuild the graph
            self._build_knn_graph()
        else:
            logger.warning(f"Cannot update non-existent cluster {cluster_id}")

    def remove_cluster(self, cluster_id: str) -> None:
        """Remove cluster from proximity graph."""
        # Remove from all data structures
        if cluster_id in self.clusters:
            del self.clusters[cluster_id]
        if cluster_id in self.medoid_cache:
            del self.medoid_cache[cluster_id]
        if cluster_id in self.knn_graph:
            del self.knn_graph[cluster_id]

        # Remove this cluster from other clusters' neighbor lists
        for other_cluster_id in self.knn_graph:
            self.knn_graph[other_cluster_id] = [
                (neighbor_id, distance) for neighbor_id, distance in self.knn_graph[other_cluster_id]
                if neighbor_id != cluster_id
            ]

        logger.debug(f"Removed cluster {cluster_id}")

    def add_cluster(self, cluster_id: str, medoid_sequence: str, medoid_index: int) -> None:
        """Add new cluster to proximity graph."""
        # For now, we rebuild the entire graph when any cluster is added
        # This is simple but not optimal - could be improved with incremental updates
        logger.debug(f"Adding cluster {cluster_id} - rebuilding K-NN graph")

        # Add to clusters and compute medoid
        if cluster_id in self.clusters:
            new_medoid_idx = self._find_cluster_medoid(self.clusters[cluster_id])
            self.medoid_cache[cluster_id] = new_medoid_idx

            # Rebuild the graph
            self._build_knn_graph()
        else:
            logger.warning(f"Cannot add cluster {cluster_id} - cluster data not available")