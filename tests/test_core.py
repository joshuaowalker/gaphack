"""
Tests for the core clustering algorithm.
"""

import pytest
import numpy as np
from hypothesis import given, strategies as st, assume
from gaphack.core import GapOptimizedClustering, DistanceCache, GapCalculator, PersistentWorker


class TestGapOptimizedClustering:
    """Test suite for GapOptimizedClustering class."""
    
    def test_initialization(self):
        """Test that the clustering object initializes correctly."""
        clustering = GapOptimizedClustering()
        assert clustering.min_split == 0.01
        assert clustering.max_lump == 0.02
        assert clustering.target_percentile == 95
    
    def test_custom_parameters(self):
        """Test initialization with custom parameters."""
        clustering = GapOptimizedClustering(
            min_split=0.01,
            max_lump=0.03,
            target_percentile=90,
            num_threads=0  # Single-process mode for testing
        )
        assert clustering.min_split == 0.01
        assert clustering.max_lump == 0.03
        assert clustering.target_percentile == 90
        assert clustering.num_threads == 0
    
    def test_simple_clustering(self):
        """Test clustering with a simple distance matrix."""
        # Create a simple distance matrix with clear clusters
        # Cluster 1: sequences 0, 1 (close to each other)
        # Cluster 2: sequences 2, 3 (close to each other)
        # Large gap between clusters
        distance_matrix = np.array([
            [0.00, 0.01, 0.50, 0.51],  # seq 0
            [0.01, 0.00, 0.52, 0.53],  # seq 1
            [0.50, 0.52, 0.00, 0.01],  # seq 2
            [0.51, 0.53, 0.01, 0.00],  # seq 3
        ])
        
        clustering = GapOptimizedClustering()
        clusters, singletons, metrics = clustering.cluster(distance_matrix)
        
        # Should find 2 clusters
        assert len(clusters) == 2
        assert len(singletons) == 0
        
        # Check that sequences are correctly grouped
        cluster_sets = [set(c) for c in clusters]
        assert {0, 1} in cluster_sets
        assert {2, 3} in cluster_sets
    
    def test_singletons(self):
        """Test that isolated sequences become singletons."""
        # Create a distance matrix with one clear cluster and one isolated sequence
        distance_matrix = np.array([
            [0.00, 0.01, 0.02, 0.90],  # seq 0 (cluster)
            [0.01, 0.00, 0.01, 0.91],  # seq 1 (cluster)
            [0.02, 0.01, 0.00, 0.92],  # seq 2 (cluster)
            [0.90, 0.91, 0.92, 0.00],  # seq 3 (singleton)
        ])
        
        clustering = GapOptimizedClustering()
        clusters, singletons, metrics = clustering.cluster(distance_matrix)
        
        # Should find 1 cluster and 1 singleton
        assert len(clusters) == 1
        assert len(singletons) == 1
        assert set(clusters[0]) == {0, 1, 2}
        assert singletons[0] == 3
    
    def test_percentile_linkage(self):
        """Test percentile complete linkage distance calculation."""
        clustering = GapOptimizedClustering()
        
        # Simple distance matrix
        distance_matrix = np.array([
            [0.0, 0.1, 0.5, 0.6],
            [0.1, 0.0, 0.4, 0.7],
            [0.5, 0.4, 0.0, 0.2],
            [0.6, 0.7, 0.2, 0.0],
        ])
        
        # Calculate distance between clusters {0, 1} and {2, 3}
        cluster1 = {0, 1}
        cluster2 = {2, 3}
        
        # At 95th percentile, we expect close to the maximum distance
        dist = clustering._percentile_complete_linkage_distance(
            cluster1, cluster2, distance_matrix, 95.0
        )
        
        # The distances are: 0.5, 0.6, 0.4, 0.7
        # Sorted: 0.4, 0.5, 0.6, 0.7
        # 95th percentile should be close to 0.7
        assert 0.6 <= dist <= 0.7
    
    def test_gap_calculation(self):
        """Test that clustering produces meaningful results with a clear gap."""
        clustering = GapOptimizedClustering(num_threads=0)  # Single-process for testing
        
        # Create a distance matrix with a clear gap structure
        distance_matrix = np.array([
            [0.00, 0.01, 0.10, 0.11],  # Clear gap between
            [0.01, 0.00, 0.12, 0.13],  # intra (0.01) and
            [0.10, 0.12, 0.00, 0.01],  # inter (0.10+)
            [0.11, 0.13, 0.01, 0.00],
        ])
        
        clusters, singletons, metrics = clustering.cluster(distance_matrix)
        
        # Should produce 2 clusters with the clear gap structure
        assert len(clusters) == 2
        assert len(singletons) == 0
        assert metrics['best_config']['gap_size'] > 0
    
    def test_empty_distance_matrix(self):
        """Test handling of empty distance matrix."""
        clustering = GapOptimizedClustering(num_threads=0)  # Single-process for testing
        distance_matrix = np.array([]).reshape(0, 0)
        
        clusters, singletons, metrics = clustering.cluster(distance_matrix)
        
        assert len(clusters) == 0
        assert len(singletons) == 0
    
    def test_single_sequence(self):
        """Test clustering with a single sequence."""
        clustering = GapOptimizedClustering(num_threads=0)  # Single-process for testing
        distance_matrix = np.array([[0.0]])
        
        clusters, singletons, metrics = clustering.cluster(distance_matrix)
        
        assert len(clusters) == 0
        assert len(singletons) == 1
        assert singletons[0] == 0


class TestGapCalculator:
    """Comprehensive whitebox tests for GapCalculator class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.gap_calculator = GapCalculator(target_percentile=95)

    def test_initialization(self):
        """Test GapCalculator initialization with different percentiles."""
        calculator_95 = GapCalculator(95)
        assert calculator_95.target_percentile == 95

        calculator_90 = GapCalculator(90)
        assert calculator_90.target_percentile == 90

        # Test default
        default_calculator = GapCalculator()
        assert default_calculator.target_percentile == 95

    def test_empty_clusters_percentile_distance(self):
        """Test percentile distance calculation with empty clusters."""
        # Create minimal distance matrix
        distance_matrix = np.array([[0.0, 0.1], [0.1, 0.0]])
        cache = DistanceCache(distance_matrix)

        # Empty clusters have no measurable inter-cluster distances, so linkage
        # distance is infinite (keep split), matching Phase 1 behavior
        empty_cluster1 = set()
        empty_cluster2 = set()

        distance = self.gap_calculator.calculate_percentile_cluster_distance(
            empty_cluster1, empty_cluster2, cache
        )
        assert distance == float('inf')

    def test_single_element_clusters_percentile_distance(self):
        """Test percentile distance calculation with single-element clusters."""
        distance_matrix = np.array([
            [0.0, 0.1, 0.2],
            [0.1, 0.0, 0.3],
            [0.2, 0.3, 0.0]
        ])
        cache = DistanceCache(distance_matrix)

        cluster1 = {0}
        cluster2 = {1}

        # Single element clusters only have inter-cluster distance
        distance = self.gap_calculator.calculate_percentile_cluster_distance(
            cluster1, cluster2, cache
        )
        # Should return the distance between elements 0 and 1
        assert distance == 0.1

    def test_percentile_calculation_precision(self):
        """Test that percentile calculations are precise for known cases."""
        # Create distance matrix with known values
        distance_matrix = np.array([
            [0.0, 0.1, 0.2, 0.3],
            [0.1, 0.0, 0.4, 0.5],
            [0.2, 0.4, 0.0, 0.6],
            [0.3, 0.5, 0.6, 0.0]
        ])
        cache = DistanceCache(distance_matrix)

        # Test with clusters that will produce specific distance sets
        cluster1 = {0, 1}
        cluster2 = {2, 3}
        # inter-distances (between clusters only): [0.2, 0.3, 0.4, 0.5]

        distance = self.gap_calculator.calculate_percentile_cluster_distance(
            cluster1, cluster2, cache
        )

        # 95th percentile of 4 inter values: index = 3 * 0.95 = 2.85
        # -> 0.4 + 0.85 * (0.5 - 0.4) = 0.485
        expected_95th_percentile = 0.485
        assert abs(distance - expected_95th_percentile) < 1e-10

    def test_percentile_boundary_conditions(self):
        """Test percentile calculation at boundary conditions."""
        distance_matrix = np.array([
            [0.0, 0.1, 0.2],
            [0.1, 0.0, 0.3],
            [0.2, 0.3, 0.0]
        ])
        cache = DistanceCache(distance_matrix)

        # Test different percentiles
        for percentile in [0, 25, 50, 75, 95, 100]:
            calculator = GapCalculator(target_percentile=percentile)

            cluster1 = {0}
            cluster2 = {1, 2}

            distance = calculator.calculate_percentile_cluster_distance(
                cluster1, cluster2, cache
            )

            # Distance should be non-negative and finite
            assert distance >= 0
            assert np.isfinite(distance)

    @given(
        percentile=st.integers(min_value=1, max_value=100),
        matrix_size=st.integers(min_value=2, max_value=8)
    )
    def test_percentile_calculation_properties(self, percentile, matrix_size):
        """Property-based test for percentile calculation mathematical properties."""
        # Generate random symmetric distance matrix
        np.random.seed(42)  # For reproducibility
        random_matrix = np.random.rand(matrix_size, matrix_size)
        # Make symmetric and zero diagonal
        distance_matrix = (random_matrix + random_matrix.T) / 2
        np.fill_diagonal(distance_matrix, 0)

        cache = DistanceCache(distance_matrix)
        calculator = GapCalculator(target_percentile=percentile)

        # Generate random non-empty clusters
        cluster1_size = max(1, matrix_size // 3)
        cluster2_size = max(1, matrix_size // 3)

        all_indices = list(range(matrix_size))
        np.random.shuffle(all_indices)

        cluster1 = set(all_indices[:cluster1_size])
        cluster2 = set(all_indices[cluster1_size:cluster1_size + cluster2_size])

        # Skip if clusters overlap or are empty
        if cluster1.intersection(cluster2) or not cluster1 or not cluster2:
            return

        distance = calculator.calculate_percentile_cluster_distance(
            cluster1, cluster2, cache
        )

        # Mathematical properties that should always hold
        assert distance >= 0, "Distance must be non-negative"
        assert np.isfinite(distance), "Distance must be finite"

        # Distance should be bounded by the maximum distance in the matrix
        max_distance = np.max(distance_matrix)
        assert distance <= max_distance, f"Distance {distance} exceeds max {max_distance}"


class TestDistanceCache:
    """Comprehensive whitebox tests for DistanceCache class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.distance_matrix = np.array([
            [0.0, 0.1, 0.2, 0.3],
            [0.1, 0.0, 0.4, 0.5],
            [0.2, 0.4, 0.0, 0.6],
            [0.3, 0.5, 0.6, 0.0]
        ])
        self.cache = DistanceCache(self.distance_matrix)

    def test_cache_initialization(self):
        """Test DistanceCache initialization."""
        assert np.array_equal(self.cache.distance_matrix, self.distance_matrix)
        assert self.cache.intra_cache == {}
        assert self.cache.inter_cache == {}
        assert self.cache.global_intra_distances is None

    def test_intra_distances_single_element(self):
        """Test intra-cluster distances for single element cluster."""
        cluster = {0}
        distances = self.cache.get_intra_distances(cluster)

        # Single element cluster has no intra-distances
        assert distances == ()

    def test_intra_distances_two_elements(self):
        """Test intra-cluster distances for two element cluster."""
        cluster = {0, 1}
        distances = self.cache.get_intra_distances(cluster)

        # Two element cluster has one distance
        assert distances == (0.1,)

    def test_intra_distances_multiple_elements(self):
        """Test intra-cluster distances for larger cluster."""
        cluster = {0, 1, 2}
        distances = self.cache.get_intra_distances(cluster)

        # Three element cluster has three pairwise distances
        # Distances: (0,1)=0.1, (0,2)=0.2, (1,2)=0.4
        # Sorted: [0.1, 0.2, 0.4]
        assert distances == (0.1, 0.2, 0.4)

    def test_intra_distances_caching(self):
        """Test that intra-distances are properly cached."""
        cluster = {0, 1, 2}

        # First call should compute and cache
        distances1 = self.cache.get_intra_distances(cluster)
        assert frozenset(cluster) in self.cache.intra_cache

        # Second call should return cached result (same object)
        distances2 = self.cache.get_intra_distances(cluster)
        assert distances1 is distances2

    def test_inter_distances_basic(self):
        """Test basic inter-cluster distance calculation."""
        cluster1 = {0}
        cluster2 = {1}

        distances = self.cache.get_inter_distances(cluster1, cluster2)

        # Single element clusters have one inter-distance
        assert distances == (0.1,)

    def test_inter_distances_multiple_elements(self):
        """Test inter-cluster distances with multiple elements."""
        cluster1 = {0, 1}
        cluster2 = {2, 3}

        distances = self.cache.get_inter_distances(cluster1, cluster2)

        # Expected distances: (0,2)=0.2, (0,3)=0.3, (1,2)=0.4, (1,3)=0.5
        # Sorted: [0.2, 0.3, 0.4, 0.5]
        assert distances == (0.2, 0.3, 0.4, 0.5)

    def test_inter_distances_caching(self):
        """Test that inter-distances are properly cached."""
        cluster1 = {0, 1}
        cluster2 = {2, 3}

        # First call should compute and cache
        distances1 = self.cache.get_inter_distances(cluster1, cluster2)
        cache_key = frozenset([frozenset(cluster1), frozenset(cluster2)])
        assert cache_key in self.cache.inter_cache

        # Second call should return cached result
        distances2 = self.cache.get_inter_distances(cluster1, cluster2)
        assert distances1 is distances2

        # Reverse order should also hit cache
        distances3 = self.cache.get_inter_distances(cluster2, cluster1)
        assert distances1 is distances3

    def test_cache_coherency_with_nan_values(self):
        """Test cache behavior with NaN values in distance matrix."""
        # Create matrix with NaN values
        matrix_with_nan = np.array([
            [0.0, 0.1, np.nan],
            [0.1, 0.0, 0.2],
            [np.nan, 0.2, 0.0]
        ])
        cache = DistanceCache(matrix_with_nan)

        cluster = {0, 2}
        distances = cache.get_intra_distances(cluster)

        # NaN values should be filtered out
        # Only valid distances should remain (none in this case)
        assert distances == ()

    def test_cache_memory_efficiency(self):
        """Test that cache uses tuples for memory efficiency."""
        cluster = {0, 1, 2}
        distances = self.cache.get_intra_distances(cluster)

        # Returned distances should be immutable tuple
        assert isinstance(distances, tuple)

        # Cached value should also be tuple
        cached_value = self.cache.intra_cache[frozenset(cluster)]
        assert isinstance(cached_value, tuple)

    @given(
        cluster_size=st.integers(min_value=1, max_value=6),
        matrix_size=st.integers(min_value=3, max_value=10)
    )
    def test_distance_cache_properties(self, cluster_size, matrix_size):
        """Property-based test for distance cache mathematical properties."""
        assume(cluster_size <= matrix_size)

        # Generate random symmetric distance matrix
        np.random.seed(42)
        random_matrix = np.random.rand(matrix_size, matrix_size)
        distance_matrix = (random_matrix + random_matrix.T) / 2
        np.fill_diagonal(distance_matrix, 0)

        cache = DistanceCache(distance_matrix)

        # Generate random cluster
        indices = list(range(matrix_size))
        np.random.shuffle(indices)
        cluster = set(indices[:cluster_size])

        distances = cache.get_intra_distances(cluster)

        # Properties that should always hold
        assert isinstance(distances, tuple), "Distances should be tuple"
        assert all(d >= 0 for d in distances), "All distances should be non-negative"
        assert distances == tuple(sorted(distances)), "Distances should be sorted"

        # Number of distances should follow combinatorial formula
        expected_count = max(0, cluster_size * (cluster_size - 1) // 2)
        assert len(distances) == expected_count, f"Expected {expected_count} distances, got {len(distances)}"


class TestIncrementalGapCalculation:
    """Tests for incremental gap calculation accuracy and performance."""

    def setup_method(self):
        """Set up test fixtures."""
        self.distance_matrix = np.array([
            [0.0, 0.01, 0.50, 0.51],  # Clear two-cluster structure
            [0.01, 0.0, 0.52, 0.53],
            [0.50, 0.52, 0.0, 0.01],
            [0.51, 0.53, 0.01, 0.0]
        ])
        self.cache = DistanceCache(self.distance_matrix)
        self.gap_calculator = GapCalculator(target_percentile=95)

    def test_incremental_vs_full_calculation_consistency(self):
        """Test that linkage distance matches a direct inter-distance percentile calculation."""
        cluster1 = {0, 1}
        cluster2 = {2, 3}

        linkage_distance = self.gap_calculator.calculate_percentile_cluster_distance(
            cluster1, cluster2, self.cache
        )

        # Linkage uses only the distances between the two clusters
        inter = sorted(self.cache.get_inter_distances(cluster1, cluster2))
        full_distance = float(np.percentile(inter, 95))

        # Should be identical (within floating point precision)
        assert abs(linkage_distance - full_distance) < 1e-10

    def test_incremental_calculation_edge_cases(self):
        """Test incremental calculation with edge cases."""
        # Test with empty distance lists
        cluster1 = {0}
        cluster2 = {1}

        distance = self.gap_calculator.calculate_percentile_cluster_distance(
            cluster1, cluster2, self.cache
        )

        # Single inter-distance should be returned as-is
        assert distance == 0.01

    def test_percentile_index_calculation_accuracy(self):
        """Test that percentile calculation handles edge cases correctly."""
        cluster1 = {0, 1, 2}
        cluster2 = {3}
        # 3 inter-distances: (0,3), (1,3), (2,3)

        distance = self.gap_calculator.calculate_percentile_cluster_distance(
            cluster1, cluster2, self.cache
        )

        inter = sorted(self.cache.get_inter_distances(cluster1, cluster2))
        expected = float(np.percentile(inter, 95))

        assert abs(distance - expected) < 1e-10


class TestPersistentWorker:
    """Comprehensive tests for PersistentWorker multiprocessing class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.distance_matrix = np.array([
            [0.0, 0.1, 0.2, 0.3],
            [0.1, 0.0, 0.4, 0.5],
            [0.2, 0.4, 0.0, 0.6],
            [0.3, 0.5, 0.6, 0.0]
        ])
        self.worker = PersistentWorker(
            distance_matrix=self.distance_matrix,
            min_split=0.01,
            max_lump=0.05,
            target_percentile=95
        )

    def test_worker_initialization(self):
        """Test PersistentWorker initialization."""
        assert np.array_equal(self.worker.distance_matrix, self.distance_matrix)
        assert self.worker.min_split == 0.01
        assert self.worker.max_lump == 0.05
        assert self.worker.target_percentile == 95
        assert isinstance(self.worker.cache, DistanceCache)
        assert isinstance(self.worker.gap_calculator, GapCalculator)
        assert self.worker.current_clusters is None

    def test_offset_to_pair_conversion(self):
        """Test mathematical offset to (i,j) pair conversion."""
        n_clusters = 4

        # Test specific known conversions
        test_cases = [
            (0, (0, 1)),  # First pair
            (1, (0, 2)),  # Second pair
            (2, (0, 3)),  # Third pair
            (3, (1, 2)),  # Fourth pair
            (4, (1, 3)),  # Fifth pair
            (5, (2, 3)),  # Sixth pair (last for n=4)
        ]

        for offset, expected_pair in test_cases:
            i, j = self.worker.offset_to_pair(offset, n_clusters)
            assert (i, j) == expected_pair, f"Offset {offset} should map to {expected_pair}, got ({i}, {j})"

    def test_offset_to_pair_mathematical_properties(self):
        """Test mathematical properties of offset to pair conversion."""
        for n_clusters in range(2, 8):
            max_pairs = n_clusters * (n_clusters - 1) // 2

            for offset in range(max_pairs):
                i, j = self.worker.offset_to_pair(offset, n_clusters)

                # Mathematical properties that should always hold
                assert 0 <= i < n_clusters, f"i={i} out of range for n={n_clusters}"
                assert 0 <= j < n_clusters, f"j={j} out of range for n={n_clusters}"
                assert i < j, f"i={i} should be less than j={j} for upper triangle"

    def test_offset_to_pair_invalid_inputs(self):
        """Test offset to pair conversion with invalid inputs."""
        n_clusters = 4
        max_pairs = n_clusters * (n_clusters - 1) // 2  # 6 pairs for n=4

        # Test negative offset
        with pytest.raises(ValueError, match="Offset must be non-negative"):
            self.worker.offset_to_pair(-1, n_clusters)

        # Test offset beyond maximum
        with pytest.raises(ValueError, match="Invalid offset"):
            self.worker.offset_to_pair(max_pairs, n_clusters)

    def test_offset_to_pair_coverage(self):
        """Test that offset conversion covers all upper triangle pairs exactly once."""
        n_clusters = 5
        max_pairs = n_clusters * (n_clusters - 1) // 2

        # Generate all pairs from offsets
        generated_pairs = set()
        for offset in range(max_pairs):
            i, j = self.worker.offset_to_pair(offset, n_clusters)
            generated_pairs.add((i, j))

        # Generate expected upper triangle pairs
        expected_pairs = set()
        for i in range(n_clusters):
            for j in range(i + 1, n_clusters):
                expected_pairs.add((i, j))

        # Should be identical sets
        assert generated_pairs == expected_pairs, "Offset conversion should cover all upper triangle pairs exactly once"

    def test_update_clusters_functionality(self):
        """Test cluster state update functionality."""
        clusters_list = [[0, 1], [2, 3]]

        self.worker.update_clusters(clusters_list)

        # Check that clusters were converted to sets
        assert self.worker.current_clusters == [{0, 1}, {2, 3}]

        # Verify that global caches were refreshed (we can't directly test cache state
        # but we can verify the method was called without error)
        assert self.worker.current_clusters is not None

    @given(
        n_clusters=st.integers(min_value=2, max_value=10),
        offset_fraction=st.floats(min_value=0.0, max_value=0.99)
    )
    def test_offset_conversion_properties(self, n_clusters, offset_fraction):
        """Property-based test for offset conversion mathematical properties."""
        max_pairs = n_clusters * (n_clusters - 1) // 2
        offset = int(offset_fraction * max_pairs)

        i, j = self.worker.offset_to_pair(offset, n_clusters)

        # Properties that should always hold
        assert isinstance(i, int), "i should be integer"
        assert isinstance(j, int), "j should be integer"
        assert 0 <= i < n_clusters, f"i={i} out of range"
        assert 0 <= j < n_clusters, f"j={j} out of range"
        assert i < j, f"Should maintain upper triangle property: i={i} < j={j}"


class TestMultiprocessingIntegration:
    """Integration tests for multiprocessing components."""

    def setup_method(self):
        """Set up test fixtures."""
        self.distance_matrix = np.array([
            [0.0, 0.01, 0.50, 0.51],  # Two clear clusters
            [0.01, 0.0, 0.52, 0.53],
            [0.50, 0.52, 0.0, 0.01],
            [0.51, 0.53, 0.01, 0.0]
        ])

    def test_single_vs_multiprocess_consistency(self):
        """Test that single-process and multiprocess modes produce identical results."""
        # Single-process mode
        clustering_single = GapOptimizedClustering(num_threads=0)
        clusters_single, singletons_single, metrics_single = clustering_single.cluster(self.distance_matrix)

        # Multiprocess mode (if available)
        clustering_multi = GapOptimizedClustering(num_threads=2)
        clusters_multi, singletons_multi, metrics_multi = clustering_multi.cluster(self.distance_matrix)

        # Results should be identical
        assert len(clusters_single) == len(clusters_multi)
        assert len(singletons_single) == len(singletons_multi)

        # Convert to sets for comparison (order may differ)
        clusters_single_sets = [set(c) for c in clusters_single]
        clusters_multi_sets = [set(c) for c in clusters_multi]

        # Should contain the same clusters
        for cluster in clusters_single_sets:
            assert cluster in clusters_multi_sets

        for cluster in clusters_multi_sets:
            assert cluster in clusters_single_sets

    def test_workload_distribution_coverage(self):
        """Test that workload distribution covers all cluster pairs."""
        n_clusters = 6
        max_pairs = n_clusters * (n_clusters - 1) // 2
        num_workers = 3

        worker = PersistentWorker(
            distance_matrix=np.eye(n_clusters),  # Dummy matrix
            min_split=0.01,
            max_lump=0.05,
            target_percentile=95
        )

        # Track which pairs each worker would process
        all_processed_pairs = set()

        for worker_id in range(num_workers):
            worker_pairs = set()

            # Simulate workload distribution
            for global_offset in range(worker_id, max_pairs, num_workers):
                i, j = worker.offset_to_pair(global_offset, n_clusters)
                worker_pairs.add((i, j))

            # No overlap between workers
            assert not worker_pairs.intersection(all_processed_pairs)
            all_processed_pairs.update(worker_pairs)

        # All pairs should be covered
        expected_pairs = set()
        for i in range(n_clusters):
            for j in range(i + 1, n_clusters):
                expected_pairs.add((i, j))

        assert all_processed_pairs == expected_pairs

    def test_worker_persistence_benefits(self):
        """Test that worker persistence provides caching benefits."""
        worker = PersistentWorker(
            distance_matrix=self.distance_matrix,
            min_split=0.01,
            max_lump=0.05,
            target_percentile=95
        )

        # Update clusters to initialize caches
        clusters_list = [[0, 1], [2, 3]]
        worker.update_clusters(clusters_list)

        # Access cache multiple times - should hit cache after first access
        cluster1 = {0, 1}

        # First access - computes and caches
        distances1 = worker.cache.get_intra_distances(cluster1)

        # Second access - should return cached result (same object)
        distances2 = worker.cache.get_intra_distances(cluster1)

        # Should be the same cached object
        assert distances1 is distances2

    def test_error_handling_in_multiprocessing_context(self):
        """Test error handling in multiprocessing context."""
        # Test with invalid distance matrix
        invalid_matrix = np.array([[0.0, -1.0], [-1.0, 0.0]])  # Negative distances

        clustering = GapOptimizedClustering(num_threads=0)  # Single process for clear error

        # Should handle gracefully (implementation may vary)
        try:
            clusters, singletons, metrics = clustering.cluster(invalid_matrix)
            # If it succeeds, verify results are reasonable
            assert isinstance(clusters, list)
            assert isinstance(singletons, list)
            assert isinstance(metrics, dict)
        except (ValueError, np.linalg.LinAlgError):
            # If it fails, that's also acceptable for invalid input
            pass

class TestMaxLumpEnforcement:
    """Regression tests for the max_lump merge gate and best-config selection.

    Covers two failure modes found on real curation data (ca04 case):
    1. The Phase 2 merge gate pooled intra-cluster distances into its percentile,
       so a large cluster could absorb a small distant one (the inter distances
       being a tiny fraction of the pooled list) and the run degenerated to a
       single full-lump cluster whose undefined gap (0.0) beat every real partition.
    2. The configuration entering Phase 2 was never seeded into best-config
       tracking, so a correct partition could be lost to the merge path.
    """

    def _make_core_plus_pair_matrix(self):
        """40 tight core sequences plus a distant 2-sequence pair.

        With pooled percentile linkage the 80 inter distances are only ~9% of
        the merged distance list, so p90/p95 land inside the tiny core distances
        and the max_lump gate never fires. Inter-only linkage sees 0.04 > 0.02.
        """
        n = 42
        matrix = np.full((n, n), 0.04)
        np.fill_diagonal(matrix, 0.0)
        for i in range(40):
            for j in range(40):
                if i != j:
                    matrix[i, j] = 0.002
        matrix[40, 41] = matrix[41, 40] = 0.001
        return matrix

    def test_asymmetric_swallow_blocked(self):
        """A large cluster must not absorb a small cluster beyond max_lump."""
        matrix = self._make_core_plus_pair_matrix()

        for gap_method in ['local', 'global']:
            clustering = GapOptimizedClustering(
                num_threads=0, show_progress=False, gap_method=gap_method
            )
            clusters, singletons, metrics = clustering.cluster(matrix)

            cluster_sets = [set(c) for c in clusters]
            assert set(range(40)) in cluster_sets, f"core cluster lost ({gap_method})"
            assert {40, 41} in cluster_sets, f"distant pair was swallowed ({gap_method})"
            assert metrics['best_config']['gap_size'] > 0

    def test_linkage_distance_uses_inter_distances_only(self):
        """Merge gate linkage must reflect between-cluster distances, not pooled ones."""
        from gaphack.core import LocalGapCalculator

        matrix = self._make_core_plus_pair_matrix()
        cache = DistanceCache(matrix)
        core = set(range(40))
        pair = {40, 41}

        for calculator in [GapCalculator(target_percentile=95),
                           LocalGapCalculator(alpha=0.0, max_lump=0.02)]:
            distance = calculator.calculate_percentile_cluster_distance(core, pair, cache)
            assert abs(distance - 0.04) < 1e-10, \
                f"{type(calculator).__name__} linkage {distance} should equal inter distance 0.04"

    def test_initial_phase2_config_is_tracked(self):
        """Two clean species within max_lump: the pre-merge partition must win."""
        n = 10
        matrix = np.full((n, n), 0.015)
        np.fill_diagonal(matrix, 0.0)
        for group in (range(0, 5), range(5, 10)):
            for i in group:
                for j in group:
                    if i != j:
                        matrix[i, j] = 0.001

        clustering = GapOptimizedClustering(num_threads=0, show_progress=False)
        clusters, singletons, metrics = clustering.cluster(matrix)

        cluster_sets = [set(c) for c in clusters]
        assert {0, 1, 2, 3, 4} in cluster_sets
        assert {5, 6, 7, 8, 9} in cluster_sets
        assert metrics['best_config']['gap_size'] > 0

    def test_single_species_still_lumps(self):
        """A tight single species (all distances below min_split) still fully lumps."""
        n = 8
        matrix = np.full((n, n), 0.003)
        np.fill_diagonal(matrix, 0.0)

        clustering = GapOptimizedClustering(num_threads=0, show_progress=False)
        clusters, singletons, metrics = clustering.cluster(matrix)

        assert len(clusters) == 1
        assert set(clusters[0]) == set(range(n))
        assert singletons == []


class TestMergeTieBreaking:
    """Tests for tie_break_epsilon: distance-aware ranking of near-tied merges.

    Background (kat/oly probe, 2026-08-21): candidate merges whose gap scores
    differ by less than metric noise can steer a small cluster into a large
    distant cluster (percentile dilution) instead of its actual neighbor. With
    tie_break_epsilon > 0, gaps are quantized into epsilon buckets and ties
    resolve by smaller merge distance.
    """

    def test_key_semantics(self):
        from gaphack.core import _merge_candidate_key

        # epsilon off: pure gap comparison, distance ignored
        assert _merge_candidate_key(1.0, 0.5, 0.0) > _merge_candidate_key(0.9, 0.001, 0.0)
        assert not (_merge_candidate_key(1.0, 0.5, 0.0) > _merge_candidate_key(1.0, 0.001, 0.0))

        # epsilon on: same bucket -> smaller distance wins
        assert _merge_candidate_key(1.0001, 0.012, 0.001) < _merge_candidate_key(1.0002, 0.003, 0.001)
        assert _merge_candidate_key(1.0002, 0.003, 0.001) > _merge_candidate_key(1.0009, 0.012, 0.001)
        # different bucket -> larger gap wins regardless of distance
        assert _merge_candidate_key(1.002, 0.012, 0.001) > _merge_candidate_key(1.0002, 0.003, 0.001)

        # -inf sentinel loses to any finite candidate
        assert _merge_candidate_key(-1e9, 0.02, 0.001) > _merge_candidate_key(float('-inf'), -1.0, 0.001)

    def test_epsilon_zero_matches_default_behavior(self):
        """tie_break_epsilon=0 must reproduce the default path exactly."""
        rng = np.random.default_rng(7)
        n = 24
        m = rng.uniform(0.001, 0.03, size=(n, n))
        m = (m + m.T) / 2
        np.fill_diagonal(m, 0.0)

        base = GapOptimizedClustering(num_threads=0, show_progress=False)
        eps0 = GapOptimizedClustering(num_threads=0, show_progress=False, tie_break_epsilon=0.0)
        c1, s1, _ = base.cluster(m.copy())
        c2, s2, _ = eps0.cluster(m.copy())
        assert sorted(map(sorted, c1)) == sorted(map(sorted, c2))
        assert sorted(s1) == sorted(s2)

    def test_clear_cut_case_unaffected(self):
        """Well-separated clusters cluster identically with tie-breaking on."""
        distance_matrix = np.array([
            [0.00, 0.01, 0.10, 0.11],
            [0.01, 0.00, 0.12, 0.13],
            [0.10, 0.12, 0.00, 0.01],
            [0.11, 0.13, 0.01, 0.00],
        ])
        clustering = GapOptimizedClustering(num_threads=0, show_progress=False,
                                            tie_break_epsilon=0.001)
        clusters, singletons, metrics = clustering.cluster(distance_matrix)
        cluster_sets = [set(c) for c in clusters]
        assert {0, 1} in cluster_sets
        assert {2, 3} in cluster_sets

    @pytest.mark.slow
    def test_kat_oly_knife_edge(self):
        """Real-data knife edge: tie-breaking keeps katarinae out of olympiana.

        Under default settings the gap-greedy path lumps 5 clearly-katarinae
        records into the 150-member olympiana cluster via a knife-edge record
        (impure vs pure differ by 0.0002 in the objective). With
        tie_break_epsilon=0.001 the partition is label-pure.
        """
        import re
        import shutil
        from pathlib import Path
        from gaphack.utils import load_sequences_from_fasta, calculate_distance_matrix

        if shutil.which('spoa') is None:
            pytest.skip("spoa binary not available")
        fixture = Path("tests/test_data/russula_kat_oly_191.fasta")
        if not fixture.exists():
            pytest.skip("kat/oly fixture not available")

        sequences, headers, hm = load_sequences_from_fasta(str(fixture))
        labels = [re.search(r'name="Russula (\w+)"', hm[h]).group(1) for h in headers]
        dm = calculate_distance_matrix(sequences, show_progress=False)

        clustering = GapOptimizedClustering(num_threads=0, show_progress=False,
                                            tie_break_epsilon=0.001)
        clusters, singletons, _ = clustering.cluster(dm)

        for cluster in clusters:
            species = {labels[x] for x in cluster}
            assert len(species) == 1, f"label-impure cluster: {sorted(species)}"

    def test_auto_epsilon_resolution(self):
        """'auto' derives half the distance-lattice quantum from normalization length."""
        c = GapOptimizedClustering(tie_break_epsilon="auto", num_threads=0, show_progress=False)
        assert c._resolve_tie_break_epsilon(700) == pytest.approx(1.0 / 1400)
        assert c._resolve_tie_break_epsilon(350) == pytest.approx(1.0 / 700)
        # No normalization length available -> tie-breaking disabled
        assert c._resolve_tie_break_epsilon(None) == 0.0
        assert c._resolve_tie_break_epsilon(0) == 0.0

        # Numeric values pass through regardless of normalization length
        c_num = GapOptimizedClustering(tie_break_epsilon=0.001)
        assert c_num._resolve_tie_break_epsilon(700) == 0.001
        assert c_num._resolve_tie_break_epsilon(None) == 0.001

        # Invalid values rejected at construction
        with pytest.raises(ValueError):
            GapOptimizedClustering(tie_break_epsilon=-0.5)
        with pytest.raises(ValueError):
            GapOptimizedClustering(tie_break_epsilon="bogus")

    def test_auto_epsilon_without_length_matches_default(self):
        """auto with no normalization length behaves exactly like eps=0."""
        rng = np.random.default_rng(11)
        n = 20
        m = rng.uniform(0.001, 0.03, size=(n, n))
        m = (m + m.T) / 2
        np.fill_diagonal(m, 0.0)

        base = GapOptimizedClustering(num_threads=0, show_progress=False)
        auto = GapOptimizedClustering(num_threads=0, show_progress=False, tie_break_epsilon="auto")
        c1, s1, _ = base.cluster(m.copy())
        c2, s2, _ = auto.cluster(m.copy())
        assert sorted(map(sorted, c1)) == sorted(map(sorted, c2))
        assert sorted(s1) == sorted(s2)


class TestUndefinedGap:
    """A configuration with no pairs on one side has no gap: one cluster (none between), or
    with the global gap all singletons (none within). It is reported as None; it still
    competes as 0.0 inside, so the clusters are those of 0.8.0."""

    L = 600.0

    def _line(self, positions):
        x = np.array(positions, dtype=float)
        return np.abs(x[:, None] - x[None, :]) / self.L

    def _cluster(self, matrix, gap_method, histogram=False):
        from gaphack.gap_histogram import HistogramGapClustering
        cls = HistogramGapClustering if histogram else GapOptimizedClustering
        clustering = cls(min_split=(6 + 1e-6) / self.L, max_lump=(12 + 1e-6) / self.L,
                         gap_method=gap_method, show_progress=False, single_process=True)
        return clustering.cluster(matrix)

    @pytest.mark.parametrize("gap_method, histogram", [("global", False), ("global", True), ("local", False)])
    def test_one_cluster(self, gap_method, histogram):
        # Everything within min-split of everything: one cluster after the fast merges
        clusters, singletons, metrics = self._cluster(self._line([0, 1, 2, 3, 4, 5]), gap_method, histogram)
        assert len(clusters) == 1 and singletons == []
        best = metrics['best_config']
        assert best['gap_size'] is None
        if gap_method == 'global':
            assert all(v == {'gap_size': None, 'gap_exists': False, 'intra_upper': None, 'inter_lower': None}
                       for v in best['gap_metrics'].values())
        else:
            assert best['gap_metrics'] is None

    @pytest.mark.parametrize("histogram", [False, True])
    def test_all_singletons_with_the_global_gap(self, histogram):
        # Farther apart than max-lump: nothing merges, so there are no pairs within clusters
        clusters, singletons, metrics = self._cluster(self._line([0, 20, 40]), "global", histogram)
        assert clusters == [] and len(singletons) == 3
        assert metrics['best_config']['gap_size'] is None

    def test_all_singletons_with_the_local_gap_are_measured(self):
        # The local gap gives a single sequence a width of 0: its gap is a number
        _, _, metrics = self._cluster(self._line([0, 20, 40]), "local")
        assert metrics['best_config']['gap_size'] > 0

    def test_a_measured_gap_is_a_number_and_json_has_no_nan(self):
        import json
        clusters, _, metrics = self._cluster(self._line([0, 1, 2, 30, 31, 32]), "global")
        assert sorted(map(sorted, clusters)) == [[0, 1, 2], [3, 4, 5]]
        assert metrics['best_config']['gap_size'] == pytest.approx((28 - 2) / self.L, abs=1 / self.L)
        text = json.dumps(metrics)
        assert "NaN" not in text and "Infinity" not in text


class TestRulesOf090:
    """Full mode under the rules shared with target mode since 0.9.0: a presumed width for the
    local gap, gaps compared within GAP_TIE_TOLERANCE with ties to the more merged configuration,
    and, given the sequences, identical sequences once and rows in content order."""

    L = 600.0

    def _matrix(self, positions, order=None):
        x = np.array(positions, dtype=float)
        if order is not None:
            x = x[order]
        return np.abs(x[:, None] - x[None, :]) / self.L

    def _clustering(self, **settings):
        return GapOptimizedClustering(min_split=(6 + 1e-6) / self.L, max_lump=(12 + 1e-6) / self.L,
                                      show_progress=False, single_process=True, gap_method="local", **settings)

    def test_defaults_and_previous_rules(self):
        from gaphack.core import GAP_TIE_TOLERANCE, PREVIOUS_GAP_RULES
        c = GapOptimizedClustering(min_split=0.01)
        assert c.presumed_width == pytest.approx(0.005) and c.width_floor == pytest.approx(0.005)
        assert c.gap_tie_tolerance == GAP_TIE_TOLERANCE and c.gap_ties == "merged"
        assert c.count_identical_once and c.content_order
        old = GapOptimizedClustering(**PREVIOUS_GAP_RULES)
        assert old.width_floor == 0.0 and old.gap_tie_tolerance == 0.0 and old.gap_ties == "split"
        for bad in (dict(presumed_width=-1), dict(gap_tie_tolerance=-1), dict(gap_ties="sideways")):
            with pytest.raises(ValueError):
                GapOptimizedClustering(**bad)

    def test_local_gap_floors_widths(self):
        from gaphack.core import DistanceCache, LocalGapCalculator
        matrix = self._matrix([0, 10, 10.5])
        cache = DistanceCache(matrix)
        clusters = [{0}, {1, 2}]
        plain = LocalGapCalculator().calculate_cluster_gap(0, clusters, cache)
        floored = LocalGapCalculator(width_floor=3 / self.L).calculate_cluster_gap(0, clusters, cache)
        assert plain - floored == pytest.approx(3 * 3 / self.L)     # three percentiles, 3 wide each
        pair = LocalGapCalculator(width_floor=3 / self.L).calculate_cluster_gap(1, clusters, cache)
        # 0.5 wide, taken as 3; its distance to the singleton at the 10th, 5th and 0th percentile
        assert pair == pytest.approx((10.05 + 10.025 + 10 - 3 * 3) / self.L)

    def test_ties(self):
        g = 8 / 609
        below = float(np.nextafter(g, -1.0))
        merged, split = self._clustering(), self._clustering(gap_ties="split")
        assert merged._better_gap(below, g) and not split._better_gap(below, g)
        assert merged._better_gap(g + 1e-6, g) and split._better_gap(g + 1e-6, g)
        assert not merged._better_gap(g - 1e-6, g)
        exact = self._clustering(gap_ties="split", gap_tie_tolerance=0.0)
        assert exact._better_gap(float(np.nextafter(g, 1.0)), g)    # rounding decides

    def test_content_order_removes_the_input_order(self):
        from gaphack.core import PREVIOUS_GAP_RULES
        positions = [3, 3, 7, 10, 12, 12, 16, 20, 24, 39]
        names = [f"S{chr(65 + i)}" for i in range(len(positions))]

        def partition(order, sequences, **settings):
            found, lone, _ = self._clustering(**settings).cluster(
                self._matrix(positions, order), normalization_length=600,
                sequences=None if sequences is None else [sequences[i] for i in order])
            return ({frozenset(order[j] for j in c) for c in found}, {order[j] for j in lone})

        forward, backward = list(range(len(positions))), list(range(len(positions)))[::-1]
        assert (partition(forward, None, **PREVIOUS_GAP_RULES)
                != partition(backward, None, **PREVIOUS_GAP_RULES))      # the order decided a tie
        assert partition(forward, names) == partition(backward, names)

    def test_identical_sequences_count_once(self):
        # Two identical records with nothing within max-lump: the pair is one row, and comes back
        # as a cluster of its own
        positions = [0, 0, 20, 40]
        found, lone, info = self._clustering().cluster(self._matrix(positions), normalization_length=600,
                                                       sequences=["AAAA", "aaaa", "CCCC", "GGGG"])
        assert info["distinct_sequences"] == 3
        assert [0, 1] in [sorted(c) for c in found]
        assert 0 not in lone and 1 not in lone

    def test_histogram_clustering_takes_sequences_too(self):
        from gaphack.gap_histogram import HistogramGapClustering
        positions = [3, 3, 7, 10, 12, 12, 16, 20, 24, 39]
        names = [f"S{chr(65 + i)}" for i in range(len(positions))]
        clustering = HistogramGapClustering(min_split=(6 + 1e-6) / self.L, max_lump=(12 + 1e-6) / self.L,
                                            show_progress=False, gap_method="global")
        a = clustering.cluster(self._matrix(positions), 600, names)
        order = list(range(len(positions)))[::-1]
        b = clustering.cluster(self._matrix(positions, order), 600, [names[i] for i in order])
        assert {frozenset(c) for c in a[0]} == {frozenset(order[j] for j in c) for c in b[0]}
