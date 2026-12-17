"""
Tests for target mode clustering functionality.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch
import tempfile
from pathlib import Path

from gaphack.target_clustering import TargetModeClustering, prominent_peaks, ranked_gap
from gaphack.distance_providers import PrecomputedDistanceProvider


class TestTargetModeClustering:

    def setup_method(self):
        """Set up test fixtures."""
        self.clustering = TargetModeClustering(
            min_split=0.01,
            max_lump=0.05,
            target_percentile=95,
            show_progress=False
        )

    def _generate_test_sequences(self, n: int):
        """Generate test sequences for a given matrix size."""
        base_sequences = ["ATCG", "GCTA", "CGAT", "TAGC", "AGTC", "CTAG", "GATC", "TCGA"]
        return [base_sequences[i % len(base_sequences)] + str(i) for i in range(n)]
    
    def test_init(self):
        """Test TargetModeClustering initialization."""
        assert self.clustering.min_split == 0.01
        assert self.clustering.max_lump == 0.05
        assert self.clustering.target_percentile == 95
        assert self.clustering.show_progress is False
    
    def test_single_target_simple_case(self):
        """Test target clustering with single target and simple distance matrix."""
        # Create a simple 4x4 distance matrix
        # Target sequence (index 0) is closest to sequence 1 (distance 0.02)
        # then to sequence 2 (distance 0.04), then sequence 3 (distance 0.06)
        distance_matrix = np.array([
            [0.0,  0.02, 0.04, 0.06],  # target sequence
            [0.02, 0.0,  0.07, 0.08],  # closest to target
            [0.04, 0.07, 0.0,  0.09],  # second closest to target
            [0.06, 0.08, 0.09, 0.0]    # farthest from target
        ])

        target_indices = [0]

        sequences = self._generate_test_sequences(len(distance_matrix))
        distance_provider = PrecomputedDistanceProvider(distance_matrix)
        target_cluster, remaining, metrics = self.clustering.cluster(distance_provider, target_indices, sequences)
        
        # Should include target (0), closest sequence (1), and second closest (2)
        # but not farthest (3) since it exceeds max_lump threshold
        assert 0 in target_cluster  # target sequence always included
        assert 1 in target_cluster  # closest sequence should be included  
        assert len(target_cluster) >= 2  # at least target + one other
        
        # Check that remaining sequences are those not in target cluster
        expected_remaining = set(range(4)) - set(target_cluster)
        assert set(remaining) == expected_remaining
        
        # Check metrics structure
        assert 'best_config' in metrics
        assert 'gap_history' in metrics
        assert metrics['best_config']['gap_size'] >= 0
    
    def test_multiple_target_seeds(self):
        """Test target clustering with multiple seed sequences."""
        # 5x5 matrix where sequences 0 and 1 are target seeds
        # and sequence 2 is close to both (should be merged)
        distance_matrix = np.array([
            [0.0,  0.01, 0.03, 0.08, 0.09],  # target seed 1
            [0.01, 0.0,  0.02, 0.08, 0.09],  # target seed 2
            [0.03, 0.02, 0.0,  0.07, 0.08],  # close to both seeds
            [0.08, 0.08, 0.07, 0.0,  0.01],  # distant cluster
            [0.09, 0.09, 0.08, 0.01, 0.0]   # distant cluster
        ])

        target_indices = [0, 1]  # Both sequences 0 and 1 are seeds

        sequences = self._generate_test_sequences(len(distance_matrix))
        distance_provider = PrecomputedDistanceProvider(distance_matrix)
        target_cluster, remaining, metrics = self.clustering.cluster(distance_provider, target_indices, sequences)
        
        # Both seed sequences should be in target cluster
        assert 0 in target_cluster
        assert 1 in target_cluster
        
        # Sequence 2 should likely be merged (close to seeds)
        assert 2 in target_cluster
        
        # Distant sequences should remain separate
        assert 3 in remaining
        assert 4 in remaining
        
        assert len(target_cluster) == 3
        assert len(remaining) == 2
    
    def test_no_merging_due_to_threshold(self):
        """Test case where no sequences can be merged due to max_lump threshold."""
        # All inter-sequence distances exceed max_lump
        distance_matrix = np.array([
            [0.0,  0.10, 0.12, 0.15],  # target
            [0.10, 0.0,  0.11, 0.13],
            [0.12, 0.11, 0.0,  0.14],
            [0.15, 0.13, 0.14, 0.0]
        ])

        target_indices = [0]

        sequences = self._generate_test_sequences(len(distance_matrix))
        distance_provider = PrecomputedDistanceProvider(distance_matrix)
        target_cluster, remaining, metrics = self.clustering.cluster(distance_provider, target_indices, sequences)
        
        # Only target sequence should be in cluster (no merging)
        assert target_cluster == [0]
        assert set(remaining) == {1, 2, 3}
        
        # Gap history should be empty (no merges performed)
        assert len(metrics['gap_history']) == 0
    
    def test_all_sequences_are_targets(self):
        """Test edge case where all sequences are targets."""
        distance_matrix = np.array([
            [0.0,  0.02, 0.03],
            [0.02, 0.0,  0.04],
            [0.03, 0.04, 0.0]
        ])

        target_indices = [0, 1, 2]  # All sequences are targets

        sequences = self._generate_test_sequences(len(distance_matrix))
        distance_provider = PrecomputedDistanceProvider(distance_matrix)
        target_cluster, remaining, metrics = self.clustering.cluster(distance_provider, target_indices, sequences)
        
        # All sequences should be in target cluster
        assert set(target_cluster) == {0, 1, 2}
        assert remaining == []
    
    def test_invalid_target_indices(self):
        """Test error handling for invalid target indices."""
        distance_matrix = np.array([
            [0.0,  0.02],
            [0.02, 0.0]
        ])

        # Test out of range index
        with pytest.raises(ValueError, match="Target index .* is out of range"):
            sequences = self._generate_test_sequences(len(distance_matrix))
            distance_provider = PrecomputedDistanceProvider(distance_matrix)
            self.clustering.cluster(distance_provider, [5], sequences)

        # Test negative index
        with pytest.raises(ValueError, match="Target index .* is out of range"):
            sequences = self._generate_test_sequences(len(distance_matrix))
            distance_provider = PrecomputedDistanceProvider(distance_matrix)
            self.clustering.cluster(distance_provider, [-1], sequences)
    
    def test_find_closest_to_target(self):
        """Test _find_closest_to_target helper method."""
        distance_matrix = np.array([
            [0.0,  0.02, 0.04, 0.06],
            [0.02, 0.0,  0.07, 0.08],
            [0.04, 0.07, 0.0,  0.09],
            [0.06, 0.08, 0.09, 0.0]
        ])

        # Create distance provider
        distance_provider = PrecomputedDistanceProvider(distance_matrix)

        target_cluster = {0}
        remaining = {1, 2, 3}

        closest_seq, distance = self.clustering._find_closest_to_target(
            target_cluster, remaining, distance_provider
        )
        
        # Sequence 1 is closest to target (distance 0.02)
        assert closest_seq == 1
        assert distance == 0.02
        
        # Test with multiple sequences in target cluster
        target_cluster = {0, 1}
        remaining = {2, 3}
        
        closest_seq, distance = self.clustering._find_closest_to_target(
            target_cluster, remaining, distance_provider
        )
        
        # Uses 95th percentile linkage (hardcoded in implementation):
        # sequence 2 has distances [0.04, 0.07] -> p95 ≈ 0.0685
        # sequence 3 has distances [0.06, 0.08] -> p95 ≈ 0.077
        # So sequence 2 should be closest with distance ≈ 0.0685
        # NOTE: Implementation should use self.target_percentile instead of hardcoded 95
        assert closest_seq == 2
        assert abs(distance - 0.0685) < 0.001  # Allow small numerical tolerance
    
    def test_gap_metrics_calculation(self):
        """Test gap metrics calculation for target vs remaining."""
        # Simple case with clear gap between target cluster and remaining
        distance_matrix = np.array([
            [0.0,  0.01, 0.08, 0.09],  # target - close to seq 1, far from 2,3
            [0.01, 0.0,  0.08, 0.09],  # close to target, far from 2,3
            [0.08, 0.08, 0.0,  0.01],  # far from target, close to seq 3
            [0.09, 0.09, 0.01, 0.0]   # far from target, close to seq 2
        ])

        target_indices = [0]

        sequences = self._generate_test_sequences(len(distance_matrix))
        distance_provider = PrecomputedDistanceProvider(distance_matrix)
        target_cluster, remaining, metrics = self.clustering.cluster(distance_provider, target_indices, sequences)
        
        # Should have clear gap between target cluster (0,1) and remaining (2,3)
        best_config = metrics['best_config']
        assert best_config['gap_size'] > 0
        
        # Gap metrics should be calculated
        assert 'gap_metrics' in best_config
        gap_metrics = best_config['gap_metrics']
        assert f'p{self.clustering.target_percentile}' in gap_metrics
    
    @patch('gaphack.target_clustering.tqdm')
    def test_progress_bar_control(self, mock_tqdm):
        """Test that progress bar is controlled by show_progress parameter."""
        distance_matrix = np.array([
            [0.0,  0.02],
            [0.02, 0.0]
        ])

        # Test with progress bar disabled
        clustering_no_progress = TargetModeClustering(show_progress=False)
        sequences = self._generate_test_sequences(len(distance_matrix))
        distance_provider = PrecomputedDistanceProvider(distance_matrix)
        clustering_no_progress.cluster(distance_provider, [0], sequences)
        mock_tqdm.assert_not_called()

        # Test with progress bar enabled
        clustering_with_progress = TargetModeClustering(show_progress=True)
        sequences = self._generate_test_sequences(len(distance_matrix))
        distance_provider = PrecomputedDistanceProvider(distance_matrix)
        clustering_with_progress.cluster(distance_provider, [0], sequences)
        mock_tqdm.assert_called()
    
    def test_gap_history_tracking(self):
        """Test that gap history properly tracks clustering steps."""
        distance_matrix = np.array([
            [0.0,  0.01, 0.02, 0.03],
            [0.01, 0.0,  0.04, 0.05],
            [0.02, 0.04, 0.0,  0.06],
            [0.03, 0.05, 0.06, 0.0]
        ])

        target_indices = [0]

        sequences = self._generate_test_sequences(len(distance_matrix))
        distance_provider = PrecomputedDistanceProvider(distance_matrix)
        target_cluster, remaining, metrics = self.clustering.cluster(distance_provider, target_indices, sequences)
        
        gap_history = metrics['gap_history']
        
        # Should have history entries for each merge
        assert len(gap_history) > 0
        
        # Each history entry should have required fields
        for entry in gap_history:
            assert 'step' in entry
            assert 'target_cluster_size' in entry
            assert 'remaining_count' in entry
            assert 'merge_distance' in entry
            assert 'gap_size' in entry
            assert 'gap_exists' in entry
            assert 'merged_sequence' in entry
        
        # Steps should be sequential
        for i, entry in enumerate(gap_history):
            assert entry['step'] == i
        
        # Target cluster size should increase with each step
        sizes = [entry['target_cluster_size'] for entry in gap_history]
        for i in range(1, len(sizes)):
            assert sizes[i] == sizes[i-1] + 1

def _reference_choice(seed, gap_history, min_split, initial_gap=None):
    """Reference rule, computed from the history alone: the widest-gap configuration (ties to
    the larger) among those not followed directly by a merge within min_split. The seed alone
    is configuration 0, with ``initial_gap`` (undefined for one sequence without a presumed
    width)."""
    gaps = [initial_gap] + [step['gap_size'] for step in gap_history]
    last = len(gap_history)
    candidates = [k for k in range(last + 1)
                  if k == last or gap_history[k]['merge_distance'] > min_split]
    best = max(candidates, key=lambda k: (ranked_gap(gaps[k]), k))
    return set(seed) | {step['merged_sequence'] for step in gap_history[:best]}


def _rule_until_0_8_1(seed, gap_history, min_split):
    """The rule of 0.7.2 to 0.8.0: the widest gap at or after the last merge within min_split."""
    gaps = [None] + [step['gap_size'] for step in gap_history]
    last = max([k + 1 for k, step in enumerate(gap_history) if step['merge_distance'] <= min_split],
               default=0)
    best = max(range(last, len(gaps)), key=lambda k: (ranked_gap(gaps[k]), k))
    return set(seed) | {step['merged_sequence'] for step in gap_history[:best]}


def _nothing_within_min_split_outside(distance_matrix, cluster, percentile, min_split):
    """No sequence outside the cluster is within min_split of it, by the linkage of growth."""
    members = sorted(cluster)
    return all(np.percentile(distance_matrix[i, members], percentile) > min_split
               for i in range(len(distance_matrix)) if i not in cluster)


class TestMandatoryMerges:
    """Sequences within min_split always belong together: the chosen cluster leaves none of
    them outside."""

    @staticmethod
    def _sequences(n):
        return [f"SEQ{i}" for i in range(n)]

    def test_mandatory_merge_kept_when_it_narrows_the_gap(self):
        # 1 is 0.001 from the target and 2 exactly min_split from both: two mandatory merges.
        # The gap is wider after the first (0.005 - 0.001) than after the second
        # (0.008 - 0.005), so choosing by gap alone would leave out sequence 2.
        distance_matrix = np.array([
            [0.0,   0.001, 0.005, 0.008],
            [0.001, 0.0,   0.005, 0.008],
            [0.005, 0.005, 0.0,   0.008],
            [0.008, 0.008, 0.008, 0.0],
        ])
        # Without a presumed width: with one, the first configuration is as wide as the second
        clustering = TargetModeClustering(min_split=0.005, max_lump=0.006,
                                          target_percentile=100, show_progress=False, presumed_width=None)
        cluster, remaining, metrics = clustering.cluster(
            PrecomputedDistanceProvider(distance_matrix), [0], self._sequences(4))

        history = metrics['gap_history']
        assert [step['merged_sequence'] for step in history] == [1, 2]
        assert history[0]['gap_size'] > history[1]['gap_size']
        assert sorted(cluster) == [0, 1, 2]
        assert remaining == [3]
        assert sorted(metrics['best_config']['target_cluster']) == [0, 1, 2]
        assert metrics['best_config']['merge_distance'] == pytest.approx(0.005)

    def test_without_mandatory_merges_the_widest_gap_wins(self):
        # Nothing within min_split: the choice is by gap alone, as before.
        distance_matrix = np.array([
            [0.0,  0.01, 0.03],
            [0.01, 0.0,  0.03],
            [0.03, 0.03, 0.0],
        ])
        clustering = TargetModeClustering(min_split=0.005, max_lump=0.02,
                                          target_percentile=100, show_progress=False)
        cluster, remaining, _ = clustering.cluster(
            PrecomputedDistanceProvider(distance_matrix), [0], self._sequences(3))
        assert sorted(cluster) == [0, 1]
        assert remaining == [2]

    @pytest.mark.parametrize("percentile", [95, 100])
    def test_stragglers_of_a_neighbouring_group_do_not_discard_the_query(self, percentile):
        """A query and its identical twin 12-13 mismatches from a tight group of 41, nothing
        farther, max-lump 20. Once most of the group has joined, the last members fall within
        min_split of the grown cluster at P95, though they are 13 from the query. Until 0.8.1
        those merges discarded every earlier configuration, so P95 lumped all 43 (with an
        undefined gap) while P100 split. Leaving the group out leaves nothing within min_split
        of the query outside, so it stays a candidate, and its gap wins."""
        L = 631.0
        rng = np.random.default_rng(15)
        n = 43
        within = rng.integers(0, 5, size=(n, n)).astype(float)
        matrix = np.triu(within, 1) + np.triu(within, 1).T
        matrix[0:2, :] = 13.0
        matrix[:, 0:2] = 13.0
        matrix[0:2, 2] = 12.0
        matrix[2, 0:2] = 12.0
        matrix[0, 1] = matrix[1, 0] = 0.0
        np.fill_diagonal(matrix, 0.0)
        matrix /= L
        min_split, max_lump = (6 + 1e-6) / L, (20 + 1e-6) / L
        clustering = TargetModeClustering(min_split=min_split, max_lump=max_lump,
                                          target_percentile=percentile, show_progress=False)
        cluster, _, metrics = clustering.cluster(PrecomputedDistanceProvider(matrix), [0],
                                                 self._sequences(n))
        history = metrics['gap_history']
        assert sorted(cluster) == [0, 1]
        assert metrics['best_config']['gap_size'] > 0
        assert _nothing_within_min_split_outside(matrix, set(cluster), percentile, min_split)
        late_mandatory = [s for s in history[2:] if s['merge_distance'] <= min_split]
        if percentile == 95:
            assert late_mandatory                    # the stragglers
            assert len(_rule_until_0_8_1([0], history, min_split)) == n
        else:
            assert not late_mandatory

    @pytest.mark.parametrize("presumed_width", [None, "half"])
    def test_random_matrices_match_reference_rule(self, presumed_width):
        """On random clustered data (percentile linkage, so merges within min_split can
        follow wider ones), the result is the reference rule's, and no sequence within
        min_split of the result is left outside it."""
        rng = np.random.default_rng(20261119)
        min_split, max_lump = 0.005, 0.02
        differs_from_gap_only = 0
        for _ in range(300):
            n = int(rng.integers(8, 30))
            centers = rng.normal(0.0, 0.012, size=(int(rng.integers(1, 4)), 2))
            points = centers[rng.integers(0, len(centers), size=n)] + rng.normal(0.0, 0.003, size=(n, 2))
            distance_matrix = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
            percentile = int(rng.choice([90, 95, 100]))
            clustering = TargetModeClustering(min_split=min_split, max_lump=max_lump,
                                              target_percentile=percentile, show_progress=False,
                                              presumed_width=presumed_width)
            cluster, _, metrics = clustering.cluster(
                PrecomputedDistanceProvider(distance_matrix), [0], self._sequences(n))
            history = metrics['gap_history']
            # The query alone: its low percentile distance to the rest less the presumed width
            initial = (None if presumed_width is None else
                       float(np.percentile(distance_matrix[0, 1:], 100 - percentile)) - min_split / 2)

            assert set(cluster) == _reference_choice([0], history, min_split, initial)
            assert _nothing_within_min_split_outside(distance_matrix, set(cluster), percentile, min_split)

            # Gap-only choice (the pre-0.7.2 rule), to confirm the data exercises the rule
            gaps = [ranked_gap(initial)] + [ranked_gap(step['gap_size']) for step in history]
            best = max(range(len(gaps)), key=lambda i: (gaps[i], i))
            gap_only = {0} | {step['merged_sequence'] for step in history[:best]}
            if gap_only != set(cluster):
                differs_from_gap_only += 1

        assert differs_from_gap_only > 0


class TestUndefinedGap:
    """A configuration with no pairs on one side has no gap: it is reported as None, and competes
    as 0. Every sequence taken in has no pairs between; the query alone has none within, but
    since 0.8.1 it is presumed as wide as half of min_split (TestPresumedWidth), so its gap is
    undefined only without a presumed width (presumed_width=None, the rule of 0.8.0)."""

    @staticmethod
    def _line(positions, length=600.0):
        x = np.array(positions, dtype=float)
        return np.abs(x[:, None] - x[None, :]) / length

    @staticmethod
    def _cluster(matrix, percentile=95, presumed_width="half"):
        clustering = TargetModeClustering(min_split=(6 + 1e-6) / 600, max_lump=(12 + 1e-6) / 600,
                                          target_percentile=percentile, show_progress=False,
                                          presumed_width=presumed_width)
        return clustering.cluster(PrecomputedDistanceProvider(matrix), [0])

    @pytest.mark.parametrize("percentile", [95, 100])
    @pytest.mark.parametrize("presumed_width", ["half", None])
    def test_everything_taken_in(self, percentile, presumed_width):
        # Every sequence within min-split of the cluster: each merge is mandatory, and the last
        # configuration, with nothing left outside, is the only candidate
        cluster, remaining, metrics = self._cluster(self._line([0, 2, 3, 4, 5, 6]), percentile, presumed_width)
        assert sorted(cluster) == list(range(6)) and remaining == []
        assert metrics['best_config']['gap_size'] is None
        last = metrics['gap_history'][-1]
        assert last['gap_size'] is None and last['gap_exists'] is False
        assert all(v['gap_size'] is None and v['intra_upper'] is None and v['inter_lower'] is None
                   for v in metrics['best_config']['gap_metrics'].values())

    @pytest.mark.parametrize("percentile", [95, 100])
    def test_everything_taken_in_without_a_gap_anywhere(self, percentile):
        # A smear within max-lump of a query with no presumed width: every gap is negative until
        # nothing is left, and the undefined gap of the last configuration wins
        cluster, remaining, metrics = self._cluster(self._line([0, 7, 8, 9, 10, 11]), percentile, None)
        assert sorted(cluster) == list(range(6)) and remaining == []
        assert metrics['best_config']['gap_size'] is None
        assert all(step['gap_size'] < 0 for step in metrics['gap_history'][:-1])

    @pytest.mark.parametrize("percentile", [95, 100])
    def test_query_alone_without_a_presumed_width(self, percentile):
        # The same smear continuing past max-lump: the query alone wins over the negative
        # gaps, and its gap is undefined
        cluster, _, metrics = self._cluster(self._line([0] + list(range(7, 31))), percentile, None)
        assert cluster == [0]
        assert metrics['best_config']['gap_size'] is None
        assert all(step['gap_size'] is not None and step['gap_size'] < 0
                   for step in metrics['gap_history'])

    def test_a_measured_gap_is_a_number(self):
        cluster, _, metrics = self._cluster(self._line([0, 2, 30]), percentile=100, presumed_width=None)
        assert sorted(cluster) == [0, 1]
        assert metrics['best_config']['gap_size'] == pytest.approx((28 - 2) / 600)

    def test_ranked_gap(self):
        assert ranked_gap(None) == 0.0 and ranked_gap(-0.01) == -0.01 and ranked_gap(0.02) == 0.02

    def test_metrics_export_writes_null(self, tmp_path):
        import json
        _, _, metrics = self._cluster(self._line([0, 2, 3, 4, 5, 6]))
        text = json.dumps(metrics)
        assert "NaN" not in text
        assert json.loads(text)['best_config']['gap_size'] is None


class TestPresumedWidth:
    """No query cluster is taken as narrower than the presumed width (default half of
    min_split), and identical sequences count once: one record, two identical records and two
    records closer than the width are treated alike."""

    L = 600.0
    MIN_SPLIT, MAX_LUMP = (6 + 1e-6) / 600, (12 + 1e-6) / 600

    def _cluster(self, positions, sequences=None, percentile=95, **settings):
        x = np.array(positions, dtype=float)
        matrix = np.abs(x[:, None] - x[None, :]) / self.L
        clustering = TargetModeClustering(min_split=self.MIN_SPLIT, max_lump=self.MAX_LUMP,
                                          target_percentile=percentile, show_progress=False, **settings)
        return clustering.cluster(PrecomputedDistanceProvider(matrix), [0], sequences)

    def test_default_is_half_of_min_split(self):
        assert TargetModeClustering(min_split=0.01).presumed_width == pytest.approx(0.005)
        assert TargetModeClustering(presumed_width=None).presumed_width is None
        assert TargetModeClustering(presumed_width=0).presumed_width == 0.0
        for bad in (-0.001, "wide", float("inf")):
            with pytest.raises(ValueError):
                TargetModeClustering(presumed_width=bad)

    def test_a_query_alone_has_a_gap(self):
        # A smear 7 to 30 mismatches from the query, continuing past max-lump. The query alone
        # is taken as 3 mismatches wide: its gap is the P5 distance to the rest (8.15) less 3
        cluster, _, metrics = self._cluster([0] + list(range(7, 31)))
        assert cluster == [0]
        assert metrics['best_config']['gap_size'] == pytest.approx((8.15 - 3) / self.L, abs=1e-9)

    @pytest.mark.parametrize("percentile", [95, 100])
    def test_one_record_and_two_identical_records_agree(self, percentile):
        # A query 9 mismatches from a tight group of four, and nothing else within reach
        positions = [0, 9, 9.5, 10, 10.5]
        names = ["Q", "A", "B", "C", "D"]
        alone, _, _ = self._cluster(positions, names, percentile)
        copy, _, metrics = self._cluster([0, 0] + positions[1:], ["Q", "q"] + names[1:], percentile)
        assert sorted(alone) == [0]
        assert sorted(copy) == [0, 1]                   # the copy goes where the query goes
        assert metrics['distinct_sequences'] == 5
        # Without counting identical sequences once, the copy doubles the query's weight
        unweighted, _, _ = self._cluster([0, 0] + positions[1:], ["Q", "q"] + names[1:], percentile,
                                         count_identical_once=False)
        assert sorted(unweighted) == [0, 1]

    def test_two_records_closer_than_the_width_agree_with_one(self):
        positions = [0, 9, 9.5, 10, 10.5]
        names = ["Q", "A", "B", "C", "D"]
        alone, _, a = self._cluster(positions, names)
        pair, _, b = self._cluster([0, 1] + positions[1:], ["Q", "R"] + names[1:])
        assert sorted(alone) == [0] and sorted(pair) == [0, 1]
        # Both are taken as 3 mismatches wide; the pair's P5 distance to the group is a little
        # smaller, so its gap is too
        assert a['best_config']['gap_size'] == pytest.approx((9 + 0.15 * 0.5 - 3) / self.L, abs=1e-9)
        assert b['best_config']['gap_size'] == pytest.approx((8 + 0.35 * 0.5 - 3) / self.L, abs=1e-9)

    def test_without_a_presumed_width_one_record_lumps_where_two_split(self):
        """The perverse case the width removes: with the rule of 0.8.0 a query alone cannot win
        on gap, so it joins the group, while a query with an identical second record splits."""
        positions = [0, 9, 9.5, 10, 10.5]
        names = ["Q", "A", "B", "C", "D"]
        alone, _, _ = self._cluster(positions, names, presumed_width=None, count_identical_once=False)
        pair, _, _ = self._cluster([0, 0] + positions[1:], ["Q", "Q"] + names[1:], presumed_width=None,
                                   count_identical_once=False)
        assert sorted(alone) == [0, 1, 2, 3, 4] and sorted(pair) == [0, 1]
        alone, _, _ = self._cluster(positions, names)
        pair, _, _ = self._cluster([0, 0] + positions[1:], ["Q", "Q"] + names[1:])
        assert sorted(alone) == [0] and sorted(pair) == [0, 1]

    def test_history_counts_sequences(self):
        # Identical sequences are clustered as one; the history gives each step's whole group
        positions = [0, 0, 1, 1, 1, 40]
        names = ["Q", "Q", "A", "A", "a", "Z"]
        cluster, remaining, metrics = self._cluster(positions, names)
        assert sorted(cluster) == [0, 1, 2, 3, 4] and remaining == [5]
        step = metrics['gap_history'][0]
        assert step['merged_sequence'] == 2 and step['merged_group'] == [2, 3, 4]
        assert step['target_cluster_size'] == 5 and step['remaining_count'] == 1
        assert sorted(metrics['best_config']['target_cluster']) == [0, 1, 2, 3, 4]


class TestAlternatives:
    """Other groupings with a barcode gap along the growth path (gaphack-blast's alt_gaps)."""

    L = 600.0

    def test_prominent_peaks(self):
        assert prominent_peaks([16, 8.4, 5, 4, -2], 1) == [0]              # falling: one peak
        assert prominent_peaks([5, -3, -4, 11], 1) == [0, 3]               # a deep dip: two
        assert prominent_peaks([5, 4.5, 5.2, -1], 1) == [2]                # a wobble is no peak of its own
        assert prominent_peaks([3, 3, 3, 0], 1) == [2]                     # a plateau's last
        assert prominent_peaks([0.5, -1, 0.8], 1) == []                    # below the bar
        assert prominent_peaks([], 1) == []

    def _cluster(self, positions, sequences=None, **settings):
        x = np.array(positions, dtype=float)
        matrix = np.abs(x[:, None] - x[None, :]) / self.L
        clustering = TargetModeClustering(min_split=(6 + 1e-6) / self.L, max_lump=(12 + 1e-6) / self.L,
                                          show_progress=False, alternative_min_gap=(1 - 1e-6) / self.L,
                                          **settings)
        return clustering.cluster(PrecomputedDistanceProvider(matrix), [0], sequences)

    def test_not_reported_unless_asked(self):
        x = np.array([0, 13, 13.5, 14, 14.5, 40], dtype=float)
        clustering = TargetModeClustering(min_split=(6 + 1e-6) / self.L, max_lump=(12 + 1e-6) / self.L,
                                          show_progress=False)
        _, _, info = clustering.cluster(PrecomputedDistanceProvider(np.abs(x[:, None] - x[None, :]) / self.L), [0])
        assert 'alternatives' not in info

    def test_a_grouping_inside_the_query_cluster(self):
        # The query with an identical copy and a record 0.5 away, then a group 8-9 away, and something
        # far: the widest gap takes in the group; the query's own records are the alternative inside
        positions = [0, 0, 0.5, 8, 8.5, 9, 30]
        names = ["Q", "Q", "R", "A", "B", "C", "Z"]
        cluster, _, info = self._cluster(positions, names)
        assert sorted(cluster) == [0, 1, 2, 3, 4, 5]
        [alt] = info['alternatives']
        assert alt['relation'] == 'inside' and not alt['beyond_max_lump']
        assert sorted(alt['target_cluster']) == [0, 1, 2]           # the copy comes with its group
        # P5 between (7.5, 8, 8, 8.5, ...) is 7.675, less the presumed width of 3
        assert alt['gap_size'] == pytest.approx((7.675 - 3) / self.L, abs=1e-9)

    def test_a_grouping_around_it_beyond_max_lump(self):
        # A lone query 13 from a tight group: within max-lump the query stands alone; past it, the
        # query and the group together are marked out by the far sequence
        positions = [0, 13, 13.5, 14, 14.5, 40]
        cluster, _, info = self._cluster(positions)
        assert cluster == [0] and info['alternatives'] == []
        cluster, _, info = self._cluster(positions, alternatives_max_lump=(24 + 1e-6) / self.L)
        assert cluster == [0]                                         # the choice stays within max-lump
        [alt] = info['alternatives']
        assert alt['relation'] == 'around' and alt['beyond_max_lump']
        assert sorted(alt['target_cluster']) == [0, 1, 2, 3, 4]
        assert all(step.get('beyond_max_lump') for step in info['gap_history'])

    def test_settings_are_checked(self):
        with pytest.raises(ValueError):
            TargetModeClustering(alternative_min_gap=0)
        with pytest.raises(ValueError):
            TargetModeClustering(max_lump=0.02, alternatives_max_lump=0.01)


class TestGapTies:
    """Equal gaps reached by different arithmetic can differ by rounding (about 1e-16); within
    GAP_TIE_TOLERANCE they are equal, so a tie goes to the larger cluster as the rule says."""

    L = 600.0

    def _cluster(self, positions, percentile, **settings):
        x = np.array(positions, dtype=float)
        clustering = TargetModeClustering(min_split=(6 + 1e-6) / self.L, max_lump=(12 + 1e-6) / self.L,
                                          target_percentile=percentile, show_progress=False, **settings)
        return clustering.cluster(PrecomputedDistanceProvider(np.abs(x[:, None] - x[None, :]) / self.L), [0])

    def test_widest_gap(self):
        from gaphack.target_clustering import widest_gap
        g = 8 / 609
        below = float(np.nextafter(g, -1.0))
        assert widest_gap([g, below]) == 1                   # a tie: the later, larger
        assert widest_gap([g, below], tolerance=0.0) == 0    # decided by rounding
        assert widest_gap([g, g - 1e-6]) == 0                # a real difference
        assert widest_gap([-1.0, 2.0, 1.0]) == 1

    def test_peaks_see_a_plateau_through_rounding(self):
        g = 3 / 600
        below = float(np.nextafter(g, -1.0))
        assert prominent_peaks([g, below, -0.01], 1 / 600) == [1]
        assert prominent_peaks([g, below, -0.01], 1 / 600, tolerance=0.0) == [0]

    def test_a_tie_with_a_positive_gap(self):
        # Two sizes with a gap of 2.35 mismatches; exactly compared, the smaller wins by rounding
        positions = [0, 1, 3, 4, 5, 9, 15, 18, 20, 24, 27, 33, 34, 35, 37]
        exact, _, a = self._cluster(positions, 95, gap_tie_tolerance=0.0)
        tolerant, _, b = self._cluster(positions, 95)
        assert len(exact) == 5 and len(tolerant) == 6
        assert a['best_config']['gap_size'] * self.L == pytest.approx(2.35)
        assert b['best_config']['gap_size'] * self.L == pytest.approx(2.35)

    def test_a_tie_without_a_gap(self):
        positions = [0, 5, 7, 11, 11, 17, 18, 20, 20, 24, 28]
        exact, _, _ = self._cluster(positions, 100, gap_tie_tolerance=0.0)
        tolerant, _, _ = self._cluster(positions, 100)
        assert len(exact) == 2 and len(tolerant) == 3

    def test_a_zero_gap_does_not_exist(self):
        # A true gap of 0 that rounding makes 2e-15: not a barcode gap
        _, _, info = self._cluster([0, 2, 6, 9, 16, 18, 29, 36], 95)
        gap = info['best_config']['gap_size']
        assert abs(gap) < 1e-12
        assert not info['best_config']['gap_metrics']['p95']['gap_exists']

    def test_tolerance_is_checked(self):
        with pytest.raises(ValueError):
            TargetModeClustering(gap_tie_tolerance=-1)
