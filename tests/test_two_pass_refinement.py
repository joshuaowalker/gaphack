"""Unit tests for two-pass refinement architecture.

Tests the core helper functions and data structures used in the two-pass
cluster refinement system.
"""

import pytest
from pathlib import Path
from typing import Dict, List

from gaphack.cluster_refinement import (
    build_refinement_scope,
    execute_refinement_operations,
    RefinementConfig
)
from gaphack.cluster_graph import ClusterGraph


class TestExecuteRefinementOperations:
    """Test execution of refinement operations with overlap handling."""

    def test_non_overlapping_operations(self):
        """Test that non-overlapping operations with actual changes are all applied."""
        current_clusters = {
            'cluster_A': ['seq1', 'seq2'],
            'cluster_B': ['seq3', 'seq4'],
            'cluster_C': ['seq5', 'seq6']
        }

        # Two non-overlapping operations that actually change the clusters
        # POST-refinement signature format: (sequences, clustering_pattern)
        operations = [
            {
                'seed_id': 'cluster_A',
                'input_cluster_ids': {'cluster_A'},
                'output_clusters': {
                    'cluster_A_split1': ['seq1'],
                    'cluster_A_split2': ['seq2']
                },  # Split cluster A
                'scope_signature': (
                    frozenset(['seq1', 'seq2']),
                    frozenset([frozenset(['seq1']), frozenset(['seq2'])])
                ),
                'ami': 0.5  # Changed (split)
            },
            {
                'seed_id': 'cluster_C',
                'input_cluster_ids': {'cluster_C'},
                'output_clusters': {
                    'cluster_C_split1': ['seq5'],
                    'cluster_C_split2': ['seq6']
                },  # Split cluster C
                'scope_signature': (
                    frozenset(['seq5', 'seq6']),
                    frozenset([frozenset(['seq5']), frozenset(['seq6'])])
                ),
                'ami': 0.5  # Changed (split)
            }
        ]

        next_clusters, changes_made, converged = execute_refinement_operations(
            current_clusters=current_clusters,
            operations=operations
        )

        # Both operations should be applied
        assert 'cluster_A_split1' in next_clusters
        assert 'cluster_A_split2' in next_clusters
        assert 'cluster_C_split1' in next_clusters
        assert 'cluster_C_split2' in next_clusters
        assert 'cluster_B' in next_clusters  # Unchanged cluster preserved
        assert len(next_clusters) == 5
        assert changes_made, "Changes should be recorded"
        # New behavior: both scopes should be cached
        assert len(converged) == 2, "Both scopes should be cached"

    def test_overlapping_operations_skip_second(self):
        """Test that overlapping operations skip the second one."""
        current_clusters = {
            'cluster_A': ['seq1', 'seq2'],
            'cluster_B': ['seq3', 'seq4']
        }

        # Two operations that try to modify cluster_A (both split it)
        # POST-refinement signature format: (sequences, clustering_pattern)
        operations = [
            {
                'seed_id': 'cluster_A',
                'input_cluster_ids': {'cluster_A'},
                'output_clusters': {
                    'cluster_A_v1_1': ['seq1'],
                    'cluster_A_v1_2': ['seq2']
                },
                'scope_signature': (
                    frozenset(['seq1', 'seq2']),
                    frozenset([frozenset(['seq1']), frozenset(['seq2'])])
                ),
                'ami': 0.5  # Changed
            },
            {
                'seed_id': 'cluster_A',  # Same cluster (but already consumed by first op)
                'input_cluster_ids': {'cluster_A'},
                'output_clusters': {
                    'cluster_A_v2_1': ['seq1'],
                    'cluster_A_v2_2': ['seq2']
                },
                'scope_signature': (
                    frozenset(['seq1', 'seq2']),
                    frozenset([frozenset(['seq1']), frozenset(['seq2'])])
                ),
                'ami': 0.5  # Changed
            }
        ]

        next_clusters, changes_made, converged = execute_refinement_operations(
            current_clusters=current_clusters,
            operations=operations
        )

        # First operation applied, second skipped because cluster_A was already consumed
        assert 'cluster_A_v1_1' in next_clusters
        assert 'cluster_A_v1_2' in next_clusters
        assert 'cluster_A_v2_1' not in next_clusters
        assert 'cluster_A_v2_2' not in next_clusters
        assert 'cluster_B' in next_clusters
        assert len(next_clusters) == 3  # 2 from split A + cluster_B
        # New behavior: first operation should be cached (second was skipped)
        assert len(converged) == 1, "First operation should be cached"

    def test_converged_scope_detected(self):
        """Test that converged scopes are detected and cached."""
        current_clusters = {
            'cluster_A': ['seq1', 'seq2'],
            'cluster_B': ['seq3', 'seq4']
        }

        # Operation that produces identical output (converged, AMI=1.0)
        # POST-refinement signature format: (sequences, clustering_pattern)
        post_refinement_clustering = frozenset([frozenset(['seq1', 'seq2'])])
        operations = [
            {
                'seed_id': 'cluster_A',
                'input_cluster_ids': {'cluster_A'},
                'output_clusters': {'cluster_A_same': ['seq1', 'seq2']},  # Same content
                'scope_signature': (
                    frozenset(['seq1', 'seq2']),
                    post_refinement_clustering
                ),
                'ami': 1.0  # Perfect agreement (converged)
            }
        ]

        next_clusters, changes_made, converged = execute_refinement_operations(
            current_clusters=current_clusters,
            operations=operations
        )

        # Should detect convergence and cache
        assert len(converged) == 1
        expected_signature = (frozenset(['seq1', 'seq2']), post_refinement_clustering)
        assert expected_signature in converged, "POST-refinement signature should be cached"
        assert not changes_made, "No changes should be recorded for converged scope"

    def test_merge_operation_marks_changes(self):
        """Test that merge operations are marked as changes and cached."""
        current_clusters = {
            'cluster_A': ['seq1', 'seq2'],
            'cluster_B': ['seq3', 'seq4']
        }

        # Operation that merges two clusters
        # POST-refinement signature format: (sequences, clustering_pattern)
        post_refinement_clustering = frozenset([
            frozenset(['seq1', 'seq2', 'seq3', 'seq4'])  # Merged cluster
        ])
        operations = [
            {
                'seed_id': 'cluster_A',
                'input_cluster_ids': {'cluster_A', 'cluster_B'},
                'output_clusters': {'cluster_merged': ['seq1', 'seq2', 'seq3', 'seq4']},
                'scope_signature': (
                    frozenset(['seq1', 'seq2', 'seq3', 'seq4']),
                    post_refinement_clustering
                ),
                'ami': 0.7  # Changed (merged)
            }
        ]

        next_clusters, changes_made, converged = execute_refinement_operations(
            current_clusters=current_clusters,
            operations=operations
        )

        # Should mark as changed
        assert changes_made, "Merge should be marked as a change"
        # New behavior: always cache POST-refinement signature (deterministic)
        assert len(converged) == 1, "Scope should be cached after refinement"
        expected_signature = (
            frozenset(['seq1', 'seq2', 'seq3', 'seq4']),
            post_refinement_clustering
        )
        assert expected_signature in converged, "POST-refinement signature should be cached"
        assert 'cluster_merged' in next_clusters
        assert len(next_clusters) == 1


class TestEdgeCases:
    """Test edge cases for two-pass refinement."""

    def test_immediate_convergence_detected(self):
        """Test that immediate convergence (no changes) is detected."""
        current_clusters = {
            'cluster_A': ['seq1', 'seq2'],
            'cluster_B': ['seq3', 'seq4']
        }

        # Operations that produce identical output (converged immediately)
        # POST-refinement signature format: (sequences, clustering_pattern)
        operations = [
            {
                'seed_id': 'cluster_A',
                'input_cluster_ids': {'cluster_A'},
                'output_clusters': {'cluster_A_same': ['seq1', 'seq2']},
                'scope_signature': (
                    frozenset(['seq1', 'seq2']),
                    frozenset([frozenset(['seq1', 'seq2'])])
                ),
                'ami': 1.0  # Perfect agreement
            },
            {
                'seed_id': 'cluster_B',
                'input_cluster_ids': {'cluster_B'},
                'output_clusters': {'cluster_B_same': ['seq3', 'seq4']},
                'scope_signature': (
                    frozenset(['seq3', 'seq4']),
                    frozenset([frozenset(['seq3', 'seq4'])])
                ),
                'ami': 1.0  # Perfect agreement
            }
        ]

        next_clusters, changes_made, converged = execute_refinement_operations(
            current_clusters=current_clusters,
            operations=operations
        )

        # Both should be detected as converged and cached
        assert len(converged) == 2
        assert not changes_made

    def test_operations_with_no_input_clusters(self):
        """Test operations that reference non-existent clusters are skipped."""
        current_clusters = {
            'cluster_A': ['seq1', 'seq2'],
            'cluster_B': ['seq3', 'seq4']
        }

        # Operation referencing cluster that doesn't exist
        # POST-refinement signature format: (sequences, clustering_pattern)
        operations = [
            {
                'seed_id': 'cluster_NONEXISTENT',
                'input_cluster_ids': {'cluster_NONEXISTENT'},
                'output_clusters': {'cluster_new': ['seq5', 'seq6']},
                'scope_signature': (
                    frozenset(['seq5', 'seq6']),
                    frozenset([frozenset(['seq5', 'seq6'])])
                ),
                'ami': 0.8  # Changed
            }
        ]

        next_clusters, changes_made, converged = execute_refinement_operations(
            current_clusters=current_clusters,
            operations=operations
        )

        # Should skip the invalid operation and preserve original clusters
        assert 'cluster_A' in next_clusters
        assert 'cluster_B' in next_clusters
        assert 'cluster_new' not in next_clusters
        assert not changes_made
        # No convergence since operation was skipped
        assert len(converged) == 0, "Skipped operation should not be cached"


# Note: Tests for build_refinement_scope() require creating real sequences and a ClusterGraph,
# which is more complex. These would be better as integration tests or require fixtures with
# test sequence data. We'll add those in the integration test file.


class TestConfirmingIteration:
    """A run is converged only when every seed's own scope has been examined on the final clusters."""

    def test_overlapping_results_are_sorted_out_when_applied(self):
        current = {"A": ["a1"], "B": ["b1"], "C": ["c1"], "D": ["d1", "d2"]}

        def operations():
            return [
                # Unchanged, so it holds nothing back although it shares B with the next scope
                {"seed_id": "A", "input_cluster_ids": {"A"}, "scope_cluster_ids": {"A", "B"},
                 "output_clusters": {"A": ["a1"]}, "ami": 1.0,
                 "scope_signature": (frozenset(["a1", "b1"]), frozenset([frozenset(["a1"]), frozenset(["b1"])]))},
                {"seed_id": "B", "input_cluster_ids": {"B", "C"}, "scope_cluster_ids": {"B", "C"},
                 "output_clusters": {"BC": ["b1", "c1"]}, "ami": 0.0,
                 "scope_signature": (frozenset(["b1", "c1"]), frozenset([frozenset(["b1", "c1"])]))},
                # Computed with C as its neighbour, and C has just been merged away
                {"seed_id": "D", "input_cluster_ids": {"D"}, "scope_cluster_ids": {"C", "D"},
                 "context_headers": {"c1"}, "output_clusters": {"D1": ["d1"], "D2": ["d2"], "C": ["c1"]}, "ami": 0.5,
                 "scope_signature": (frozenset(["c1", "d1", "d2"]),
                                     frozenset([frozenset(["c1"]), frozenset(["d1"]), frozenset(["d2"])]))},
            ]

        confirmed, changed, _ = execute_refinement_operations(current, operations(), independent=True)
        assert changed
        assert confirmed == {"A": ["a1"], "BC": ["b1", "c1"], "D": ["d1", "d2"]}
        ordinary, _, _ = execute_refinement_operations(current, operations())
        assert ordinary == {"A": ["a1"], "BC": ["b1", "c1"], "D1": ["d1"], "D2": ["d2"]}

    class _AcceptEverything:
        """Stands in for an acceptance rule: with one, an unchanged iteration is confirmed."""

        def begin_iteration(self, iteration, clusters):
            pass

        def note_unchanged(self):
            pass

        def decide(self, clusters, inputs, outputs):
            return True

    def _run(self, monkeypatch, max_iterations, acceptance="rule"):
        """Three clusters. A's scope takes in B and changes nothing, so B is never a seed in an
        ordinary iteration; B's own scope reaches C, and there B and C belong together."""
        from gaphack import cluster_refinement as cr
        from gaphack.cluster_refinement import RefinementConfig, iterative_refinement
        clusters = {"A": ["a1", "a2", "a3"], "B": ["b1", "b2"], "C": ["c1"]}
        headers = [h for members in clusters.values() for h in members]
        sequences = ["A" * 10 + "CGT"[i % 3] * (i + 1) for i in range(len(headers))]
        seeds, state = [], {}

        def scope_of(seed_clusters, all_clusters, *args, **kwargs):
            (seed,) = seed_clusters
            seeds.append(seed)
            reach = {"A": ["A", "B"], "B": ["B", "C"]}.get(seed, [seed])
            ids = [cid for cid in reach if cid in all_clusters]
            scope_headers = [h for cid in ids for h in all_clusters[cid]]
            state["groups"] = {cid: list(all_clusters[cid]) for cid in ids}
            return ids, ids, [sequences[headers.index(h)] for h in scope_headers], scope_headers

        def cluster_scope(scope_sequences, scope_headers, *args, **kwargs):
            if set(scope_headers) == {"b1", "b2", "c1"}:
                return {"BC": ["b1", "b2", "c1"]}, {}
            return dict(state["groups"]), {}

        monkeypatch.setattr(cr, "ClusterGraph", lambda *args, **kwargs: object())
        monkeypatch.setattr(cr, "build_refinement_scope", scope_of)
        monkeypatch.setattr(cr, "apply_full_gaphack_to_scope_with_metadata", cluster_scope)
        result, info = iterative_refinement(clusters, sequences, headers, min_split=0.005, max_lump=0.02,
                                            target_percentile=95, close_threshold=0.02,
                                            max_iterations=max_iterations, config=RefinementConfig(),
                                            acceptance=self._AcceptEverything() if acceptance else None)
        return result, info.summary_stats, seeds

    def test_a_seed_skipped_in_an_unchanged_iteration_is_examined_before_convergence(self, monkeypatch):
        result, stats, seeds = self._run(monkeypatch, max_iterations=10)
        # Iteration 1 examines A and C and changes nothing; B waited behind A's scope
        assert seeds[:2] == ["A", "C"] and seeds[2] == "B"
        assert sorted(sorted(members) for members in result.values()) == [["a1", "a2", "a3"], ["b1", "b2", "c1"]]
        assert stats["convergence_reason"] == "ami_convergence"
        assert stats["confirming_iterations"] == 1 and stats["seeds_confirmed"] == 1
        assert stats["iterations"] == 3

    def test_an_unexamined_seed_at_the_iteration_limit_is_not_convergence(self, monkeypatch):
        result, stats, _ = self._run(monkeypatch, max_iterations=1)
        assert len(result) == 3
        assert stats["convergence_reason"] == "iteration_limit"

    def test_without_an_acceptance_rule_the_first_unchanged_iteration_ends_the_run(self, monkeypatch):
        # --accept all, the previous algorithm: unchanged, so its results can be reproduced
        result, stats, seeds = self._run(monkeypatch, max_iterations=10, acceptance=None)
        assert seeds == ["A", "C"] and len(result) == 3
        assert stats["convergence_reason"] == "ami_convergence"
        assert stats["iterations"] == 1 and stats["confirming_iterations"] == 0

    def test_a_result_that_only_regroups_context_is_not_applied(self):
        """Context clusters never move, so such a result would only reissue the core's ids."""
        current = {"A": ["a1", "a2"], "B": ["b1"], "C": ["c1"]}
        operation = {
            "seed_id": "A", "input_cluster_ids": {"A", "B"}, "scope_cluster_ids": {"A", "B", "C"},
            "context_headers": {"c1"}, "ami": 0.6,
            # The core is as it was; the context sequence c1 was put with b1
            "output_clusters": {"new1": ["a1", "a2"], "new2": ["b1", "c1"]},
            "scope_signature": (frozenset(["a1", "a2", "b1", "c1"]),
                                frozenset([frozenset(["a1", "a2"]), frozenset(["b1", "c1"])])),
        }
        for independent in (False, True):
            result, changed, converged = execute_refinement_operations(current, [operation],
                                                                       independent=independent)
            assert not changed
            assert result == current
            # The scope is remembered as it stands, context included, so it is not clustered again
            assert (frozenset(["a1", "a2", "b1", "c1"]),
                    frozenset([frozenset(["a1", "a2"]), frozenset(["b1"]), frozenset(["c1"])])) in converged

    @pytest.mark.parametrize("scenario, expected", [
        # A's scope has core A, B and context C, and only regroups C. B waits behind it, and
        # B's own scope reaches D, where B and D belong together
        ("blocked_seed", [["a1", "a2", "a3"], ["b1", "b2", "d1"], ["c1"]]),
        # D's scope has context C and only regroups it. In the confirming iteration that no-op
        # comes before B's scope, where B and C belong together
        ("overlapping_change", [["a1", "a2", "a3"], ["b1", "b2", "c1"], ["d1"]]),
    ])
    def test_context_regrouping_does_not_hide_a_change(self, monkeypatch, scenario, expected):
        from gaphack import cluster_refinement as cr
        from gaphack.cluster_refinement import RefinementConfig, iterative_refinement
        clusters = {"A": ["a1", "a2", "a3"], "B": ["b1", "b2"], "C": ["c1"], "D": ["d1"]}
        headers = [h for members in clusters.values() for h in members]
        sequences = ["A" * 10 + "CGT"[i % 3] * (i + 1) for i in range(len(headers))]
        state, issued = {}, []

        def id_of(all_clusters, name):
            return next((cid for cid, members in all_clusters.items() if set(members) == set(clusters[name])), None)

        def scope_of(seed_clusters, all_clusters, *args, **kwargs):
            (seed,) = seed_clusters
            name = next((n for n, members in clusters.items() if set(members) == set(all_clusters[seed])), None)
            if scenario == "blocked_seed":
                core_names = {"A": ["A", "B"], "B": ["B", "D"]}.get(name, [name])
                context_names = {"A": ["C"]}.get(name, [])
            else:
                core_names = {"A": ["A", "B", "C"], "B": ["B", "C"]}.get(name, [name])
                context_names = {"D": ["C"]}.get(name, [])
            core = [seed] if name is None else [c for c in (id_of(all_clusters, n) for n in core_names) if c]
            context = [] if name is None else [c for c in (id_of(all_clusters, n) for n in context_names) if c]
            ids = core + context
            scope_headers = [h for cid in ids for h in all_clusters[cid]]
            state.update(seed=name, groups=[list(all_clusters[cid]) for cid in ids])
            return ids, core, [sequences[headers.index(h)] for h in scope_headers], scope_headers

        def cluster_scope(scope_sequences, scope_headers, *args, **kwargs):
            def named(groups):
                issued.extend(f"new{len(issued) + k + 1}" for k in range(len(groups)))
                return dict(zip(issued[-len(groups):], groups)), {}
            seed, members = state["seed"], set(scope_headers)
            if scenario == "blocked_seed" and seed == "A" and "c1" in members:
                return named([["a1", "a2", "a3"], ["b1", "b2", "c1"]])     # only the context differs
            if scenario == "blocked_seed" and seed == "B" and members == {"b1", "b2", "d1"}:
                return named([["b1", "b2", "d1"]])
            if scenario == "overlapping_change" and seed == "D" and members == {"d1", "c1"}:
                return named([["d1", "c1"]])                                # only the context differs
            if scenario == "overlapping_change" and seed == "B" and members == {"b1", "b2", "c1"}:
                return named([["b1", "b2", "c1"]])
            return named(state["groups"])

        monkeypatch.setattr(cr, "ClusterGraph", lambda *args, **kwargs: object())
        monkeypatch.setattr(cr, "build_refinement_scope", scope_of)
        monkeypatch.setattr(cr, "apply_full_gaphack_to_scope_with_metadata", cluster_scope)
        result, info = iterative_refinement(clusters, sequences, headers, min_split=0.005, max_lump=0.02,
                                            target_percentile=95, close_threshold=0.03, max_iterations=10,
                                            config=RefinementConfig(), acceptance=self._AcceptEverything())
        assert sorted(sorted(members) for members in result.values()) == expected
        assert info.summary_stats["convergence_reason"] == "ami_convergence"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestIterationLimitDefault:
    """The library's limit follows the acceptance rule unless the caller sets one."""

    def test_without_an_acceptance_rule_it_stays_ten(self):
        assert RefinementConfig(accept="all").max_iterations == 10
        assert RefinementConfig.previous_algorithm().max_iterations == 10
        assert RefinementConfig().max_iterations == 100      # the default has a rule

    @pytest.mark.parametrize("rule", ["hybrid:3", "improve"])
    def test_with_an_acceptance_rule_it_is_the_commands_hundred(self, rule):
        """A run with a rule settles in 5 to 45 iterations on the ITS test sets: ten stops it early."""
        assert RefinementConfig(accept=rule).max_iterations == 100

    @pytest.mark.parametrize("rule", ["all", "hybrid:3"])
    def test_a_limit_the_caller_gives_is_kept(self, rule):
        assert RefinementConfig(accept=rule, max_iterations=7).max_iterations == 7
