"""Tests for gaphack-refine's context-free distances, acceptance rules and final stages."""
import random
import shutil
from pathlib import Path

import numpy as np
import pytest

from gaphack.refine_acceptance import AcceptanceRule, LocalGapObjective
from gaphack.refine_distances import (PairwiseDistanceStore, _PairTable, fast_merge_threshold,
                                      mismatch_threshold)
from gaphack.refine_final import consolidate_parts, place_singletons
from gaphack.refine_thresholds import MismatchThresholds


class MatrixSource:
    """A distance source over a fixed matrix."""

    def __init__(self, matrix, headers, radius=0.05, length=500):
        self.matrix = np.asarray(matrix, dtype=float)
        self.index = {h: i for i, h in enumerate(headers)}
        self.length = length
        self.near = [np.array([j for j in np.flatnonzero(row <= radius) if j != i])
                     for i, row in enumerate(self.matrix)]

    def submatrix(self, rows, cols=None):
        cols = rows if cols is None else cols
        return self.matrix[np.ix_(rows, cols)]


def blocks(sizes, within, between):
    """Headers and a matrix with `within` inside each block and `between` across blocks."""
    n = sum(sizes)
    matrix = np.full((n, n), between, dtype=float)
    start = 0
    for size in sizes:
        matrix[start:start + size, start:start + size] = within
        start += size
    np.fill_diagonal(matrix, 0.0)
    return [f"s{i}" for i in range(n)], matrix


class TestPairTable:
    def test_matches_a_dict_through_growth(self):
        rng = np.random.default_rng(0)
        table = _PairTable(capacity=16)
        expected = {}
        for _ in range(12):
            keys = np.unique(rng.integers(1, 2 ** 62, 900, dtype=np.uint64))
            keys = np.array([k for k in keys.tolist() if k not in expected], dtype=np.uint64)
            values = rng.random(len(keys))
            table.put(keys, values)
            expected.update(zip(keys.tolist(), values.tolist()))
        all_keys = np.array(list(expected), dtype=np.uint64)
        got, found = table.get(all_keys)
        assert found.all()
        assert got.tolist() == list(expected.values())
        assert table.size == len(expected)

    def test_missing_keys_and_nan_values(self):
        table = _PairTable()
        table.put(np.array([5, 9], dtype=np.uint64), np.array([np.nan, 0.25]))
        got, found = table.get(np.array([5, 9, 7], dtype=np.uint64))
        assert found.tolist() == [True, True, False]
        assert np.isnan(got[0]) and got[1] == 0.25


BASE = ("ATGCGTACGTTAGCCTAGGATCCGATTACGGCATCGATCGGATTCCAGTACGATCGATGCTAGCTAGGCTAACGTAGCTTAGGCAT"
        "CGGATCGATTAGCTACGATCGGCTAGCTTAGGATCGCATGCATCGATTCGGATAGCTAGCATCGGATCGATATCGGCTAGCTAGC")


def mutated(position):
    s = list(BASE)
    s[position] = "A" if s[position] != "A" else "C"
    return "".join(s)


class TestPairwiseDistanceStore:
    def test_identical_sequences_share_a_row(self):
        store = PairwiseDistanceStore(["a", "b", "c"], [BASE, BASE.lower(), mutated(40)], workers=1)
        try:
            assert store.n_rows == 2
            matrix = store.submatrix([0, 1, 2])
            assert matrix[0, 1] == 0.0
            assert matrix[0, 2] == matrix[1, 2] == pytest.approx(1 / len(BASE))
            assert store.computed == 1
        finally:
            store.close()

    def test_distances_do_not_depend_on_input_order(self):
        seqs = {f"h{i}": mutated(20 + 7 * i) for i in range(5)}
        headers = list(seqs)
        shuffled = headers[::-1]
        one = PairwiseDistanceStore(headers, [seqs[h] for h in headers], workers=1)
        two = PairwiseDistanceStore(shuffled, [seqs[h] for h in shuffled], workers=1)
        try:
            assert one.fingerprint() == two.fingerprint()
            a = one.submatrix([one.index[h] for h in headers])
            b = two.submatrix([two.index[h] for h in headers])
            assert np.array_equal(a, b)
            assert np.array_equal(a, a.T)
        finally:
            one.close()
            two.close()

    @pytest.mark.skipif(shutil.which("vsearch") is None, reason="vsearch not installed")
    def test_near_lists_and_cache_round_trip(self, tmp_path):
        seqs = [BASE, mutated(30), mutated(60), BASE]
        headers = ["a", "b", "c", "d"]
        store = PairwiseDistanceStore(headers, seqs, workers=1)
        try:
            store.build_near(radius=0.025)
            assert sorted(store.near[0].tolist()) == [1, 2, 3]   # includes its identical twin
            path = store.save(tmp_path)
            assert path.exists()
            pairs = store.computed
        finally:
            store.close()
        again = PairwiseDistanceStore(headers[::-1], seqs[::-1], workers=1)
        try:
            assert again.load(tmp_path, radius=0.02)
            assert again.near_radius == 0.02
            assert sorted(again.near[again.index["a"]].tolist()) == sorted(
                again.index[h] for h in ("b", "c", "d"))
            again.submatrix([0, 1, 2, 3])
            assert again.computed == 0 and pairs > 0
        finally:
            again.close()


    @pytest.mark.skipif(shutil.which("vsearch") is None, reason="vsearch not installed")
    def test_near_lists_are_complete_in_a_dense_neighbourhood(self):
        # More sequences within the radius of each other than vsearch's default searches return,
        # and more than the 200 hits per query the near search once stopped at
        variants = sorted({BASE[:p] + base + BASE[p + 1:] for p in range(5, 165) for base in "AC"
                           if BASE[p] != base})
        assert len(variants) > 220
        store = PairwiseDistanceStore([f"v{i}" for i in range(len(variants))], variants, workers=2)
        try:
            store.build_near(radius=0.02)
            assert {len(store.near[i]) for i in range(len(variants))} == {len(variants) - 1}
        finally:
            store.close()

    @pytest.mark.skipif(shutil.which("vsearch") is None, reason="vsearch not installed")
    def test_near_lists_from_an_older_search_are_not_reused(self, tmp_path):
        seqs = [BASE, mutated(30), mutated(60)]
        headers = ["a", "b", "c"]
        store = PairwiseDistanceStore(headers, seqs, workers=1)
        try:
            store.build_near(radius=0.025)
            path = store.save(tmp_path)
        finally:
            store.close()
        with np.load(path) as saved:
            older = {name: saved[name] for name in saved.files if name != "near_version"}
        np.savez(path, **older)
        again = PairwiseDistanceStore(headers, seqs, workers=1)
        try:
            assert again.load(tmp_path, radius=0.025)
            assert again.near is None
            again.submatrix([0, 1, 2])
            assert again.computed == 0   # the saved distances are still used
        finally:
            again.close()

    def test_cache_from_other_scorer_versions_is_not_reused(self, tmp_path, monkeypatch, caplog):
        from gaphack import refine_distances
        seqs = [BASE, mutated(30), mutated(60)]
        headers = ["a", "b", "c"]

        def store_with_all_pairs():
            store = PairwiseDistanceStore(headers, seqs, workers=1)
            store.submatrix([0, 1, 2])
            return store

        store = store_with_all_pairs()
        try:
            path = store.save(tmp_path)
        finally:
            store.close()
        with np.load(path) as saved:
            fields = {name: saved[name] for name in saved.files}
        assert str(fields["scorer"]) == refine_distances.scorer_versions()
        assert "adjusted-identity " in str(fields["scorer"]) and "biopython " in str(fields["scorer"])

        again = PairwiseDistanceStore(headers, seqs, workers=1)
        try:
            assert again.load(tmp_path)                 # same versions: reused
            again.submatrix([0, 1, 2])
            assert again.computed == 0
        finally:
            again.close()

        # Written by another version of a scoring library, and by a build that recorded none
        other = dict(fields, scorer="adjusted-identity 0.0.1, biopython 1.0")
        unrecorded = {name: value for name, value in fields.items() if name != "scorer"}
        for contents, named in ((other, "adjusted-identity 0.0.1"), (unrecorded, "unrecorded versions")):
            np.savez(path, **contents)
            caplog.clear()
            fresh = PairwiseDistanceStore(headers, seqs, workers=1)
            try:
                with caplog.at_level("WARNING", logger="gaphack.refine_distances"):
                    assert not fresh.load(tmp_path)
                assert named in caplog.text and str(path) in caplog.text
                fresh.submatrix([0, 1, 2])
                assert fresh.computed == 3              # nothing was taken from the file
                fresh.save(tmp_path)                    # and the file is replaced
            finally:
                fresh.close()
            with np.load(path) as saved:
                assert str(saved["scorer"]) == refine_distances.scorer_versions()

    def test_near_search_versions_names_both_programs(self, monkeypatch):
        from gaphack import refine_distances
        monkeypatch.setattr(refine_distances, "_vsearch_version", lambda: "2.30.0")
        versions = refine_distances.near_search_versions()
        assert versions.startswith("vsearch 2.30.0, edlib ") and "unknown" not in versions

    def test_vsearch_version_is_read_from_what_vsearch_prints(self, monkeypatch):
        from gaphack import refine_distances

        class Printed:
            stdout = ""
            stderr = "vsearch v2.27.1_linux_x86_64, 15.6GB RAM, 4 cores\nhttps://github.com/torognes/vsearch\n"

        monkeypatch.setattr(refine_distances.subprocess, "run", lambda *a, **k: Printed())
        assert refine_distances._vsearch_version() == "2.27.1"

        def not_installed(*args, **kwargs):
            raise FileNotFoundError("vsearch")

        monkeypatch.setattr(refine_distances.subprocess, "run", not_installed)
        assert refine_distances._vsearch_version() == "unknown"
        assert refine_distances.near_search_versions().startswith("vsearch unknown, edlib ")

    @pytest.mark.skipif(shutil.which("vsearch") is None, reason="vsearch not installed")
    def test_near_lists_from_another_vsearch_or_edlib_are_built_again(self, tmp_path, monkeypatch, caplog):
        """vsearch proposes the pairs and edlib filters them: the lists belong to their versions.
        The distances do not, so they are kept."""
        from gaphack import refine_distances
        from gaphack.refine_distances import build_distance_store
        seqs = [BASE, mutated(30), mutated(60)]
        headers = ["a", "b", "c"]
        store = build_distance_store(headers, seqs, radius=0.025, cache_directory=tmp_path, workers=1)
        try:
            path = store.cache_path(tmp_path)
            expected = [sorted(store.near[i].tolist()) for i in range(3)]
        finally:
            store.close()
        with np.load(path) as saved:
            fields = {name: saved[name] for name in saved.files}
        assert str(fields["near_tools"]) == refine_distances.near_search_versions()

        other = dict(fields, near_tools="vsearch 1.0.0, edlib 1.0.0")
        unrecorded = {name: value for name, value in fields.items() if name != "near_tools"}
        for contents, named in ((other, "vsearch 1.0.0"), (unrecorded, "unrecorded versions")):
            np.savez(path, **contents)
            caplog.clear()
            direct = PairwiseDistanceStore(headers, seqs, workers=1)
            try:
                with caplog.at_level("INFO", logger="gaphack.refine_distances"):
                    assert direct.load(tmp_path, radius=0.025)
                assert direct.near is None and named in caplog.text
            finally:
                direct.close()
            again = build_distance_store(headers, seqs, radius=0.025, cache_directory=tmp_path, workers=1)
            try:
                assert again.computed == 0              # every distance came from the file
                assert [sorted(again.near[i].tolist()) for i in range(3)] == expected
            finally:
                again.close()
            with np.load(path) as saved:                # and the file now names this vsearch
                assert str(saved["near_tools"]) == refine_distances.near_search_versions()

        # The same versions: the saved lists are used, and vsearch is not run
        def no_search(*args, **kwargs):
            raise AssertionError("the near search ran although the saved lists were current")

        monkeypatch.setattr(PairwiseDistanceStore, "build_near", no_search)
        reused = build_distance_store(headers, seqs, radius=0.025, cache_directory=tmp_path, workers=1)
        try:
            assert [sorted(reused.near[i].tolist()) for i in range(3)] == expected
        finally:
            reused.close()

    def test_two_runs_saving_the_same_cache_at_once_both_succeed(self, tmp_path, monkeypatch):
        """Two runs on the same input write a cache of the same name. With one fixed temporary
        name, the second run's rename found the file gone and the run failed (FileNotFoundError),
        sometimes after refinement had finished."""
        from gaphack import refine_distances
        seqs = [BASE, mutated(30), mutated(60)]
        headers = ["a", "b", "c"]
        first = PairwiseDistanceStore(headers, seqs, workers=1)
        other = PairwiseDistanceStore(headers[::-1], seqs[::-1], workers=1)
        savez = np.savez
        interleaved = []

        def the_other_run_saves_meanwhile(file, **fields):
            savez(file, **fields)
            if not interleaved:                 # between this write and its rename
                interleaved.append(None)
                interleaved[0] = other.save(tmp_path)

        try:
            first.submatrix([0, 1, 2])
            other.submatrix([0, 1, 2])
            monkeypatch.setattr(refine_distances.np, "savez", the_other_run_saves_meanwhile)
            path = first.save(tmp_path)
        finally:
            first.close()
            other.close()
        assert interleaved == [path]
        assert [p.name for p in tmp_path.iterdir()] == [path.name]   # no temporary file left
        again = PairwiseDistanceStore(headers, seqs, workers=1)
        try:
            assert again.load(tmp_path)
            again.submatrix([0, 1, 2])
            assert again.computed == 0
        finally:
            again.close()

    def test_a_failed_save_leaves_no_temporary_file(self, tmp_path, monkeypatch):
        from gaphack import refine_distances
        store = PairwiseDistanceStore(["a", "b"], [BASE, mutated(30)], workers=1)

        def disk_full(file, **fields):
            assert list(tmp_path.glob("*.tmp.npz"))
            raise OSError(28, "No space left on device")

        try:
            store.submatrix([0, 1])
            monkeypatch.setattr(refine_distances.np, "savez", disk_full)
            with pytest.raises(OSError):
                store.save(tmp_path)
        finally:
            store.close()
        assert list(tmp_path.iterdir()) == []

    def test_a_cache_that_cannot_be_saved_does_not_stop_the_run(self, tmp_path, monkeypatch, caplog):
        """The cache only saves time. A run that cannot write it warns and goes on: at the end of
        refine_clusters a failed save lost a finished result."""
        def cannot_save(self, directory):
            raise PermissionError(13, "Permission denied", str(directory))

        store = PairwiseDistanceStore(["a", "b"], [BASE, mutated(30)], workers=1)
        try:
            monkeypatch.setattr(PairwiseDistanceStore, "save", cannot_save)
            with caplog.at_level("WARNING", logger="gaphack.refine_distances"):
                assert store.save_or_warn(tmp_path) is None
            assert "Permission denied" in caplog.text and str(tmp_path) in caplog.text
        finally:
            store.close()

    @pytest.mark.skipif(shutil.which("vsearch") is None, reason="vsearch not installed")
    def test_building_the_store_goes_on_when_the_cache_cannot_be_saved(self, tmp_path, monkeypatch,
                                                                       caplog):
        from gaphack.refine_distances import build_distance_store

        def cannot_save(self, directory):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(PairwiseDistanceStore, "save", cannot_save)
        with caplog.at_level("WARNING", logger="gaphack.refine_distances"):
            store = build_distance_store(["a", "b", "c"], [BASE, mutated(30), mutated(60)],
                                         radius=0.025, cache_directory=tmp_path, workers=1)
        try:
            assert store.near is not None
            assert "No space left on device" in caplog.text
        finally:
            store.close()

    def test_alignment_workers_keep_no_pair_cache(self, monkeypatch):
        from gaphack import refine_distances
        from gaphack.utils import pair_score_cache
        monkeypatch.setattr(pair_score_cache, "max_entries", 1000)
        for name in ("_worker_sequences", "_worker_length", "_worker_hp", "_worker_aligner",
                     "_worker_edlib_params"):
            monkeypatch.setattr(refine_distances, name, getattr(refine_distances, name))
        rows = sorted([BASE, mutated(30), mutated(60)])
        refine_distances._init_worker(rows, len(BASE), 6)
        distances = refine_distances._affine_chunk([(0, 1), (0, 2), (1, 2)])
        assert len(pair_score_cache) == 0
        store = PairwiseDistanceStore(["a", "b", "c"], rows, workers=1)
        try:
            assert distances == store.submatrix([0, 1, 2])[np.triu_indices(3, 1)].tolist()
        finally:
            store.close()

    def test_rank_follows_content_not_names_or_input_order(self):
        seqs = {"zeta": mutated(20), "alpha": mutated(90), "mid": BASE}
        for headers in (["zeta", "alpha", "mid"], ["mid", "zeta", "alpha"]):
            store = PairwiseDistanceStore(headers, [seqs[h] for h in headers], workers=1)
            try:
                assert (sorted(headers, key=lambda h: store.rank[store.index[h]])
                        == sorted(headers, key=lambda h: seqs[h]))
            finally:
                store.close()


class TestContentOrder:
    def test_ranks_follow_sequences_then_names(self):
        from gaphack.cluster_refinement import cluster_ranks, content_ranks
        ranks = content_ranks(["z", "a", "m", "b"], ["CCC", "ttt", "AAA", "TTT"])
        assert sorted(ranks, key=ranks.get) == ["m", "z", "a", "b"]
        assert cluster_ranks({"x": ["a", "z"], "y": ["m"], "empty": []}, ranks) == {"x": 1, "y": 0, "empty": 4}

    def test_scope_outputs_are_numbered_by_size_then_first_member(self):
        from types import SimpleNamespace
        from gaphack.cluster_refinement import apply_full_gaphack_to_scope_with_metadata
        from gaphack.refinement_types import ClusterIDGenerator
        # Two clusters of equal size and a singleton. The tighter pair merges first, so the
        # clustering lists it first; the numbering must not follow that
        matrix = np.full((5, 5), 0.05)
        matrix[np.ix_([1, 3], [1, 3])] = 0.001
        matrix[np.ix_([0, 4], [0, 4])] = 0.002
        np.fill_diagonal(matrix, 0.0)
        store = SimpleNamespace(scope_provider=lambda headers: SimpleNamespace(
            build_distance_matrix=lambda: matrix, normalization_length=500))
        headers = [f"h{i}" for i in range(5)]
        clusters, _ = apply_full_gaphack_to_scope_with_metadata(
            [""] * 5, headers, min_split=0.005, max_lump=0.02,
            cluster_id_generator=ClusterIDGenerator(stage_name="refined", refinement_count=0),
            distance_store=store)
        assert list(clusters.values()) == [["h0", "h4"], ["h1", "h3"], ["h2"]]

    def test_neighbours_at_equal_distance_follow_content_order(self):
        from gaphack.cluster_refinement import RefinementConfig, build_refinement_scope
        clusters = {"seed": ["s"], "b_id": ["x"], "a_id": ["y"]}
        graph = SimpleGraph({"seed": [("a_id", 0.01), ("b_id", 0.01)]})
        ranks = {"s": 0, "x": 1, "y": 2}
        scope, _, _, scope_headers = build_refinement_scope(
            ["seed"], clusters, graph, ["AA", "CC", "GG"], ["s", "x", "y"], max_lump=0.02,
            close_threshold=0.02, config=RefinementConfig(max_full_gaphack_size=2),
            header_order=ranks, cluster_order={"seed": 0, "b_id": 1, "a_id": 2})
        assert scope == ["seed", "b_id"] and scope_headers == ["s", "x"]   # room for one neighbour


class SimpleGraph:
    def __init__(self, neighbours):
        self.neighbours = neighbours

    def get_neighbors_within_distance(self, cluster_id, max_distance):
        return [(c, d) for c, d in self.neighbours.get(cluster_id, []) if d <= max_distance]


class TestFastMergeThreshold:
    @pytest.mark.parametrize("length", [582, 600, 609, 617])
    def test_same_cutoff_across_nearby_lengths(self, length):
        threshold, mismatches = fast_merge_threshold(0.005, length)
        assert mismatches == 3
        assert 3 / length < threshold < 4 / length

    def test_rounds_to_nearest_mismatch(self):
        assert fast_merge_threshold(0.005, 480)[1] == 2
        assert fast_merge_threshold(0.005, 720)[1] == 4

    def test_zero_min_split_merges_nothing_extra(self):
        assert fast_merge_threshold(0.0, 600) == (0.0, 0)

    @pytest.mark.parametrize("length", [250, 582, 600, 609, 617, 1200])
    @pytest.mark.parametrize("mismatches", [0, 1, 3, 4, 12])
    def test_mismatch_threshold_admits_exactly_that_count(self, mismatches, length):
        threshold = mismatch_threshold(mismatches, length)
        assert mismatches / length < threshold < (mismatches + 1) / length


class TestMismatchThresholds:
    @pytest.mark.parametrize("length", [500, 582, 600, 609, 617, 619, 699])
    def test_full_its_defaults_do_not_depend_on_length(self, length):
        t = MismatchThresholds().for_length(length)
        assert (t.min_split, t.max_lump, t.close, t.placement_margin) == (5, 12, 12, 4)
        assert not t.scaled_defaults

    @pytest.mark.parametrize("length, expected", [(250, (2, 5, 2)), (499, (4, 10, 3)), (700, (6, 14, 5)),
                                                  (1200, (10, 24, 8)), (16, (0, 0, 0))])
    def test_defaults_scale_outside_full_its(self, length, expected):
        t = MismatchThresholds().for_length(length)
        assert (t.min_split, t.max_lump, t.placement_margin) == expected
        assert t.scaled_defaults

    def test_explicit_counts_do_not_scale(self):
        t = MismatchThresholds(min_split=2, max_lump=9, close=11, placement_margin=1,
                               fallback_cut=5).for_length(250)
        assert (t.min_split, t.max_lump, t.close, t.placement_margin, t.fallback_cut) == (2, 9, 11, 1, 5)
        assert not t.scaled_defaults

    @pytest.mark.parametrize("length", [582, 600, 609, 617, 619])
    def test_cutoffs_admit_exactly_the_count(self, length):
        t = MismatchThresholds().for_length(length)
        assert 12 / length <= t.max_lump_cutoff < 13 / length
        assert 12 / length <= t.close_cutoff < 13 / length
        assert 5 / length < t.min_split_cutoff < 6 / length
        assert t.gap_cap == 12 / length
        assert t.near_radius == 16 / length

    @pytest.mark.parametrize("length", [582, 600, 609, 617, 619])
    def test_placement_margin_is_the_same_count_at_every_distance(self, length):
        cutoff = MismatchThresholds().for_length(length).placement_margin_cutoff
        for low in range(13):
            assert (low + 4) / length - low / length >= cutoff
            assert (low + 3) / length - low / length < cutoff

    def test_scope_cutoffs_use_the_scope_length(self):
        t = MismatchThresholds().for_length(600)
        low, high = t.scope_cutoffs(550)
        assert 5 / 550 < low < 6 / 550 and 12 / 550 <= high < 13 / 550

    @pytest.mark.parametrize("settings, message", [
        ({"min_split": 12, "max_lump": 12}, "must be below"),
        ({"max_lump": 12, "close": 11}, "at least"),
        ({"min_split": 5, "max_lump": 2}, "must be below"),
    ])
    def test_rejects_inconsistent_counts(self, settings, message):
        with pytest.raises(ValueError, match=message):
            MismatchThresholds(**settings).for_length(600)

    @pytest.mark.parametrize("value", [-1, 0.005])
    def test_rejects_values_that_are_not_counts(self, value):
        with pytest.raises(ValueError, match="whole number"):
            MismatchThresholds(max_lump=value)

    @pytest.mark.parametrize("length, expected", [(600, 12), (582, 12), (500, 12), (800, 16)])
    def test_legacy_close_fraction(self, length, expected):
        assert MismatchThresholds(legacy_close_fraction=0.02).for_length(length).close == expected

    def test_refine_rejects_counts_with_fractions(self):
        from gaphack.cluster_refinement import RefinementConfig, refine_clusters
        config = RefinementConfig(distance_method="spoa", accept="all", split_pass=False, placement=False)
        with pytest.raises(ValueError, match="not both"):
            refine_clusters({"a": ["s"]}, ["A" * 600], ["s"], 0.005, None, 95, config=config,
                            thresholds=MismatchThresholds())
        with pytest.raises(ValueError, match="both min_split and max_lump"):
            refine_clusters({"a": ["s"]}, ["A" * 600], ["s"], None, 0.02, 95, config=config)

    @pytest.mark.parametrize("args, expected", [
        (["--min-split", "0.005"], "--min-split-mismatches"),
        (["--max-lump", "0.02"], "--max-lump-mismatches"),
        (["--min-split-mismatches", "0.005"], "--min-split-mismatches"),
        (["--max-lump-mismatches", "0.02"], "--max-lump-mismatches"),
        (["--close-mismatches", "-1"], "--close-mismatches"),
        (["--close-threshold", "0.02", "--close-mismatches", "12"], "not both"),
        (["--no-fallback-cut", "--fallback-cut-mismatches", "8"], "not both"),
        (["--fallback-cut-mismatches", "8", "--gap-method", "local"], "--gap-method global"),
        (["--split-max-size", "0"], "--split-max-size"),
    ])
    def test_cli_rejects_fractions_and_conflicts(self, args, expected, tmp_path, monkeypatch, capsys):
        from gaphack import refine_cli
        monkeypatch.setattr("sys.argv", ["gaphack-refine", "--input-dir", str(tmp_path),
                                         "--output-dir", str(tmp_path / "out"), *args])
        with pytest.raises(SystemExit) as stop:
            refine_cli.main()
        assert stop.value.code == 2
        assert expected in capsys.readouterr().err


class TestFallbackCut:
    """Where a scope has no barcode gap, it is cut at a fixed distance."""
    LENGTH = 100

    @classmethod
    def _scope(cls, matrix, fallback_cut, min_split=1, max_lump=6, gap_method="global"):
        from types import SimpleNamespace
        from gaphack.cluster_refinement import apply_full_gaphack_to_scope_with_metadata
        from gaphack.refine_thresholds import ResolvedThresholds
        from gaphack.refinement_types import ClusterIDGenerator
        matrix = np.asarray(matrix, dtype=float)
        store = SimpleNamespace(scope_provider=lambda headers: SimpleNamespace(
            build_distance_matrix=lambda: matrix, normalization_length=cls.LENGTH))
        thresholds = ResolvedThresholds(cls.LENGTH, min_split, max_lump, max_lump, 1, fallback_cut=fallback_cut)
        clusters, metadata = apply_full_gaphack_to_scope_with_metadata(
            [""] * len(matrix), [str(i) for i in range(len(matrix))], gap_method=gap_method,
            cluster_id_generator=ClusterIDGenerator(stage_name="refined", refinement_count=0),
            distance_store=store, thresholds=thresholds)
        return [[int(h) for h in members] for members in clusters.values()], metadata

    @classmethod
    def _line(cls, positions):
        """Sequences along a line, at these positions in mismatches."""
        at = np.array(positions, dtype=float)
        return np.abs(at[:, None] - at[None, :]) / cls.LENGTH

    @classmethod
    def _star(cls, private):
        """A species whose members each carry their own mismatches from a shared ancestor."""
        own = np.array(private, dtype=float)
        matrix = (own[:, None] + own[None, :]) / cls.LENGTH
        np.fill_diagonal(matrix, 0.0)
        return matrix

    @pytest.mark.parametrize("length, expected", [(500, 8), (600, 8), (699, 8), (250, 3), (499, 7), (700, 9)])
    def test_default_count(self, length, expected):
        t = MismatchThresholds().for_length(length)
        assert t.fallback_cut == expected
        assert t.as_dict()["fallback_cut_mismatches"] == expected

    def test_cutoff_admits_exactly_the_count_at_the_scope_length(self):
        t = MismatchThresholds().for_length(600)
        assert 8 / 550 < t.scope_fallback_cutoff(550) < 9 / 550

    def test_left_out_on_request(self):
        t = MismatchThresholds().for_length(600, with_fallback=False)
        assert t.fallback_cut is None and t.scope_fallback_cutoff(600) is None
        assert t.as_dict()["fallback_cut_mismatches"] is None
        assert not MismatchThresholds(min_split=4, max_lump=12, placement_margin=4).for_length(
            1200, with_fallback=False).scaled_defaults

    def test_default_moves_inside_the_other_counts(self):
        assert MismatchThresholds(max_lump=6).for_length(600).fallback_cut == 6
        assert MismatchThresholds(min_split=9, max_lump=12).for_length(600).fallback_cut == 9

    @pytest.mark.parametrize("settings", [{"fallback_cut": 13}, {"fallback_cut": 3},
                                          {"max_lump": 6, "fallback_cut": 8}])
    def test_rejects_a_cut_outside_the_other_counts(self, settings):
        with pytest.raises(ValueError, match="must lie from min_split"):
            MismatchThresholds(**settings).for_length(600)

    def test_needs_mismatch_thresholds(self):
        from gaphack.cluster_refinement import RefinementConfig, refine_clusters
        with pytest.raises(ValueError, match="give thresholds"):
            refine_clusters({"a": ["s"]}, ["A" * 600], ["s"], 0.005, 0.02, 95,
                            config=RefinementConfig(fallback_cut=True))

    def test_scope_without_a_gap_is_cut_at_the_fallback_distance(self):
        # Ten sequences one mismatch apart in a row: no partition has a gap
        matrix = self._line(range(10))
        clusters, metadata = self._scope(matrix, fallback_cut=None)
        assert clusters == [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]     # a cut at min_split
        assert metadata["gap_size"] <= 0 and not metadata["fallback_cut"]

        clusters, metadata = self._scope(matrix, fallback_cut=3)
        assert clusters == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
        assert metadata["fallback_cut"]

    def test_wide_species_does_not_shatter(self):
        # Twelve sequences 2 to 6 mismatches apart, every one within max_lump of every other
        matrix = self._star([1] * 4 + [2] * 4 + [3] * 4)
        clusters, _ = self._scope(matrix, fallback_cut=None, min_split=3)
        assert [len(c) for c in clusters] == [5] + [1] * 7
        clusters, metadata = self._scope(matrix, fallback_cut=4, min_split=3)
        assert [len(c) for c in clusters] == [8] + [1] * 4
        clusters, metadata = self._scope(matrix, fallback_cut=6, min_split=3)
        assert clusters == [list(range(12))] and metadata["fallback_cut"]

    def test_scope_with_a_gap_is_left_alone(self):
        matrix = self._line([0, 0, 1, 20, 20, 21])
        expected = [[0, 1, 2], [3, 4, 5]]
        for fallback_cut in (None, 1, 3, 6):
            clusters, metadata = self._scope(matrix, fallback_cut=fallback_cut)
            assert clusters == expected and metadata["gap_size"] > 0 and not metadata["fallback_cut"]

    @pytest.mark.parametrize("gap_size", [0.0, None])   # None: undefined, since 0.8.1
    def test_scope_merged_into_one_cluster_stays_whole(self, monkeypatch, gap_size):
        from gaphack import cluster_refinement
        calls = []

        class OneCluster:
            def __init__(self, **settings):
                calls.append(settings)

            def cluster(self, matrix, normalization_length=None):
                everything = list(range(len(matrix)))
                return [everything], [], {"best_config": {"clusters": [everything], "gap_size": gap_size}}

        monkeypatch.setattr(cluster_refinement, "HistogramGapClustering", OneCluster)
        clusters, metadata = self._scope(self._line(range(10)), fallback_cut=3)
        assert clusters == [list(range(10))] and not metadata["fallback_cut"]
        assert len(calls) == 1      # the cut, which would split this scope, was never run

    def test_scope_left_as_singletons_is_cut(self, monkeypatch):
        # gapHACk reports the gap of all singletons as undefined (None): no gap, so the cut runs
        from gaphack import cluster_refinement
        calls = []

        class Singletons:
            def __init__(self, **settings):
                calls.append(settings)

            def cluster(self, matrix, normalization_length=None):
                n = len(matrix)
                if len(calls) == 1:
                    return [], list(range(n)), {"best_config": {"clusters": [[i] for i in range(n)],
                                                                "gap_size": None}}
                return [list(range(n))], [], {"best_config": {"clusters": [list(range(n))],
                                                              "gap_size": None}}

        monkeypatch.setattr(cluster_refinement, "HistogramGapClustering", Singletons)
        clusters, metadata = self._scope(self._line(range(10)), fallback_cut=3)
        assert len(calls) == 2 and metadata["fallback_cut"]
        assert metadata["gap_size"] == 0.0          # refinement's statistics count it as 0.0

    def test_local_gap_is_left_alone(self):
        matrix = self._line(range(10))
        without, _ = self._scope(matrix, fallback_cut=None, gap_method="local")
        clusters, metadata = self._scope(matrix, fallback_cut=3, gap_method="local")
        assert clusters == without and not metadata["fallback_cut"]


class TestAcceptance:
    def test_unknown_rule(self):
        with pytest.raises(ValueError):
            AcceptanceRule("sometimes", MatrixSource(np.zeros((1, 1)), ["a"]))

    def test_improve_needs_a_source(self):
        with pytest.raises(ValueError):
            AcceptanceRule("improve")

    def test_objective_prefers_the_true_blocks(self):
        headers, matrix = blocks([4, 4], within=0.002, between=0.03)
        source = MatrixSource(matrix, headers)
        objective = LocalGapObjective(source)
        wrong = {"x": headers[:2] + headers[4:6], "y": headers[2:4] + headers[6:]}
        objective.bind(wrong)
        right = {"a": headers[:4], "b": headers[4:]}
        assert objective.delta(wrong, {"x", "y"}, right) > 0

    def test_hybrid_explores_then_rejects_a_worse_result(self):
        headers, matrix = blocks([4, 4], within=0.002, between=0.03)
        source = MatrixSource(matrix, headers)
        rule = AcceptanceRule("hybrid:1", source)
        good = {"a": headers[:4], "b": headers[4:]}
        bad = {"x": headers[:2] + headers[4:6], "y": headers[2:4] + headers[6:]}

        rule.begin_iteration(1, good)
        assert rule.decide(good, {"a", "b"}, bad) is True      # exploration keeps anything

        rule.begin_iteration(2, good)
        assert rule.decide(good, {"a", "b"}, bad) is False
        assert rule.stats[2]["rejected"] == 1

    def test_neighbours_beyond_the_cap_do_not_matter(self):
        headers, matrix = blocks([4, 4], within=0.002, between=0.03)
        wide = LocalGapObjective(MatrixSource(matrix, headers, radius=0.05), gap_cap=0.02)
        narrow = LocalGapObjective(MatrixSource(matrix, headers, radius=0.02), gap_cap=0.02)
        clusters = {"a": headers[:4], "b": headers[4:]}
        wide.bind(clusters)
        narrow.bind(clusters)
        members = clusters.__getitem__
        for obj in (wide, narrow):
            assert obj._cluster_gap("a", members, obj.cluster_of.get) == pytest.approx(3 * (0.02 - 0.002))

    def test_commit_keeps_later_decisions_consistent(self):
        headers, matrix = blocks([3, 3, 3], within=0.002, between=0.015)
        source = MatrixSource(matrix, headers)
        objective = LocalGapObjective(source)
        clusters = {"a": headers[:3], "b": headers[3:6], "c": headers[6:]}
        objective.bind(clusters)
        outputs = {"m": headers[:6]}
        objective.commit({"a", "b"}, outputs, clusters)
        updated = {"m": headers[:6], "c": headers[6:]}
        fresh = LocalGapObjective(source)
        fresh.bind(updated)
        assert objective.cluster_of == fresh.cluster_of

    def test_result_resolving_a_conflict_is_always_kept(self):
        headers, matrix = blocks([4, 4], within=0.002, between=0.03)
        source = MatrixSource(matrix, headers)
        rule = AcceptanceRule("improve", source)
        clusters = {"a": headers[:4], "b": headers[3:]}      # s3 is in both
        rule.begin_iteration(1, clusters)
        assert rule.decide(clusters, {"a", "b"}, {"m": headers}) is True


class TestFinalStages:
    def test_clean_gap_stays_split(self):
        headers, matrix = blocks([5, 5], within=0.002, between=0.02)
        source = MatrixSource(matrix, headers)
        parts = consolidate_parts([list(range(5)), list(range(5, 10))], source, min_gap=0.002)
        assert sorted(map(sorted, parts)) == [list(range(5)), list(range(5, 10))]

    def test_parts_without_a_gap_merge(self):
        headers, matrix = blocks([5, 5], within=0.01, between=0.01)
        source = MatrixSource(matrix, headers)
        parts = consolidate_parts([list(range(5)), list(range(5, 10))], source, min_gap=0.002)
        assert len(parts) == 1 and sorted(parts[0]) == list(range(10))

    def test_all_singleton_proposal_stays_whole(self):
        headers, matrix = blocks([4], within=0.01, between=0.01)
        source = MatrixSource(matrix, headers)
        parts = consolidate_parts([[0], [1], [2], [3]], source, min_gap=0.002)
        assert len(parts) == 1 and sorted(parts[0]) == [0, 1, 2, 3]

    def test_singletons_return_to_the_nearest_part(self):
        headers, matrix = blocks([3, 3, 1], within=0.002, between=0.03)
        matrix[6, :3] = matrix[:3, 6] = 0.004
        source = MatrixSource(matrix, headers)
        parts = consolidate_parts([[0, 1, 2], [3, 4, 5], [6]], source, min_gap=0.002)
        assert sorted(map(sorted, parts)) == [[0, 1, 2, 6], [3, 4, 5]]

    def test_placement_needs_a_clear_nearest_cluster(self):
        headers, matrix = blocks([3, 3, 1, 1], within=0.002, between=0.04)
        matrix[6, :3] = matrix[:3, 6] = 0.005                 # clearly nearest to the first
        matrix[7, :3] = matrix[:3, 7] = 0.006                 # a near-tie between both
        matrix[7, 3:6] = matrix[3:6, 7] = 0.007
        source = MatrixSource(matrix, headers)
        clusters = {"a": headers[:3], "b": headers[3:6], "s": [headers[6]], "t": [headers[7]]}
        placed, count = place_singletons(clusters, source, max_lump=0.02, margin=0.005)
        assert count == 1
        assert sorted(placed["a"]) == sorted(headers[:3] + [headers[6]])
        assert placed["t"] == [headers[7]] and "s" not in placed


class TestPresumedWidth:
    """No cluster is taken as narrower than the presumed width (default min-split less half a
    mismatch): a singleton then stands alone when a barcode gap separates it from its nearest
    cluster, as two near-identical records would. Distances here are mismatches / 500."""
    L = 500

    def test_default_is_min_split_less_half_a_mismatch(self):
        from gaphack.refine_thresholds import ThresholdError
        assert MismatchThresholds().for_length(600).presumed_width == 4.5
        assert MismatchThresholds().for_length(1200).presumed_width == 9.5        # min-split scales to 10
        assert MismatchThresholds(min_split=6).for_length(600).presumed_width == 5.5
        assert MismatchThresholds(presumed_width=2).for_length(1200).presumed_width == 2.0   # as given
        assert MismatchThresholds().for_length(16).presumed_width == 0.0          # min-split 0
        assert MismatchThresholds().for_length(600, with_presumed_width=False).presumed_width is None
        t = MismatchThresholds().for_length(500)
        assert t.presumed_width_cutoff == pytest.approx(4.5 / 500)
        assert t.scope_presumed_width(250) == pytest.approx(4.5 / 250)
        assert t.as_dict()["presumed_width_mismatches"] == 4.5
        for bad in (-1, float("nan"), float("inf"), True, "3"):
            with pytest.raises(ThresholdError):
                MismatchThresholds(presumed_width=bad)

    def test_configuration(self):
        from gaphack.cluster_refinement import RefinementConfig
        assert RefinementConfig().presumed_width is True
        assert RefinementConfig.previous_algorithm().presumed_width is False

    @pytest.mark.parametrize("between, placed_with_width", [(6, False), (4, True)])
    def test_placement_needs_no_gap(self, between, placed_with_width):
        # A tight cluster and a singleton: placed by distance alone, as in 0.8.0. With a presumed
        # width of 3.5 a singleton 6 away has a gap of 2.5 and stands alone; one 4 away has 0.5
        headers, matrix = blocks([3, 1], within=1 / self.L, between=between / self.L)
        source = MatrixSource(matrix, headers, length=self.L)
        clusters = {"a": headers[:3], "s": [headers[3]]}
        _, count = place_singletons(clusters, source, max_lump=12 / self.L, margin=4 / self.L)
        assert count == 1
        placed, count = place_singletons(clusters, source, max_lump=12 / self.L, margin=4 / self.L,
                                         width_floor=3.5 / self.L)
        assert count == int(placed_with_width)
        assert ("s" in placed) is not placed_with_width

    def test_placement_uses_a_wider_clusters_own_width(self):
        headers, matrix = blocks([3, 1], within=5 / self.L, between=5.5 / self.L)
        source = MatrixSource(matrix, headers, length=self.L)
        placed, count = place_singletons({"a": headers[:3], "s": [headers[3]]}, source, max_lump=12 / self.L,
                                         margin=4 / self.L, width_floor=3.5 / self.L)
        assert count == 1 and sorted(placed["a"]) == sorted(headers)

    @pytest.mark.parametrize("between, parts_with_width", [(6, 2), (4, 1)])
    def test_split_pass_tests_lone_records(self, between, parts_with_width):
        headers, matrix = blocks([5, 1], within=1 / self.L, between=between / self.L)
        source = MatrixSource(matrix, headers, length=self.L)
        min_gap = 1 / self.L - 1e-9
        assert len(consolidate_parts([list(range(5)), [5]], source, min_gap)) == 1   # returned, 0.8.0
        parts = consolidate_parts([list(range(5)), [5]], source, min_gap, width_floor=3.5 / self.L)
        assert len(parts) == parts_with_width

    def test_merge_without_gap_floors_widths(self):
        from gaphack.refine_nogap import merge_without_gap
        x = np.array([0.0, 4.0])
        matrix = np.abs(x[:, None] - x[None, :]) / self.L
        args = (matrix, 12 / self.L, (1 - 1e-6) / self.L)
        assert merge_without_gap([[0], [1]], *args) == [[0], [1]]
        assert merge_without_gap([[0], [1]], *args, width_floor=3.5 / self.L) == [[0, 1]]

    def test_summary_reports_the_floored_width(self):
        from gaphack.refine_nogap import describe_clusters
        headers, matrix = blocks([3, 1], within=1 / self.L, between=6 / self.L)
        source = MatrixSource(matrix, headers, length=self.L)
        clusters = {"a": headers[:3], "s": [headers[3]]}
        rows = {r["cluster"]: r for r in describe_clusters(clusters, source, 95, width_floor=3.5 / self.L)}
        assert rows["s"]["width"] == pytest.approx(3.5) and rows["a"]["width"] == pytest.approx(3.5)
        assert rows["s"]["gap"] == pytest.approx(6 - 3.5)
        rows = {r["cluster"]: r for r in describe_clusters(clusters, source, 95)}
        assert rows["s"]["width"] == 0.0


class TestGapTiesInRefinement:
    """Since 0.8.1 scopes and the split pass take gaps within GAP_TIE_TOLERANCE as equal and keep the
    earlier configuration (core.REFINE_GAP_RULES); previous_algorithm() and fractional thresholds
    compare exactly (core.PREVIOUS_GAP_RULES)."""

    def test_the_thresholds_carry_the_rules(self):
        from gaphack.core import GAP_TIE_TOLERANCE, PREVIOUS_GAP_RULES, REFINE_GAP_RULES
        assert REFINE_GAP_RULES == dict(presumed_width=None, gap_tie_tolerance=GAP_TIE_TOLERANCE, gap_ties="split")
        t = MismatchThresholds().for_length(600)
        assert t.gap_tie_tolerance is True and t.gap_rules == REFINE_GAP_RULES
        assert t.as_dict()["gap_tie_tolerance"] is True
        old = MismatchThresholds().for_length(600, with_tie_tolerance=False)
        assert old.gap_rules == PREVIOUS_GAP_RULES and old.as_dict()["gap_tie_tolerance"] is False
        t.gap_rules["gap_ties"] = "merged"            # a copy: the module's rules stay as they are
        assert REFINE_GAP_RULES["gap_ties"] == "split"

    def test_configuration(self):
        from gaphack.cluster_refinement import RefinementConfig
        assert RefinementConfig().gap_tie_tolerance is True
        assert RefinementConfig.previous_algorithm().gap_tie_tolerance is False

    def _scope(self, monkeypatch, thresholds):
        """The keyword arguments every HistogramGapClustering of one scope was made with."""
        from gaphack import cluster_refinement
        made = []
        real = cluster_refinement.HistogramGapClustering

        def recording(*args, **kwargs):
            made.append(kwargs)
            return real(*args, **kwargs)
        monkeypatch.setattr(cluster_refinement, "HistogramGapClustering", recording)
        rng = random.Random(3)
        base = "".join(rng.choice("ACGT") for _ in range(500))
        seqs = []
        for i in range(8):
            s = list(base)
            for pos in rng.sample(range(500), 2 if i < 4 else 30):
                s[pos] = "T" if s[pos] != "T" else "G"
            seqs.append("".join(s))
        headers = [f"s{i}" for i in range(8)]
        cluster_refinement.apply_full_gaphack_to_scope_with_metadata(
            seqs, headers, 0.01, 0.02, thresholds=thresholds, quiet=True)
        return made

    def test_scopes_use_them(self, monkeypatch):
        from gaphack.core import PREVIOUS_GAP_RULES, REFINE_GAP_RULES
        made = self._scope(monkeypatch, MismatchThresholds().for_length(500))
        assert made and all(m["gap_tie_tolerance"] == REFINE_GAP_RULES["gap_tie_tolerance"] for m in made)
        made = self._scope(monkeypatch, MismatchThresholds().for_length(500, with_tie_tolerance=False))
        assert made and all(m["gap_tie_tolerance"] == PREVIOUS_GAP_RULES["gap_tie_tolerance"] for m in made)
        made = self._scope(monkeypatch, None)       # fractions: the rules of 0.8.0
        assert made and all(m["gap_tie_tolerance"] == 0.0 for m in made)

    def test_the_split_pass_uses_them(self, monkeypatch):
        from gaphack import refine_final
        from gaphack.core import REFINE_GAP_RULES
        made = []
        real = refine_final.GapOptimizedClustering

        def recording(*args, **kwargs):
            made.append(kwargs)
            return real(*args, **kwargs)
        monkeypatch.setattr(refine_final, "GapOptimizedClustering", recording)
        L = 500
        positions = [0, 1, 2, 30, 31, 32]
        matrix = np.array([[abs(a - b) / L for b in positions] for a in positions])
        headers = [f"h{i}" for i in range(6)]
        source = MatrixSource(matrix, headers)
        from gaphack.refinement_types import ClusterIDGenerator
        for rules, expected in ((None, 0.0), (REFINE_GAP_RULES, REFINE_GAP_RULES["gap_tie_tolerance"])):
            made.clear()
            refine_final.gap_checked_split({"c": headers}, source, 4.5 / L, 12.5 / L, 95, "auto",
                                           ClusterIDGenerator(), gap_rules=rules)
            assert made and made[0]["gap_tie_tolerance"] == expected


class TestPartials:
    def test_split_by_length(self):
        from gaphack.refine_partials import split_partials
        headers = ["a", "b", "c", "d", "e"]
        sequences = ["A" * 100, "A" * 100, "A" * 90, "A" * 60, "A" * 40]
        full, partial, threshold = split_partials(headers, sequences, 0.75)
        assert full == ["a", "b", "c"] and partial == ["d", "e"]
        assert threshold == pytest.approx(0.75 * 90)

    @pytest.mark.skipif(shutil.which("vsearch") is None, reason="vsearch not installed")
    def test_partial_placed_only_when_clearly_nearest(self):
        from gaphack.refine_partials import place_partials
        from gaphack.refinement_types import ClusterIDGenerator
        rng = random.Random(3)
        base = "".join(rng.choice("ACGT") for _ in range(600))

        def variant(sequence, positions):
            s = list(sequence)
            for p in positions:
                s[p] = {"A": "C", "C": "G", "G": "T", "T": "A"}[s[p]]
            return "".join(s)

        # Two groups that differ at 30 sites spread along the sequence
        other = variant(base, range(10, 600, 20))
        sequence_of = {f"a{i}": variant(base, [5 + i]) for i in range(4)}
        sequence_of.update({f"b{i}": variant(other, [7 + i]) for i in range(4)})
        clusters = {"A": [f"a{i}" for i in range(4)], "B": [f"b{i}" for i in range(4)]}
        sequence_of["clear"] = base[300:]                     # second half of group A
        unrelated = "".join(rng.choice("ACGT") for _ in range(300))
        sequence_of["none"] = unrelated
        placed, records = place_partials(clusters, ["clear", "none"], sequence_of, max_lump=0.02,
                                         cluster_id_generator=ClusterIDGenerator(stage_name="refined"),
                                         workers=1)
        status = {r["header"]: r["status"] for r in records}
        assert status == {"clear": "placed", "none": "no_hit"}
        assert "clear" in placed["A"]
        assert sum("none" in m for m in placed.values()) == 1
        assert sorted(h for m in placed.values() for h in m) == sorted(sequence_of)


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("vsearch") is None, reason="vsearch not installed")
class TestContextFreeRefinement:
    @staticmethod
    def _load():
        from gaphack.utils import load_sequences_from_fasta
        fasta = Path(__file__).parent.parent / "examples" / "data" / "collybia_nuda_test.fasta"
        sequences, headers, _ = load_sequences_from_fasta(str(fasta))
        return sequences, headers

    @staticmethod
    def _refine(sequences, headers, start, tmp=None):
        from gaphack.cluster_refinement import RefinementConfig, refine_clusters
        config = RefinementConfig(close_threshold=0.02, max_iterations=20, search_method="vsearch",
                                  distance_method="affine", accept="hybrid:3", split_pass=True,
                                  placement=True, distance_cache=tmp, fallback_cut=False)
        return refine_clusters(all_clusters=start, sequences=sequences, headers=headers,
                               min_split=0.005, max_lump=0.02, target_percentile=95, config=config)

    def test_converges_keeps_every_sequence_and_is_repeatable(self, tmp_path):
        sequences, headers = self._load()
        half = len(headers) // 2
        start = {"start_a": headers[:half], "start_b": headers[half:]}
        refined, info = self._refine(sequences, headers, start, tmp_path)
        assert sorted(h for m in refined.values() for h in m) == sorted(headers)
        assert info.summary_stats["convergence_reason"] == "ami_convergence"
        assert info.summary_stats["acceptance"]["rule"] == "hybrid:3"
        assert "split_pass" in info.summary_stats["final_stages"]
        assert list(tmp_path.glob("refine_distances_*.npz"))

        again, _ = self._refine(sequences, headers, start, tmp_path)
        assert {frozenset(m) for m in again.values()} == {frozenset(m) for m in refined.values()}

    def test_mismatch_thresholds_run_and_are_recorded(self, tmp_path):
        from gaphack.cluster_refinement import RefinementConfig, refine_clusters
        sequences, headers = self._load()
        half = len(headers) // 2
        start = {"start_a": headers[:half], "start_b": headers[half:]}

        def run(fallback_cut=False):
            config = RefinementConfig(max_iterations=20, search_method="vsearch", distance_method="affine",
                                      accept="hybrid:3", split_pass=True, placement=True,
                                      distance_cache=tmp_path, fallback_cut=fallback_cut,
                                      fallback_merge=False)
            return refine_clusters(all_clusters=start, sequences=sequences, headers=headers,
                                   min_split=None, max_lump=None, target_percentile=95, config=config,
                                   thresholds=MismatchThresholds(min_split=3, max_lump=12, placement_margin=3))

        refined, info = run()
        recorded = info.summary_stats["thresholds"]
        assert (recorded["min_split_mismatches"], recorded["max_lump_mismatches"],
                recorded["close_mismatches"], recorded["placement_margin_mismatches"]) == (3, 12, 12, 3)
        assert recorded["fallback_cut_mismatches"] is None      # off unless the config asks for it
        assert info.summary_stats["scopes_cut_without_gap"] == 0
        assert info.summary_stats["fast_merge_mismatches"] == 3
        assert sorted(h for m in refined.values() for h in m) == sorted(headers)
        again, _ = run()
        assert {frozenset(m) for m in again.values()} == {frozenset(m) for m in refined.values()}

        with_cut, info = run(fallback_cut=True)
        assert info.summary_stats["thresholds"]["fallback_cut_mismatches"] == 8
        assert info.summary_stats["scopes_cut_without_gap"] >= 0
        assert sorted(h for m in with_cut.values() for h in m) == sorted(headers)

    def test_split_pass_has_its_own_size_limit(self, monkeypatch):
        from gaphack import refine_final
        from gaphack.cluster_refinement import RefinementConfig, refine_clusters
        sequences, headers = self._load()
        half = len(headers) // 2
        start = {"start_a": headers[:half], "start_b": headers[half:]}
        limits = []
        split = refine_final.gap_checked_split

        def recording(*args, max_size, **kwargs):
            limits.append(max_size)
            return split(*args, max_size=max_size, **kwargs)

        monkeypatch.setattr(refine_final, "gap_checked_split", recording)
        for split_max_size in (None, 7):
            config = RefinementConfig(max_full_gaphack_size=250, max_iterations=20, search_method="vsearch",
                                      distance_method="affine", accept="hybrid:3", split_pass=True,
                                      placement=True, split_max_size=split_max_size, fallback_cut=False)
            refined, _ = refine_clusters(all_clusters=start, sequences=sequences, headers=headers,
                                         min_split=0.005, max_lump=0.02, target_percentile=95, config=config)
            assert sorted(h for m in refined.values() for h in m) == sorted(headers)
        assert limits == [250, 7]       # follows the scope limit unless set
        with pytest.raises(ValueError, match="split_max_size"):
            RefinementConfig(split_max_size=0)

    def test_partials_are_set_aside_and_every_sequence_is_kept(self, tmp_path):
        from gaphack.cluster_refinement import RefinementConfig, refine_clusters
        sequences, headers = self._load()
        sequences = list(sequences)
        shortened = headers[:3]
        for i in range(3):
            sequences[i] = sequences[i][len(sequences[i]) // 2:]
        half = len(headers) // 2
        start = {"start_a": headers[:half], "start_b": headers[half:]}
        config = RefinementConfig(close_threshold=0.02, max_iterations=20, search_method="vsearch",
                                  distance_method="affine", accept="hybrid:3", split_pass=True,
                                  placement=True, partial_fraction=0.75, fallback_cut=False)
        refined, info = refine_clusters(all_clusters=start, sequences=sequences, headers=headers,
                                        min_split=0.005, max_lump=0.02, target_percentile=95, config=config)
        assert sorted(h for m in refined.values() for h in m) == sorted(headers)
        recorded = {r["header"] for r in info.partial_placements}   # the file has a few of its own
        assert set(shortened) <= recorded
        assert info.summary_stats["partials"]["set_aside"] == len(recorded)

    def test_names_and_cluster_ids_do_not_change_the_result(self):
        from gaphack.cluster_refinement import RefinementConfig, refine_clusters
        from gaphack.utils import load_sequences_from_fasta
        fasta = Path(__file__).parent / "test_data" / "russula_kat_oly_191.fasta"
        sequences, headers, _ = load_sequences_from_fasta(str(fasta))

        def refine(sequences, headers, start):
            config = RefinementConfig(max_iterations=20, search_method="vsearch", distance_method="affine",
                                      accept="hybrid:3", split_pass=True, placement=True, fallback_cut=False)
            refined, _ = refine_clusters(
                all_clusters=start, sequences=sequences, headers=headers, min_split=None, max_lump=None,
                target_percentile=95, config=config,
                thresholds=MismatchThresholds(min_split=4, max_lump=12, placement_margin=4))
            return refined

        base = refine(sequences, headers, {f"c{i:04d}": [h] for i, h in enumerate(headers)})

        # Same sequences and the same starting partition under new names, new cluster ids and a new order
        rng = random.Random(2)
        renamed = {h: f"q{number:09d}" for h, number in zip(headers, rng.sample(range(10 ** 9), len(headers)))}
        order = list(range(len(headers)))
        rng.shuffle(order)
        start = {f"z{rng.randrange(10 ** 6):06d}_{k}": [renamed[headers[i]]] for k, i in enumerate(order)}
        again = refine([sequences[i] for i in order], [renamed[headers[i]] for i in order], start)
        original = {new: old for old, new in renamed.items()}
        assert ({frozenset(original[h] for h in m) for m in again.values()}
                == {frozenset(m) for m in base.values()})

    def test_input_order_does_not_change_the_result(self, tmp_path):
        sequences, headers = self._load()
        half = len(headers) // 2
        start = {"start_a": headers[:half], "start_b": headers[half:]}
        refined, _ = self._refine(sequences, headers, start, tmp_path)

        rng = random.Random(7)
        order = list(range(len(headers)))
        rng.shuffle(order)
        shuffled_start = {c: rng.sample(m, len(m)) for c, m in reversed(list(start.items()))}
        shuffled, _ = self._refine([sequences[i] for i in order], [headers[i] for i in order],
                                   shuffled_start, tmp_path)
        assert {frozenset(m) for m in shuffled.values()} == {frozenset(m) for m in refined.values()}
