"""HistogramGapClustering must return exactly what GapOptimizedClustering returns."""

from pathlib import Path

import numpy as np
import pytest

from gaphack import core, gap_histogram
from gaphack.core import GapCalculator, GapOptimizedClustering, _percentile_from_sorted
from gaphack.gap_histogram import HistogramGapClustering, _DistanceCounts, _percentiles, _SortedCounts

TEST_DATA_DIR = Path(__file__).parent / "test_data"


def mismatch_matrix(rng, n, length, species, spread, apart, missing=0.0):
    """Distances shaped like a refinement scope: whole mismatch counts over one length, in
    ``species`` groups up to ``apart`` mismatches apart and ``spread`` wide. A ``missing``
    share of the pairs cannot be scored."""
    of = rng.integers(0, species, n)
    base = np.triu(rng.integers(0, apart + 1, (species, species)), 1)
    base = base + base.T
    counts = np.triu(base[of][:, of] + rng.integers(0, spread + 1, (n, n)), 1)
    matrix = (counts + counts.T) / length
    if missing:
        gone = np.triu(rng.random((n, n)) < missing, 1)
        matrix[gone | gone.T] = np.nan
    return matrix


def settings(length, min_split, max_lump, **more):
    return dict(min_split=(min_split + 1e-6) / length, max_lump=(max_lump + 1e-6) / length,
                show_progress=False, single_process=True, gap_method="global", **more)


@pytest.fixture
def counted(monkeypatch):
    """Records whether each run was clustered from counts."""
    built = []
    build = _DistanceCounts.build.__func__

    def recording(cls, *args, **kwargs):
        built.append(build(cls, *args, **kwargs))
        return built[-1]

    monkeypatch.setattr(_DistanceCounts, "build", classmethod(recording))
    return built


def both(matrix, length, **kwargs):
    want = GapOptimizedClustering(**kwargs).cluster(matrix.copy(), normalization_length=length)
    got = HistogramGapClustering(**kwargs).cluster(matrix.copy(), normalization_length=length)
    return want, got


class TestSameResult:
    @pytest.mark.parametrize("seed", range(40))
    @pytest.mark.parametrize("n", [2, 3, 6, 13, 27])
    def test_random_scopes(self, seed, n, counted):
        rng = np.random.default_rng(seed * 100 + n)
        length = int(rng.choice([450, 582, 600, 609, 700]))
        matrix = mismatch_matrix(rng, n, length, species=int(rng.integers(1, 6)), spread=int(rng.integers(0, 7)),
                                 apart=int(rng.integers(0, 25)), missing=float(rng.choice([0.0, 0.0, 0.05, 0.3])))
        low, high = sorted(int(x) for x in rng.integers(0, 16, 2))
        epsilon = ["auto", "auto", 0.0, 0.004][int(rng.integers(0, 4))]
        want, got = both(matrix, length, **settings(
            length, low, high, target_percentile=int(rng.choice([95, 95, 90, 100, 75])),
            tie_break_epsilon=epsilon))
        assert counted[-1] is not None
        assert got == want

    @pytest.mark.parametrize("seed", range(3))
    def test_larger_scope(self, seed, counted):
        rng = np.random.default_rng(seed)
        matrix = mismatch_matrix(rng, 70, 609, species=6, spread=5, apart=16, missing=0.02)
        want, got = both(matrix, 609, **settings(609, 4, 12))
        assert counted[-1] is not None
        assert got == want
        assert len(got[2]["gap_history"]) > 5       # the gap phase did real work

    def test_fallback_cut_form(self, counted):
        """min_split = max_lump, as gaphack-refine runs a scope that has no barcode gap."""
        matrix = mismatch_matrix(np.random.default_rng(5), 40, 600, species=2, spread=9, apart=6)
        want, got = both(matrix, 600, **settings(600, 8, 8))
        assert counted[-1] is not None
        assert got == want

    @pytest.mark.parametrize("matrix", [
        np.zeros((2, 2)),
        np.zeros((5, 5)),
        np.array([[0.0, np.nan], [np.nan, 0.0]]),
        np.where(np.eye(4, dtype=bool), 0.0, np.nan),
        np.array([[0.0, 0.01, 0.5], [0.01, 0.0, np.nan], [0.5, np.nan, 0.0]]),
        np.array([[0.00, 0.01, 0.50, 0.51], [0.01, 0.00, 0.52, 0.53],
                  [0.50, 0.52, 0.00, 0.01], [0.51, 0.53, 0.01, 0.00]]),
    ])
    @pytest.mark.parametrize("thresholds", [(0.005, 0.02), (0.0, 1.0), (0.02, 0.02), (0.6, float("inf"))])
    def test_small_and_degenerate(self, matrix, thresholds, counted):
        kwargs = dict(min_split=thresholds[0], max_lump=thresholds[1], show_progress=False,
                      single_process=True, gap_method="global")
        want, got = both(matrix, 600, **kwargs)
        assert counted[-1] is not None
        assert got == want

    def test_real_sequences(self, counted):
        from gaphack.utils import calculate_distance_matrix, load_sequences_from_fasta
        sequences, _, _ = load_sequences_from_fasta(str(TEST_DATA_DIR / "russula_diverse_50.fasta"))
        matrix = calculate_distance_matrix(sequences, show_progress=False)
        length = int(np.median([len(s) for s in sequences]))
        want, got = both(matrix, length, min_split=0.005, max_lump=0.02, show_progress=False,
                         single_process=True, gap_method="global")
        assert counted[-1] is not None
        assert got == want
        assert len(got[0]) > 1

    def test_merge_candidates_match_outside_a_run(self):
        """A caller that drives the merge steps itself gets the parent's behaviour."""
        matrix = mismatch_matrix(np.random.default_rng(1), 12, 600, species=3, spread=3, apart=12)
        clusters = [{i} for i in range(len(matrix))]
        want = GapOptimizedClustering(show_progress=False)._find_next_merge_candidate(clusters, matrix, 95)
        assert HistogramGapClustering(show_progress=False)._find_next_merge_candidate(clusters, matrix, 95) == want


class TestWhenCountsAreNotUsed:
    def test_local_gap(self, counted):
        matrix = mismatch_matrix(np.random.default_rng(2), 20, 600, species=3, spread=3, apart=14)
        kwargs = dict(settings(600, 4, 12), gap_method="local")
        want, got = both(matrix, 600, **kwargs)
        assert not counted
        assert got == want

    @pytest.mark.parametrize("spoil", ["asymmetric", "infinite", "float32", "not square"])
    def test_matrix_the_counts_cannot_describe(self, spoil):
        matrix = mismatch_matrix(np.random.default_rng(3), 12, 600, species=3, spread=3, apart=14)
        if spoil == "asymmetric":
            matrix[0, 1] += 1 / 600
        elif spoil == "infinite":
            matrix[0, 1] = matrix[1, 0] = np.inf
        elif spoil == "float32":
            matrix = matrix.astype(np.float32)
        else:
            matrix = matrix[:, :-1]
        assert _DistanceCounts.build(matrix, 95, 0.02) is None

    def test_asymmetric_matrix_goes_through_the_parent(self, counted):
        matrix = mismatch_matrix(np.random.default_rng(3), 12, 600, species=3, spread=3, apart=14)
        matrix[0, 1] += 1 / 600
        want, got = both(matrix, 600, **settings(600, 4, 12))
        assert counted == [None]
        assert got == want

    def test_too_many_distinct_distances(self, monkeypatch, counted):
        monkeypatch.setattr(gap_histogram, "MAX_DISTINCT_DISTANCES", 3)
        matrix = mismatch_matrix(np.random.default_rng(4), 12, 600, species=3, spread=3, apart=14)
        want, got = both(matrix, 600, **settings(600, 4, 12))
        assert counted == [None]
        assert got == want

    def test_too_few_sequences(self):
        assert _DistanceCounts.build(np.zeros((1, 1)), 95, 0.02) is None


class TestNoWorkerPool:
    def test_counts_start_no_processes(self, monkeypatch):
        def refuse(*args, **kwargs):
            raise AssertionError("a run on counts must not start worker processes")

        monkeypatch.setattr(core, "ProcessPoolExecutor", refuse)
        matrix = mismatch_matrix(np.random.default_rng(6), 15, 600, species=3, spread=3, apart=14)
        kwargs = dict(settings(600, 4, 12), single_process=False)
        clusterer = HistogramGapClustering(**kwargs)
        got = clusterer.cluster(matrix, normalization_length=600)
        assert clusterer.single_process is False        # restored after the run
        kwargs["single_process"] = True
        assert got == GapOptimizedClustering(**kwargs).cluster(matrix, normalization_length=600)


class TestPercentiles:
    @pytest.mark.parametrize("seed", range(20))
    def test_same_floats_as_the_sorted_list_percentiles(self, seed):
        rng = np.random.default_rng(seed)
        values = np.sort(rng.choice(np.arange(60), size=int(rng.integers(1, 30)), replace=False)) / 609
        counts = rng.integers(0, 6, (40, len(values)))
        counts[0] = 0
        cumulative = np.cumsum(counts, axis=1)
        lists = [[float(v) for v, c in zip(values, row) for _ in range(c)] for row in counts]
        for percent in (95, 90, 100, 75, 0):
            upper = _percentiles(values, cumulative, percent / 100.0)
            lower = _percentiles(values, cumulative, 1.0 - percent / 100.0)
            for listed, high, low in zip(lists, upper, lower):
                if not listed:
                    assert np.isnan(high) and np.isnan(low)
                    continue
                assert high == _percentile_from_sorted(listed, percent)
                # The gap's two ends: here the list stands for both kinds of distance
                gap = GapCalculator(percent)._calculate_single_percentile_gap(listed, listed, percent)
                assert high == gap["intra_upper"] and low == gap["inter_lower"]

    def test_sorted_counts_reads_like_the_list(self):
        values = np.array([0.0, 0.5, 2.0])
        listed = [0.0, 0.0, 0.5, 2.0, 2.0, 2.0]
        view = _SortedCounts(values, np.cumsum([2, 1, 3]))
        assert len(view) == len(listed)
        assert [view[k] for k in range(len(listed))] == listed
        assert not _SortedCounts(values, np.cumsum([0, 0, 0]))


class TestRefineScope:
    def test_scope_result_is_the_same_with_and_without_counts(self, monkeypatch):
        from types import SimpleNamespace
        from gaphack import cluster_refinement
        from gaphack.refine_thresholds import ResolvedThresholds
        from gaphack.refinement_types import ClusterIDGenerator

        def scope(matrix):
            store = SimpleNamespace(scope_provider=lambda headers: SimpleNamespace(
                build_distance_matrix=lambda: matrix.copy(), normalization_length=600))
            thresholds = ResolvedThresholds(600, 4, 12, 12, 4, fallback_cut=8)
            return cluster_refinement.apply_full_gaphack_to_scope_with_metadata(
                [""] * len(matrix), [str(i) for i in range(len(matrix))], gap_method="global",
                cluster_id_generator=ClusterIDGenerator(stage_name="refined", refinement_count=0),
                distance_store=store, thresholds=thresholds)

        cut = 0
        for seed in range(12):
            rng = np.random.default_rng(seed)
            matrix = mismatch_matrix(rng, 35, 600, species=int(rng.integers(1, 5)), spread=int(rng.integers(2, 10)),
                                     apart=int(rng.integers(3, 20)))
            got = scope(matrix)
            with monkeypatch.context() as patch:
                patch.setattr(cluster_refinement, "HistogramGapClustering", GapOptimizedClustering)
                want = scope(matrix)
            assert got == want
            cut += got[1]["fallback_cut"]
        assert 0 < cut < 12         # both kinds of scope were covered


class TestGaphackCommandLine:
    def test_global_gap_output_is_unchanged(self, tmp_path, monkeypatch, counted):
        """gaphack --gap-method global clusters from counts and writes what it wrote before."""
        from gaphack import cli
        fasta = TEST_DATA_DIR / "russula_diverse_50.fasta"

        def run(name):
            out = tmp_path / name
            monkeypatch.setattr("sys.argv", ["gaphack", str(fasta), "--gap-method", "global", "--format", "tsv",
                                             "--threads", "0", "-o", str(out)])
            cli.main()
            return out.read_text()

        now = run("counts")
        assert counted and counted[-1] is not None
        with monkeypatch.context() as patch:
            patch.setattr(cli, "HistogramGapClustering", GapOptimizedClustering)
            before = run("lists")
        assert now == before and len(now.splitlines()) > 50
