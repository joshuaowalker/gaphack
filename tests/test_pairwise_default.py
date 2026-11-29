"""Every tool takes its distances from pairs aligned on their own, unless asked for SPOA.

One definition of a pair's distance (``refine_distances.score_pair``) serves gaphack-refine's
store, the provider behind target mode and gaphack-blast, and the full matrix of ``gaphack``
and gaphack-analyze. These tests keep the three in step, check what the definition promises
(a distance does not depend on the other sequences or on their order, and needs no external
program), and keep the default itself in step across the commands and the library.

They do not claim that clusters are independent of input order: gaphack still breaks ties
between equally good merges by position in the input.
"""
import argparse
import inspect
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from gaphack import PairwiseDistanceProvider, utils
from gaphack.analyze import calculate_inter_cluster_distances, calculate_intra_cluster_distances
from gaphack.analyze_cli import analyze_single_cluster, main as analyze_main
from gaphack.blast_analysis import BlastAnalyzer
from gaphack.blast_cli import main as blast_main
from gaphack.cli import main as gaphack_main
from gaphack.distance_providers import MSACachedDistanceProvider
from gaphack.refine_cli import main as refine_main
from gaphack.refine_distances import PairwiseDistanceStore
from gaphack.utils import calculate_distance_matrix, load_sequences_from_fasta

RUSSULA_50 = Path(__file__).parent / "test_data" / "russula_diverse_50.fasta"


def same(a, b) -> bool:
    return bool(np.array_equal(a, b, equal_nan=True))


@pytest.fixture(scope="module")
def russula():
    sequences, headers, _ = load_sequences_from_fasta(str(RUSSULA_50))
    return sequences, headers


@pytest.fixture(scope="module")
def russula_matrix(russula):
    sequences, _ = russula
    return calculate_distance_matrix(sequences, show_progress=False)


class TestOneDefinition:
    def test_the_matrix_the_provider_and_the_refine_store_agree(self, russula, russula_matrix):
        sequences, headers = russula
        n = len(sequences)
        provider = PairwiseDistanceProvider(sequences, headers)
        assert same(provider.build_distance_matrix(), russula_matrix)
        store = PairwiseDistanceStore([str(i) for i in range(n)], sequences, in_process=True)
        assert same(store.submatrix(range(n)), russula_matrix)
        assert provider.normalization_length == store.length

    def test_worker_processes_give_the_same_matrix(self, russula, russula_matrix):
        sequences, _ = russula
        assert same(calculate_distance_matrix(sequences, show_progress=False, num_threads=2), russula_matrix)

    def test_a_small_input_is_aligned_in_this_process_whatever_the_threads(self, monkeypatch):
        """Starting workers for a handful of pairs would cost more than aligning them."""
        made = []
        original = PairwiseDistanceStore.__init__

        def remember(self, *args, **kwargs):
            made.append(kwargs.get("in_process"))
            original(self, *args, **kwargs)

        monkeypatch.setattr(PairwiseDistanceStore, "__init__", remember)
        few = ["ACGTACGTACGTACGTACGT", "ACGTACGTACGTACGTACGA", "ACGTACGTACGTACGTAGGA"]
        calculate_distance_matrix(few, show_progress=False, num_threads=None)
        assert made == [True]

    def test_the_matrix_is_symmetric_with_a_zero_diagonal(self, russula_matrix):
        assert same(russula_matrix, russula_matrix.T)
        assert (np.diag(russula_matrix) == 0).all()

    def test_no_sequences_or_one(self):
        assert calculate_distance_matrix([], show_progress=False).shape == (0, 0)
        assert calculate_distance_matrix(["ACGTACGT"], show_progress=False).tolist() == [[0.0]]


class TestWhatADistanceDependsOn:
    def test_not_on_input_order(self, russula, russula_matrix):
        sequences, _ = russula
        order = np.random.default_rng(7).permutation(len(sequences))
        shuffled = calculate_distance_matrix([sequences[i] for i in order], show_progress=False)
        assert same(shuffled, russula_matrix[np.ix_(order, order)])

    def test_not_on_the_other_sequences(self, russula, russula_matrix):
        """Mismatch counts of a pair are the same in any set; only the median length that
        divides them belongs to the set."""
        sequences, headers = russula
        whole = PairwiseDistanceProvider(sequences, headers)
        some = [0, 3, 11, 20, 34, 47]
        part = PairwiseDistanceProvider([sequences[i] for i in some])
        for a in range(len(some)):
            for b in range(a + 1, len(some)):
                in_part, in_whole = part.get_distance_detailed(a, b), whole.get_distance_detailed(some[a], some[b])
                assert in_part.mismatches == in_whole.mismatches
                assert in_part.distance_pairwise == in_whole.distance_pairwise

    def test_spoa_distances_do_depend_on_the_other_sequences(self, russula):
        """What the default replaces: in one alignment of all, a pair's score moves with the set."""
        sequences, headers = russula
        whole = MSACachedDistanceProvider(sequences, headers)
        some = list(range(0, 50, 2))
        part = MSACachedDistanceProvider([sequences[i] for i in some])
        moved = sum(part.get_distance_detailed(a, b).mismatches != whole.get_distance_detailed(some[a], some[b]).mismatches
                    for a in range(len(some)) for b in range(a + 1, len(some)))
        assert moved > 0

    def test_not_on_letter_case_and_identical_sequences_are_zero_apart(self):
        a, b = "ACGTACGTACGTACGTACGTTTGACCA", "ACGTACGTACGTACGTACGATTGACCA"
        provider = PairwiseDistanceProvider([a, b, a.lower(), b])
        assert provider.get_distance(0, 2) == 0.0 and provider.get_distance(1, 3) == 0.0
        assert provider.get_distance(0, 1) == provider.get_distance(2, 3) > 0
        assert provider.get_cache_stats()["cached_distances"] == 1      # one alignment served all


class TestProvider:
    def test_pairs_are_aligned_only_when_asked_for(self, russula):
        sequences, headers = russula
        provider = PairwiseDistanceProvider(sequences, headers)
        assert provider.get_cache_stats()["cached_distances"] == 0
        distances = provider.get_distances_from_sequence(0, {1, 2, 3})
        assert set(distances) == {1, 2, 3}
        assert provider.get_cache_stats()["cached_distances"] <= 3
        provider.ensure_distances_computed({4, 5, 6})
        assert provider.get_cache_stats()["cached_distances"] <= 6

    def test_detailed_results_carry_both_distances(self, russula):
        sequences, headers = russula
        provider = PairwiseDistanceProvider(sequences, headers)
        result = next(r for r in (provider.get_distance_detailed(0, j) for j in range(1, 50)) if r.mismatches)
        assert result.is_valid
        assert result.distance_normalized == result.mismatches / provider.normalization_length
        assert result.distance_pairwise == result.mismatches / result.pairwise_overlap

    def test_no_sequences_is_an_error(self):
        with pytest.raises(ValueError, match="empty"):
            PairwiseDistanceProvider([])

    def test_rows_from_worker_processes_are_the_same_distances(self, russula, russula_matrix):
        """With num_threads the first use of a sequence fetches its whole row from the workers."""
        sequences, headers = russula
        provider = PairwiseDistanceProvider(sequences, headers, num_threads=2)
        try:
            assert provider.get_distances_from_sequence(5, {0, 1}) == {0: russula_matrix[0, 5],
                                                                       1: russula_matrix[1, 5]}
            assert sorted(provider._row_cache) == [0, 1]            # the targets' rows, not the other's
            assert provider.get_distance(0, 7) == russula_matrix[0, 7]
            assert provider.get_distance(9, 0) == russula_matrix[9, 0]
            assert sorted(provider._row_cache) == [0, 1]            # both came from the row of 0
            assert provider.get_distance_detailed(2, 3).distance_normalized == russula_matrix[2, 3]
            assert same(provider.build_distance_matrix(), russula_matrix)
        finally:
            provider.close()

    def test_a_small_set_starts_no_workers_whatever_the_threads(self):
        few = ["ACGTACGTACGTACGTACGT", "ACGTACGTACGTACGTACGA", "ACGTACGTACGTACGTAGGA"]
        provider = PairwiseDistanceProvider(few, num_threads=None)
        assert provider._store is None
        provider.close()


def _run(main, program, *args) -> int:
    with patch("sys.argv", [program, *[str(a) for a in args]]):
        try:
            main()
        except SystemExit as stop:
            return stop.code or 0
    return 0


def _tsv(path: Path) -> dict:
    return dict(line.split("\t") for line in path.read_text().splitlines()[1:])


@pytest.fixture
def no_spoa(monkeypatch):
    """SPOA is not installed, and running it anyway fails the test."""
    def run(*args, **kwargs):
        raise AssertionError("SPOA was run although every pair is aligned on its own by default")

    monkeypatch.setattr(utils, "run_spoa_msa", run)
    monkeypatch.setattr("shutil.which", lambda program: None)


@pytest.fixture
def spoa_calls(monkeypatch):
    """Counts the SPOA alignments made, and makes them."""
    calls = []
    run = utils.run_spoa_msa

    def counted(sequences):
        calls.append(len(sequences))
        return run(sequences)

    monkeypatch.setattr(utils, "run_spoa_msa", counted)
    return calls


class TestCommandsNeedNoSpoa:
    def test_gaphack(self, tmp_path, no_spoa):
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--format", "tsv", "-o", tmp_path / "out.tsv") == 0
        assert len(_tsv(tmp_path / "out.tsv")) == 50

    def test_gaphack_target_mode(self, russula, tmp_path, no_spoa):
        sequences, headers = russula
        (tmp_path / "seed.fasta").write_text(f">{headers[0]}\n{sequences[0]}\n")
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--target", tmp_path / "seed.fasta",
                    "--format", "tsv", "-o", tmp_path / "out.tsv") == 0
        assert _tsv(tmp_path / "out.tsv")[headers[0]] == "cluster_1"

    def test_target_mode_gives_the_same_cluster_with_and_without_workers(self, russula, tmp_path):
        sequences, headers = russula
        (tmp_path / "seed.fasta").write_text(f">{headers[0]}\n{sequences[0]}\n")
        for threads in ("0", "2"):
            assert _run(gaphack_main, "gaphack", RUSSULA_50, "--target", tmp_path / "seed.fasta", "-t", threads,
                        "--format", "tsv", "-o", tmp_path / f"t{threads}.tsv") == 0
        assert (tmp_path / "t0.tsv").read_text() == (tmp_path / "t2.tsv").read_text()

    def test_gaphack_analyze(self, russula, tmp_path, no_spoa):
        sequences, headers = russula
        (tmp_path / "one.fasta").write_text("".join(f">{h}\n{s}\n" for h, s in zip(headers[:8], sequences[:8])))
        (tmp_path / "two.fasta").write_text("".join(f">{h}\n{s}\n" for h, s in zip(headers[8:16], sequences[8:16])))
        assert _run(analyze_main, "gaphack-analyze", tmp_path / "one.fasta", tmp_path / "two.fasta",
                    "--no-plots", "--format", "json", "-o", tmp_path / "out") == 0
        report = json.loads((tmp_path / "out" / "analysis_report.json").read_text())
        assert report["analysis_parameters"]["distance"] == "affine"
        assert report["global_statistics"]["n_inter"] == 64


class TestSpoaOnRequest:
    def test_gaphack(self, tmp_path, spoa_calls):
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--distance", "spoa", "--gap-method", "global",
                    "--format", "tsv", "-o", tmp_path / "out.tsv") == 0
        assert spoa_calls == [50]

    def test_gaphack_target_mode(self, russula, tmp_path, spoa_calls):
        sequences, headers = russula
        (tmp_path / "seed.fasta").write_text(f">{headers[0]}\n{sequences[0]}\n")
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--target", tmp_path / "seed.fasta",
                    "--distance", "spoa", "--format", "tsv", "-o", tmp_path / "out.tsv") == 0
        assert spoa_calls == [50]

    def test_gaphack_blast(self, tmp_path, spoa_calls):
        assert _run(blast_main, "gaphack-blast", RUSSULA_50, "--distance", "spoa", "-q",
                    "-o", tmp_path / "out.json") == 0
        assert spoa_calls == [50]
        assert json.loads((tmp_path / "out.json").read_text())["diagnostics"]["distance_method"] == "spoa"

    def test_gaphack_analyze(self, russula, tmp_path, spoa_calls):
        sequences, headers = russula
        (tmp_path / "one.fasta").write_text("".join(f">{h}\n{s}\n" for h, s in zip(headers[:8], sequences[:8])))
        (tmp_path / "two.fasta").write_text("".join(f">{h}\n{s}\n" for h, s in zip(headers[8:16], sequences[8:16])))
        assert _run(analyze_main, "gaphack-analyze", tmp_path / "one.fasta", tmp_path / "two.fasta",
                    "--no-plots", "--distance", "spoa", "--format", "json", "-o", tmp_path / "out") == 0
        assert spoa_calls == [8, 8, 16]             # each cluster, then all of them together
        report = json.loads((tmp_path / "out" / "analysis_report.json").read_text())
        assert report["analysis_parameters"]["distance"] == "spoa"

    def test_the_library(self, russula, spoa_calls):
        sequences, headers = russula
        calculate_distance_matrix(sequences[:6], show_progress=False, distance_method="spoa")
        calculate_intra_cluster_distances(sequences[:6], distance_method="spoa")
        calculate_inter_cluster_distances([sequences[:3], sequences[3:6]], distance_method="spoa")
        BlastAnalyzer(show_progress=False, distance_method="spoa").analyze(sequences[:6], headers[:6])
        assert spoa_calls == [6, 6, 6, 6]


def _parsed_defaults(main, program, *arguments):
    """The options a command parses when only its required arguments are given."""
    parsed = {}
    parse_args = argparse.ArgumentParser.parse_args

    def parse_and_stop(parser, *args, **kwargs):
        parsed["args"] = parse_args(parser, *args, **kwargs)
        raise SystemExit(0)

    with patch.object(argparse.ArgumentParser, "parse_args", parse_and_stop), \
            patch("sys.argv", [program, *arguments]), pytest.raises(SystemExit):
        main()
    return parsed["args"]


class TestTheDefaultItself:
    """Written in several places; these keep them in step."""

    @pytest.mark.parametrize("main, program, arguments", [
        (gaphack_main, "gaphack", ["input.fasta"]),
        (blast_main, "gaphack-blast", ["input.fasta"]),
        (analyze_main, "gaphack-analyze", ["input.fasta"]),
        (refine_main, "gaphack-refine", ["--input-dir", "in", "--output-dir", "out"]),
    ])
    def test_every_command_defaults_to_pairs_aligned_on_their_own(self, main, program, arguments):
        assert _parsed_defaults(main, program, *arguments).distance == "affine"

    def test_the_library_defaults(self):
        for function in (calculate_distance_matrix, calculate_intra_cluster_distances,
                         calculate_inter_cluster_distances, analyze_single_cluster):
            assert inspect.signature(function).parameters["distance_method"].default == "affine"
        assert inspect.signature(BlastAnalyzer.__init__).parameters["distance_method"].default == "affine"
        assert BlastAnalyzer().distance_method == "affine"

    def test_library_calls_start_no_processes_unless_asked(self):
        """A pool needs a __main__ guard in the caller's script, which a library cannot assume."""
        for function in (calculate_distance_matrix, calculate_intra_cluster_distances,
                         calculate_inter_cluster_distances, analyze_single_cluster):
            assert inspect.signature(function).parameters["num_threads"].default == 0

    def test_an_unknown_method_is_refused(self):
        with pytest.raises(ValueError, match="affine.*spoa"):
            BlastAnalyzer(distance_method="mafft")
        with pytest.raises(ValueError, match="affine.*spoa"):
            calculate_distance_matrix(["ACGT", "ACGA"], distance_method="mafft")

    def test_blast_results_say_how_pairs_were_aligned(self, russula):
        sequences, headers = russula
        result = BlastAnalyzer(show_progress=False).analyze(sequences[:12], headers[:12])
        assert result.distance_method == "affine"
        assert result.to_dict()["diagnostics"]["distance_method"] == "affine"
