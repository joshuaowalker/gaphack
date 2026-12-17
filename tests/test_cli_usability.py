"""Small things the commands should get right for the person typing them.

Output folders that do not exist yet, a percentile in target mode, thresholds that contradict
each other, a missing external program, a distance matrix, and options one command had and
another lacked: each used to end in a late failure, a refusal, a misleading message or an
answer that was not one.
"""
import json
import logging
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from Bio import SeqIO

from gaphack import utils
from gaphack.analyze import (calculate_cluster_distances, calculate_inter_cluster_distances,
                             calculate_intra_cluster_distances, format_analysis_report)
from gaphack.analyze_cli import analyze_single_cluster, main as analyze_main
from gaphack.blast_analysis import BlastAnalyzer
from gaphack.blast_cli import main as blast_main
from gaphack.cli import main as gaphack_main
from gaphack.core import GapOptimizedClustering
from gaphack.refine_cli import main as refine_main, missing_programs
from gaphack.refine_distances import MissingProgramError, WITHOUT_VSEARCH
from gaphack.refine_thresholds import MismatchThresholds, ThresholdError
from gaphack.target_clustering import TargetModeClustering

RUSSULA_50 = Path(__file__).parent / "test_data" / "russula_diverse_50.fasta"


def _run(main, program, *args) -> int:
    with patch("sys.argv", [program, *[str(a) for a in args]]):
        try:
            main()
        except SystemExit as stop:
            return stop.code or 0
    return 0


class TestGaphackOutput:
    def test_a_missing_output_folder_is_created(self, tmp_path):
        base = tmp_path / "not" / "there" / "yet" / "run"
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--gap-method", "global", "-o", base) == 0
        written = sorted(p.name for p in base.parent.iterdir())
        assert written and all(name.startswith("run.") for name in written)

    def test_a_trailing_slash_means_a_folder(self, tmp_path):
        folder = tmp_path / "clusters"
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--gap-method", "global", "-o", f"{folder}/") == 0
        written = sorted(p.name for p in folder.iterdir())
        assert written and all(name.startswith("russula_diverse_50.") for name in written)
        records = [r.id for p in folder.glob("*.fasta") for r in SeqIO.parse(p, "fasta")]
        assert len(records) == 50

    def test_a_trailing_slash_with_a_table_format(self, tmp_path):
        folder = tmp_path / "tables"
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--gap-method", "global", "--format", "tsv",
                    "-o", f"{folder}/") == 0
        assert [p.name for p in folder.iterdir()] == ["russula_diverse_50.tsv"]


class TestTargetPercentile:
    def _seed(self, tmp_path) -> Path:
        first = next(SeqIO.parse(RUSSULA_50, "fasta"))
        seed = tmp_path / "seed.fasta"
        seed.write_text(f">{first.id}\n{first.seq}\n")
        return seed

    def test_target_mode_takes_a_percentile_with_the_default_gap_method(self, tmp_path):
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--target", self._seed(tmp_path),
                    "--target-percentile", "100", "--format", "tsv", "-o", tmp_path / "target.tsv") == 0
        assert (tmp_path / "target.tsv").exists()

    def test_full_clustering_with_the_local_gap_still_refuses_one(self, tmp_path, caplog):
        with caplog.at_level(logging.ERROR):
            assert _run(gaphack_main, "gaphack", RUSSULA_50, "--target-percentile", "90",
                        "-o", tmp_path / "run") == 1
        assert "--gap-method global or --target" in caplog.text


class TestLoneSeed:
    """A seed that a barcode gap sets apart from everything else is the target cluster on its own,
    and is written as cluster 1 (before 0.8.1 it went into the unclustered file with the rest)."""

    def _page(self, tmp_path):
        import random
        rng = random.Random(7)
        alphabet = "ACGT"
        base = [rng.choice(alphabet) for _ in range(600)]
        def mutate(seq, positions):
            seq = list(seq)
            for pos in positions:
                seq[pos] = next(b for b in alphabet if b not in (seq[pos], seq[pos - 1], seq[pos + 1]))
            return seq
        # A tight group of five 10 mismatches from the seed (within max-lump 12), nothing else
        group_base = mutate(base, range(30, 580, 55))
        records = [("seed", base)] + [(f"hit{i}", mutate(group_base, [100 + 7 * i]) if i else group_base)
                                      for i in range(5)]
        fasta = tmp_path / "page.fasta"
        fasta.write_text("".join(f">{name}\n{''.join(seq)}\n" for name, seq in records))
        seed = tmp_path / "seed.fasta"
        seed.write_text(f">seed\n{''.join(base)}\n")
        return fasta, seed

    def test_the_lone_seed_is_cluster_1(self, tmp_path, caplog):
        fasta, seed = self._page(tmp_path)
        with caplog.at_level(logging.INFO):
            assert _run(gaphack_main, "gaphack", fasta, "--target", seed, "-o", tmp_path / "out") == 0
        assert [r.id for r in SeqIO.parse(tmp_path / "out.cluster_001.fasta", "fasta")] == ["seed"]
        assert sorted(r.id for r in SeqIO.parse(tmp_path / "out.unclustereds.fasta", "fasta")) == \
            [f"hit{i}" for i in range(5)]
        assert "Target cluster: 1 sequence (the seed on its own); 5 outside it" in caplog.text
        assert _run(gaphack_main, "gaphack", fasta, "--target", seed, "--format", "tsv",
                    "-o", tmp_path / "out.tsv") == 0
        rows = dict(line.rstrip("\n").split("\t") for line in list(open(tmp_path / "out.tsv"))[1:])
        assert rows["seed"] == "cluster_1" and {rows[f"hit{i}"] for i in range(5)} == {"unclustered"}


class TestContradictoryThresholds:
    def test_lowering_only_max_lump_names_the_default(self, tmp_path, caplog):
        with caplog.at_level(logging.ERROR):
            assert _run(gaphack_main, "gaphack", RUSSULA_50, "--max-lump", "0.01", "-o", tmp_path / "run") == 1
        assert "--min-split (0.01)" in caplog.text and "default --min-split is 0.01" in caplog.text

    def test_blast_analyzer_names_the_default(self):
        with pytest.raises(ValueError, match="default min_split is 0.01"):
            BlastAnalyzer(max_lump=0.01)
        assert BlastAnalyzer(min_split=0.005, max_lump=0.01).max_lump == 0.01

    @pytest.mark.parametrize("cls", [GapOptimizedClustering, TargetModeClustering])
    def test_the_classes_warn_when_min_split_is_above_max_lump(self, cls, caplog):
        with caplog.at_level(logging.WARNING):
            cls(max_lump=0.008)
        assert "above max_lump" in caplog.text

    @pytest.mark.parametrize("cls", [GapOptimizedClustering, TargetModeClustering])
    def test_equal_thresholds_are_a_plain_cut_and_need_no_warning(self, cls, caplog):
        with caplog.at_level(logging.WARNING):
            cls(min_split=0.012, max_lump=0.012)
            cls()
        assert "above max_lump" not in caplog.text

    def test_refine_threshold_errors_are_still_value_errors(self):
        with pytest.raises(ValueError) as raised:
            MismatchThresholds(min_split=14, max_lump=12).for_length(600)
        assert isinstance(raised.value, ThresholdError)


class TestMissingPrograms:
    def test_spoa_not_installed_is_said_plainly(self, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda program: None)
        assert "not found on the PATH" in utils.spoa_failure_reasons()
        monkeypatch.setattr("shutil.which", lambda program: f"/usr/bin/{program}")
        assert "divergent" in utils.spoa_failure_reasons()

    class _Options:
        search_method, distance, set_aside_partials = "vsearch", "affine", None

        def __init__(self, **changes):
            self.__dict__.update(changes)

    def _installed(self, monkeypatch, *programs):
        monkeypatch.setattr("gaphack.refine_cli.shutil.which",
                            lambda program: f"/usr/bin/{program}" if program in programs else None)

    def test_nothing_is_missing_when_everything_is_installed(self, monkeypatch):
        self._installed(monkeypatch, "vsearch", "spoa", "blastn", "makeblastdb")
        for options in (self._Options(), self._Options(search_method="blast"), self._Options(distance="spoa")):
            assert missing_programs(options) is None

    def test_the_defaults_need_vsearch(self, monkeypatch):
        self._installed(monkeypatch, "spoa", "blastn", "makeblastdb")
        assert missing_programs(self._Options()) == WITHOUT_VSEARCH
        assert missing_programs(self._Options(search_method="blast", set_aside_partials=0.75)) == WITHOUT_VSEARCH

    def test_the_advice_given_without_vsearch_does_not_need_it(self, monkeypatch):
        """The combination the message recommends must itself pass this check."""
        self._installed(monkeypatch, "spoa", "blastn", "makeblastdb")
        advised = self._Options(search_method="blast", distance="spoa")
        assert "--search-method blast" in WITHOUT_VSEARCH and "--distance spoa" in WITHOUT_VSEARCH
        assert missing_programs(advised) is None

    def test_blast_and_spoa_are_asked_for_when_chosen(self, monkeypatch):
        self._installed(monkeypatch, "vsearch")
        assert "BLAST+" in missing_programs(self._Options(search_method="blast"))
        assert "SPOA" in missing_programs(self._Options(distance="spoa"))

    def test_missing_program_error_is_a_runtime_error(self):
        assert issubclass(MissingProgramError, RuntimeError)


class TestRefineInputErrors:
    @pytest.mark.parametrize("make", ["absent", "empty"])
    def test_a_bad_input_folder_is_reported_without_a_traceback(self, tmp_path, caplog, make):
        folder = tmp_path / "input"
        if make == "empty":
            folder.mkdir()
        with caplog.at_level(logging.ERROR):
            assert _run(refine_main, "gaphack-refine", "--input-dir", folder,
                        "--output-dir", tmp_path / "out") == 1
        errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert errors and all(r.exc_info is None for r in errors)
        assert str(folder) in caplog.text


@pytest.fixture(scope="module")
def russula_50_matrix(tmp_path_factory):
    """The SPOA distance matrix of the 50-sequence file as CSV, and its first record as a seed."""
    folder = tmp_path_factory.mktemp("matrix")
    sequences, headers, _ = utils.load_sequences_from_fasta(str(RUSSULA_50))
    matrix = utils.calculate_distance_matrix(sequences, show_progress=False)
    np.savetxt(folder / "matrix.csv", matrix, delimiter=",")
    (folder / "seed.fasta").write_text(f">{headers[0]}\n{sequences[0]}\n")
    return folder / "matrix.csv", folder / "seed.fasta", headers, matrix


def _tsv(path: Path) -> dict:
    rows = [line.split("\t") for line in path.read_text().splitlines()[1:]]
    return {name: cluster for name, cluster in rows}


class TestDistanceMatrix:
    """--distance-matrix replaces the alignment, not the sequences: they are still read, for
    the names, for FASTA output and to find the targets."""

    def test_fasta_output_is_written(self, russula_50_matrix, tmp_path):
        """The default format used to fail after clustering: "Sequences are required"."""
        matrix, _, headers, _ = russula_50_matrix
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--distance-matrix", matrix,
                    "--gap-method", "global", "-o", tmp_path / "run") == 0
        records = [r.id for p in tmp_path.glob("run.*.fasta") for r in SeqIO.parse(p, "fasta")]
        assert sorted(records) == sorted(headers)

    def test_rows_carry_the_names_and_the_result_of_a_run_without_a_matrix(self, russula_50_matrix, tmp_path):
        matrix, _, headers, _ = russula_50_matrix
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--distance-matrix", matrix,
                    "--gap-method", "global", "--format", "tsv", "-o", tmp_path / "matrix.tsv") == 0
        assert _run(gaphack_main, "gaphack", RUSSULA_50,
                    "--gap-method", "global", "--format", "tsv", "-o", tmp_path / "plain.tsv") == 0
        assert set(_tsv(tmp_path / "matrix.tsv")) == set(headers)
        assert _tsv(tmp_path / "matrix.tsv") == _tsv(tmp_path / "plain.tsv")

    def test_target_mode_runs_on_a_matrix(self, russula_50_matrix, tmp_path):
        """It used to stop on a variable that was never set."""
        matrix, seed, headers, _ = russula_50_matrix
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--distance-matrix", matrix, "--target", seed,
                    "--format", "tsv", "-o", tmp_path / "matrix.tsv") == 0
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--target", seed,
                    "--format", "tsv", "-o", tmp_path / "plain.tsv") == 0
        with_matrix = _tsv(tmp_path / "matrix.tsv")
        assert with_matrix[headers[0]] == "cluster_1"
        assert with_matrix == _tsv(tmp_path / "plain.tsv")

    @pytest.mark.parametrize("shape, said", [((40, 40), "40 rows and the input has 50 sequences"),
                                             ((40, 50), "not square")])
    def test_a_matrix_that_does_not_fit_the_input_is_refused(self, russula_50_matrix, tmp_path, caplog,
                                                             shape, said):
        _, _, _, matrix = russula_50_matrix
        np.savetxt(tmp_path / "wrong.csv", matrix[:shape[0], :shape[1]], delimiter=",")
        with caplog.at_level(logging.ERROR):
            assert _run(gaphack_main, "gaphack", RUSSULA_50, "--distance-matrix", tmp_path / "wrong.csv",
                        "--format", "tsv", "-o", tmp_path / "out.tsv") == 1
        assert said in caplog.text
        assert not (tmp_path / "out.tsv").exists()

    def test_orientation_is_left_out_with_a_matrix(self, russula_50_matrix, tmp_path, caplog, monkeypatch):
        """Orienting can drop sequences, and the rows of the matrix would no longer be theirs."""
        matrix, _, headers, _ = russula_50_matrix

        def must_not_run(*args, **kwargs):
            raise AssertionError("sequences were oriented although a distance matrix was given")

        monkeypatch.setattr("gaphack.cli.orient_sequences", must_not_run)
        with caplog.at_level(logging.WARNING):
            assert _run(gaphack_main, "gaphack", RUSSULA_50, "--distance-matrix", matrix, "--organism", "F",
                        "--gap-method", "global", "--format", "tsv", "-o", tmp_path / "out.tsv") == 0
        assert "--organism is ignored with --distance-matrix" in caplog.text
        assert set(_tsv(tmp_path / "out.tsv")) == set(headers)


class TestBlastNeedsSpoa:
    """Only --distance spoa needs SPOA; the default aligns each pair itself."""

    def test_with_distance_spoa_the_command_stops_when_spoa_is_not_installed(self, tmp_path, caplog, capsys,
                                                                             monkeypatch):
        """It used to exit 0 with a result: the query alone in its cluster, the reason in a warning."""
        monkeypatch.setattr("gaphack.blast_cli.shutil.which", lambda program: None)
        with caplog.at_level(logging.ERROR):
            assert _run(blast_main, "gaphack-blast", RUSSULA_50, "--distance", "spoa",
                        "-o", tmp_path / "result.json") == 1
        assert "needs SPOA" in caplog.text and "not found on the PATH" in caplog.text
        assert not (tmp_path / "result.json").exists()
        assert capsys.readouterr().out == ""

    def test_the_default_runs_without_spoa(self, tmp_path, monkeypatch):
        def no_spoa(*args, **kwargs):
            raise AssertionError("SPOA was run although every pair is aligned on its own by default")

        monkeypatch.setattr("gaphack.blast_cli.shutil.which", lambda program: None)
        monkeypatch.setattr(utils, "run_spoa_msa", no_spoa)
        assert _run(blast_main, "gaphack-blast", RUSSULA_50, "-q", "-o", tmp_path / "result.json") == 0
        result = json.loads((tmp_path / "result.json").read_text())
        assert result["summary"]["query_cluster_size"] > 1
        assert result["diagnostics"]["distance_method"] == "affine"
        assert result["diagnostics"]["warnings"] == []

    def test_the_library_still_returns_its_result_with_a_warning(self, monkeypatch):
        """Callers of BlastAnalyzer read the warnings of a result; that contract is unchanged."""
        monkeypatch.setattr(utils, "run_spoa_msa", lambda sequences: None)
        analyzer = BlastAnalyzer(show_progress=False, distance_method="spoa")
        result = analyzer.analyze(["ACGTACGTACGTACGT", "ACGTACGTACGTACGA"], ["q", "h"])
        assert result.query_cluster_size == 1
        assert "MSA alignment failed" in result.warnings[0]


# Two records that differ by one base of a three-base homopolymer, and nothing else
_LEFT, _RIGHT = "ACGTCGTAGCTAGCTAGGCTAGCATCGATCG", "CTGACTGATCGATCGTAGCTAGCTAGCATG"
SHORT_RUN = [_LEFT + "AAA" + _RIGHT, _LEFT + "AAAA" + _RIGHT]


def _reverse_complement(sequence: str) -> str:
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


class TestAnalyzeOptions:
    """gaphack-analyze takes the homopolymer setting and the orientation of the other commands."""

    def test_distances_follow_the_homopolymer_setting(self):
        assert calculate_intra_cluster_distances(SHORT_RUN)[0] > 0                       # default 6
        assert calculate_intra_cluster_distances(SHORT_RUN, hp_normalize_min_length=6)[0] > 0
        assert calculate_intra_cluster_distances(SHORT_RUN, hp_normalize_min_length=1)[0] == 0
        between = [[SHORT_RUN[0]], [SHORT_RUN[1]]]
        assert calculate_inter_cluster_distances(between)[0] > 0
        assert calculate_inter_cluster_distances(between, hp_normalize_min_length=1)[0] == 0

    def _clusters(self, folder: Path):
        folder.mkdir()
        (folder / "one.fasta").write_text(f">a1\n{SHORT_RUN[0]}\n>a2\n{SHORT_RUN[1]}\n")
        (folder / "two.fasta").write_text(f">b1\n{SHORT_RUN[0][::-1]}\n>b2\n{SHORT_RUN[1][::-1]}\n")
        return folder / "one.fasta", folder / "two.fasta"

    @pytest.mark.parametrize("setting, widest", [(None, "positive"), ("6", "positive"), ("1", "zero")])
    def test_the_command_passes_the_homopolymer_setting_on(self, tmp_path, setting, widest):
        one, two = self._clusters(tmp_path / "in")
        options = [] if setting is None else ["--hp-normalize-min-length", setting]
        assert _run(analyze_main, "gaphack-analyze", one, two, "--no-plots", "--format", "json",
                    "-o", tmp_path / "out", *options) == 0
        report = json.loads((tmp_path / "out" / "analysis_report.json").read_text())
        assert report["analysis_parameters"]["hp_normalize_min_length"] == int(setting or 6)
        assert report["analysis_parameters"]["organism"] is None
        p100 = report["individual_clusters"][0]["percentiles"]["P100"]
        assert (p100 > 0) if widest == "positive" else (p100 == 0)
        assert "n_discarded" not in report["individual_clusters"][0]

    def _fake_orientation(self, monkeypatch):
        """Stands in for pyitsx: turns the records named *_rc, and drops those named *_chimera."""
        calls = []

        def orient(sequences, headers, organism="F"):
            calls.append(organism)
            kept = [(s, h) for s, h in zip(sequences, headers) if not h.endswith("_chimera")]
            warnings = [f"Chimeric sequence discarded: {h}" for h in headers if h.endswith("_chimera")]
            return ([_reverse_complement(s) if h.endswith("_rc") else s for s, h in kept],
                    [h for _, h in kept], warnings)

        monkeypatch.setattr("gaphack.analyze_cli.orient_sequences", orient)
        return calls

    def test_orientation_turns_and_leaves_out_before_the_distances(self, tmp_path, monkeypatch, caplog):
        calls = self._fake_orientation(monkeypatch)
        cluster = tmp_path / "mixed.fasta"
        cluster.write_text(f">a1\n{SHORT_RUN[0]}\n>a2_rc\n{_reverse_complement(SHORT_RUN[0])}\n"
                           f">a3_chimera\n{SHORT_RUN[1]}\n")
        with caplog.at_level(logging.WARNING):
            result = analyze_single_cluster(cluster, organism="F")
        assert calls == ["F"]
        assert result["headers"] == ["a1", "a2_rc"] and result["n_sequences"] == 2
        assert result["n_discarded"] == 1
        assert result["distances"].tolist() == [0.0]            # the turned record equals the first
        assert "mixed.fasta: Chimeric sequence discarded: a3_chimera" in caplog.text

    def test_without_the_option_nothing_is_oriented(self, tmp_path, monkeypatch):
        calls = self._fake_orientation(monkeypatch)
        one, _ = self._clusters(tmp_path / "in")
        result = analyze_single_cluster(one)
        assert calls == [] and "n_discarded" not in result and result["n_sequences"] == 2

    def test_the_command_passes_the_organism_on_and_reports_what_was_left_out(self, tmp_path, monkeypatch):
        calls = self._fake_orientation(monkeypatch)
        one, two = self._clusters(tmp_path / "in")
        with open(one, "a") as f:
            f.write(f">a3_chimera\n{SHORT_RUN[1]}\n")
        assert _run(analyze_main, "gaphack-analyze", one, two, "--no-plots", "--format", "json",
                    "--organism", "F", "-o", tmp_path / "json") == 0
        report = json.loads((tmp_path / "json" / "analysis_report.json").read_text())
        assert calls == ["F", "F"]
        assert report["analysis_parameters"]["organism"] == "F"
        assert [c["n_sequences"] for c in report["individual_clusters"]] == [2, 2]
        assert [c["n_discarded"] for c in report["individual_clusters"]] == [1, 0]
        assert report["global_statistics"]["total_sequences"] == 4

    def test_the_text_report_says_what_orientation_left_out(self):
        cluster = {"filename": "one.fasta", "n_sequences": 2, "n_distances": 1,
                   "percentiles": {"P50": 0.0}}
        totals = {"total_sequences": 2, "n_intra": 1, "n_inter": 0}
        assert "Left out by orientation" not in format_analysis_report([cluster], totals, {})
        assert "Left out by orientation" not in format_analysis_report([dict(cluster, n_discarded=0)], totals, {})
        assert "  Left out by orientation: 3" in format_analysis_report([dict(cluster, n_discarded=3)], totals, {})


class TestAnalyzeOneScale:
    """Every distance of a report is divided by one length, the median of all the sequences.

    Each cluster used to be divided by its own median and the distances between clusters by
    the median of all, and the gap subtracted one from the other.
    """
    # A cluster of short sequences and one of sequences twice as long, unrelated to the first
    SHORT = [_LEFT + "AAA" + _RIGHT, _LEFT + "AAAA" + _RIGHT, _LEFT + "AATA" + _RIGHT]
    LONG = [("GATTACACCGGTTAACC" * 8) + tail for tail in ("ACGT", "ACGA", "AGGA")]

    @pytest.mark.parametrize("method", ["affine", "spoa"])
    def test_within_cluster_distances_use_the_length_of_the_whole_set(self, method):
        within, between, length = calculate_cluster_distances([self.SHORT, self.LONG], distance_method=method)
        assert length == int(np.median([len(s) for s in self.SHORT + self.LONG]))
        assert len(within) == 2 and len(within[0]) == 3 and len(within[1]) == 3 and len(between) == 9
        for sequences, on_one_scale in zip((self.SHORT, self.LONG), within):
            own_length = int(np.median([len(s) for s in sequences]))
            assert own_length != length
            alone = calculate_intra_cluster_distances(sequences, distance_method=method)
            # the same mismatches, divided by the length of all instead of the cluster's own
            assert np.allclose(on_one_scale * length, alone * own_length, rtol=0, atol=1e-9)
            assert not np.allclose(on_one_scale, alone)

    def test_the_default_aligns_each_pair_once_and_slices(self):
        sequences = self.SHORT + self.LONG
        within, between, _ = calculate_cluster_distances([self.SHORT, self.LONG])
        matrix = utils.calculate_distance_matrix(sequences, show_progress=False)
        assert within[0].tolist() == [matrix[0, 1], matrix[0, 2], matrix[1, 2]]
        assert within[1].tolist() == [matrix[3, 4], matrix[3, 5], matrix[4, 5]]
        assert np.array_equal(between, matrix[:3, 3:].ravel(), equal_nan=True)

    def test_empty_and_single_clusters(self):
        within, between, length = calculate_cluster_distances([[], [self.SHORT[0]], self.SHORT[:2]])
        assert [len(w) for w in within] == [0, 0, 1] and len(between) == 2 and length > 0
        assert calculate_cluster_distances([]) == ([], pytest.approx(np.array([])), 0)

    def test_a_length_can_be_given_to_the_matrix(self):
        own = utils.calculate_distance_matrix(self.SHORT, show_progress=False)
        other = utils.calculate_distance_matrix(self.SHORT, show_progress=False, normalization_length=100)
        length = int(np.median([len(s) for s in self.SHORT]))
        assert np.allclose(own * length, other * 100, rtol=0, atol=1e-9) and not np.allclose(own, other)

    def test_the_report_says_which_length(self, tmp_path):
        (tmp_path / "short.fasta").write_text("".join(f">s{i}\n{s}\n" for i, s in enumerate(self.SHORT)))
        (tmp_path / "long.fasta").write_text("".join(f">l{i}\n{s}\n" for i, s in enumerate(self.LONG)))
        length = int(np.median([len(s) for s in self.SHORT + self.LONG]))
        for format_name in ("json", "text"):
            assert _run(analyze_main, "gaphack-analyze", tmp_path / "long.fasta", tmp_path / "short.fasta",
                        "--no-plots", "--format", format_name, "-o", tmp_path / format_name) == 0
        report = json.loads((tmp_path / "json" / "analysis_report.json").read_text())
        assert report["global_statistics"]["normalization_length"] == length
        assert f"mismatches divided by {length} bp" in (tmp_path / "text" / "analysis_report.txt").read_text()
        # the widest pair of the short cluster: 1 mismatch (AAA v AATA is a mismatch and a gap: 2)
        short = next(c for c in report["individual_clusters"] if c["filename"] == "short.fasta")
        assert short["percentiles"]["P100"] == pytest.approx(round(short["percentiles"]["P100"] * length) / length)


RUSSULA_100 = Path(__file__).parent / "test_data" / "russula_diverse_100.fasta"


class TestRefineOptions:
    """gaphack-refine takes the options the other commands take: threads, -v, -o, and a way to
    turn the progress bars off."""

    def _parsed(self, *arguments):
        import argparse
        parsed = {}
        parse_args = argparse.ArgumentParser.parse_args

        def parse_and_stop(parser, *args, **kwargs):
            parsed["args"] = parse_args(parser, *args, **kwargs)
            raise SystemExit(0)

        with patch.object(argparse.ArgumentParser, "parse_args", parse_and_stop), \
                patch("sys.argv", ["gaphack-refine", *arguments]), pytest.raises(SystemExit):
            refine_main()
        return parsed["args"]

    def test_short_forms_and_defaults(self):
        args = self._parsed("-i", "in", "-o", "out")
        assert (str(args.input_dir), str(args.output_dir)) == ("in", "out")
        assert args.threads is None and args.no_progress is False and args.verbose is False
        args = self._parsed("--input-dir", "in", "--output-dir", "out", "-t", "4", "-v", "--no-progress")
        assert args.threads == 4 and args.verbose and args.no_progress
        assert self._parsed("-i", "in", "-o", "out", "--show-progress").no_progress is False   # still accepted

    def test_the_worker_limit_reaches_every_stage(self):
        from gaphack.cluster_refinement import RefinementConfig
        assert RefinementConfig().num_threads is None
        assert RefinementConfig(num_threads=3).num_threads == 3
        with pytest.raises(ValueError, match="num_threads"):
            RefinementConfig(num_threads=-1)

    def test_the_cluster_graph_keeps_within_the_limit(self):
        from gaphack.cluster_graph import ClusterGraph
        graph = ClusterGraph.__new__(ClusterGraph)
        graph.num_threads = None
        assert graph._pool_size(1000) >= 1
        for limit, expected in ((0, 1), (1, 1), (3, 3)):
            graph.num_threads = limit
            assert graph._pool_size(1000) == expected and graph._pool_size(2) == min(expected, 2)

    @pytest.mark.skipif(__import__("shutil").which("vsearch") is None, reason="vsearch not installed")
    def test_near_lists_built_in_this_process_are_the_same(self, tmp_path):
        from gaphack.refine_distances import build_distance_store
        sequences, headers, _ = utils.load_sequences_from_fasta(str(RUSSULA_50))
        pooled = build_distance_store(headers, sequences, radius=0.03, workers=2)
        here = build_distance_store(headers, sequences, radius=0.03, in_process=True)
        try:
            assert here._pool is None                       # nothing was started
            for i in range(len(headers)):
                assert sorted(here.near[i].tolist()) == sorted(pooled.near[i].tolist())
            assert np.array_equal(here.submatrix(range(20)), pooled.submatrix(range(20)), equal_nan=True)
        finally:
            pooled.close()
            here.close()


@pytest.mark.integration
@pytest.mark.skipif(__import__("shutil").which("vsearch") is None, reason="vsearch not installed")
class TestRefineResultDoesNotDependOnThreads:
    def test_one_process_two_workers_and_every_core_agree(self, tmp_path):
        records = list(SeqIO.parse(RUSSULA_100, "fasta"))
        source = tmp_path / "in"
        source.mkdir()
        for i, record in enumerate(records):
            (source / f"s_{i:03d}.fasta").write_text(f">{record.id}\n{record.seq}\n")
        partitions = []
        for label, options in (("all", []), ("two", ["-t", "2"]), ("none", ["--threads", "0", "--no-progress"])):
            assert _run(refine_main, "gaphack-refine", "-i", source, "-o", tmp_path / label, "--no-timestamp",
                        "--checkpoint-frequency", "0", "--log-level", "ERROR", *options) == 0
            partitions.append({frozenset(r.id for r in SeqIO.parse(f, "fasta"))
                               for f in (tmp_path / label).glob("*.fasta")})
        assert partitions[0] == partitions[1] == partitions[2]
        assert sum(len(group) for group in partitions[0]) == len(records)


@pytest.mark.integration
@pytest.mark.skipif(__import__("shutil").which("vsearch") is None, reason="vsearch not installed")
class TestRefineLibraryFollowsTheCommand:
    def test_the_library_call_with_nothing_set_gives_the_commands_clusters(self, tmp_path):
        """refine_clusters and RefinementConfig default to what gaphack-refine does by default."""
        from gaphack.cluster_refinement import refine_clusters
        records = list(SeqIO.parse(RUSSULA_100, "fasta"))
        source = tmp_path / "in"
        source.mkdir()
        clusters = {}
        for i, record in enumerate(records):
            (source / f"s_{i:03d}.fasta").write_text(f">{record.id}\n{record.seq}\n")
            clusters[f"s_{i:03d}"] = [record.id]
        assert _run(refine_main, "gaphack-refine", "-i", source, "-o", tmp_path / "out", "--no-timestamp",
                    "--checkpoint-frequency", "0", "--log-level", "ERROR") == 0
        from_command = {frozenset(r.id for r in SeqIO.parse(f, "fasta")) for f in (tmp_path / "out").glob("*.fasta")}

        refined, info = refine_clusters(clusters, [str(r.seq) for r in records], [r.id for r in records])
        assert {frozenset(members) for members in refined.values()} == from_command
        assert info.summary_stats["thresholds"]["min_split_mismatches"] == 5
        assert info.summary_stats["thresholds"]["fallback_cut_mismatches"] == 8

    def test_fractions_with_the_default_configuration_say_what_to_do(self):
        from gaphack.cluster_refinement import refine_clusters
        with pytest.raises(ValueError, match="previous_algorithm"):
            refine_clusters({"a": ["s"], "b": ["t"]}, ["ACGT" * 150, "ACGA" * 150], ["s", "t"], 0.005, 0.02)


class TestPresumedWidthOption:
    """--presumed-width-mismatches overrides the default width in all three commands."""

    def test_blast_reports_the_default_and_takes_a_value(self, tmp_path):
        for given, expected in ((None, 3.0), ("1.5", 1.5)):
            args = ["-q", "-o", tmp_path / "result.json"] + ([] if given is None else ["--presumed-width-mismatches", given])
            assert _run(blast_main, "gaphack-blast", RUSSULA_50, *args) == 0
            diagnostics = json.loads((tmp_path / "result.json").read_text())["diagnostics"]
            assert diagnostics["presumed_width_mismatches"] == expected
            assert diagnostics["presumed_width"] == pytest.approx(expected / diagnostics["normalization_length"])

    @pytest.mark.parametrize("value", ["-1", "nan", "inf"])
    def test_blast_rejects_a_bad_width(self, value, tmp_path):
        assert _run(blast_main, "gaphack-blast", RUSSULA_50, "-q", "--presumed-width-mismatches", value,
                    "-o", tmp_path / "result.json") == 1

    def test_gaphack_takes_it_in_target_mode_and_with_the_local_gap(self, tmp_path):
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--presumed-width-mismatches", "2",
                    "-o", tmp_path / "full") == 0
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--presumed-width-mismatches", "2",
                    "--gap-method", "global", "-o", tmp_path / "global") == 1
        target = tmp_path / "target.fasta"
        record = next(SeqIO.parse(RUSSULA_50, "fasta"))
        target.write_text(f">{record.id}\n{record.seq}\n")
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--target", target, "--presumed-width-mismatches", "2",
                    "--export-metrics", tmp_path / "m.json", "-o", tmp_path / "target") == 0
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--target", target, "--presumed-width-mismatches", "-2",
                    "-o", tmp_path / "bad") == 1

    def test_refine_takes_a_width_and_rejects_a_bad_one(self, tmp_path):
        from gaphack.refine_cli import _mismatch_width
        import argparse
        assert _mismatch_width("3.5") == 3.5 and _mismatch_width("0") == 0.0
        for bad in ("-1", "nan", "x"):
            with pytest.raises(argparse.ArgumentTypeError):
                _mismatch_width(bad)
        assert _run(refine_main, "gaphack-refine", "-i", tmp_path, "-o", tmp_path / "out",
                    "--presumed-width-mismatches", "-1") == 2


class TestAltGapsOption:
    def test_blast(self, tmp_path):
        out = tmp_path / "result.json"
        assert _run(blast_main, "gaphack-blast", RUSSULA_50, "-q", "-o", out) == 0
        result = json.loads(out.read_text())
        assert isinstance(result["alt_gaps"], list)
        assert result["diagnostics"]["alt_gaps_max_lump_mismatches"] is None
        assert _run(blast_main, "gaphack-blast", RUSSULA_50, "-q", "--alt-gaps-max-lump-mismatches", "24",
                    "-o", out) == 0
        assert json.loads(out.read_text())["diagnostics"]["alt_gaps_max_lump_mismatches"] == 24
        for bad in ("5", "-1"):
            assert _run(blast_main, "gaphack-blast", RUSSULA_50, "-q", "--alt-gaps-max-lump-mismatches", bad,
                        "-o", out) == 1

    def test_gaphack_takes_it_in_target_mode_only(self, tmp_path):
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--alt-gaps-max-lump-mismatches", "24",
                    "-o", tmp_path / "full") == 1
        target = tmp_path / "target.fasta"
        record = next(SeqIO.parse(RUSSULA_50, "fasta"))
        target.write_text(f">{record.id}\n{record.seq}\n")
        metrics = tmp_path / "m.json"
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--target", target, "--alt-gaps-max-lump-mismatches", "24",
                    "--export-metrics", metrics, "-o", tmp_path / "target") == 0
        assert isinstance(json.loads(metrics.read_text())["alternatives"], list)
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--target", target, "--alt-gaps-max-lump-mismatches", "5",
                    "-o", tmp_path / "bad") == 1
