"""Small things the commands should get right for the person typing them.

Output folders that do not exist yet, a percentile in target mode, thresholds that contradict
each other, and a missing external program: each used to end in a late failure, a refusal or a
misleading message.
"""
import logging
from pathlib import Path
from unittest.mock import patch

import pytest
from Bio import SeqIO

from gaphack import utils
from gaphack.blast_analysis import BlastAnalyzer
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
