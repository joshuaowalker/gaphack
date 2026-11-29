"""The clustering tools share one pair of default thresholds: 6 and 12 mismatches.

`gaphack`, `gaphack --target` and `gaphack-blast` take their thresholds as whole numbers of
mismatches at the median sequence length, 6 for min-split and 12 for max-lump on full ITS
("Default thresholds" in the README gives the reasons). `resolve_core_thresholds` is the one
place the two numbers live; the commands and `BlastAnalyzer` go through it. gaphack-refine has
its own counts (tests/test_refine_stages.py).

The classes that cluster a distance matrix know no lengths, so their thresholds are distances:
0.01 and 0.02, the fractions the counts replaced, which is the same on full ITS but for the
edge of the fast merge.
"""
import argparse
import inspect
import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from gaphack.blast_analysis import BlastAnalyzer
from gaphack.blast_cli import main as blast_main
from gaphack.cli import main as cli_main
from gaphack.core import GapOptimizedClustering
from gaphack.gap_histogram import HistogramGapClustering
from gaphack.refine_thresholds import (CORE_DEFAULT_MAX_LUMP, CORE_DEFAULT_MIN_SPLIT, ThresholdError,
                                       resolve_core_thresholds)
from gaphack.target_clustering import TargetModeClustering

MIN_SPLIT, MAX_LUMP = 6, 12
FRACTION_MIN_SPLIT, FRACTION_MAX_LUMP = 0.01, 0.02
RUSSULA_50 = Path(__file__).parent / "test_data" / "russula_diverse_50.fasta"


def test_the_counts():
    assert (CORE_DEFAULT_MIN_SPLIT, CORE_DEFAULT_MAX_LUMP) == (MIN_SPLIT, MAX_LUMP)


class TestResolving:
    @pytest.mark.parametrize("length", [500, 582, 600, 650, 699])
    def test_the_defaults_are_the_same_counts_across_full_its(self, length):
        """What a fraction could not do: 0.01 is 5 mismatches at 582 bp and 6 at 600."""
        thresholds = resolve_core_thresholds(length)
        assert (thresholds.min_split_mismatches, thresholds.max_lump_mismatches) == (MIN_SPLIT, MAX_LUMP)
        assert not thresholds.scaled_defaults and thresholds.in_mismatches

    @pytest.mark.parametrize("length", [500, 600, 684])
    def test_a_cutoff_admits_its_count_and_no_more_however_it_is_compared(self, length):
        """Full mode merges strictly below min-split and target mode at or below it; from a
        count both merge pairs of up to that many mismatches."""
        thresholds = resolve_core_thresholds(length)
        for cutoff, count in ((thresholds.min_split, MIN_SPLIT), (thresholds.max_lump, MAX_LUMP)):
            assert count / length < cutoff and count / length <= cutoff
            assert not (count + 1) / length < cutoff and not (count + 1) / length <= cutoff

    @pytest.mark.parametrize("length, expected", [(250, (3, 5)), (300, (3, 6)), (1200, (12, 24))])
    def test_defaults_scale_with_length_outside_full_its(self, length, expected):
        thresholds = resolve_core_thresholds(length)
        assert (thresholds.min_split_mismatches, thresholds.max_lump_mismatches) == expected
        assert thresholds.scaled_defaults

    def test_counts_given_are_used_as_given(self):
        thresholds = resolve_core_thresholds(1200, 5, 9)
        assert (thresholds.min_split_mismatches, thresholds.max_lump_mismatches) == (5, 9)
        assert not thresholds.scaled_defaults
        assert resolve_core_thresholds(1200, 5).max_lump_mismatches == 24     # the other still scales

    def test_fractions_are_still_taken_as_they_were(self):
        thresholds = resolve_core_thresholds(600, min_split=0.005)
        assert (thresholds.min_split, thresholds.max_lump) == (0.005, FRACTION_MAX_LUMP)
        assert not thresholds.in_mismatches and thresholds.min_split_mismatches is None
        assert resolve_core_thresholds(600, max_lump=0.03).min_split == FRACTION_MIN_SPLIT

    def test_reported_values_are_plain_fractions(self):
        assert resolve_core_thresholds(600).reported == (0.01, 0.02)
        assert resolve_core_thresholds(600, min_split=0.004, max_lump=0.03).reported == (0.004, 0.03)

    @pytest.mark.parametrize("arguments, said", [
        (dict(min_split_mismatches=6, min_split=0.01), "not both"),
        (dict(max_lump_mismatches=12, max_lump=0.02), "not both"),
        (dict(min_split_mismatches=12, max_lump_mismatches=12), "must be below"),
        (dict(min_split_mismatches=12), "must be below"),
        (dict(min_split_mismatches=-1), ">= 0"),
        (dict(min_split_mismatches=2.5), "whole number"),
        (dict(max_lump=0.01), "default min_split is 0.01"),
        (dict(min_split=0.03), "must be less than max_lump"),
    ])
    def test_thresholds_that_cannot_be_used_together(self, arguments, said):
        with pytest.raises(ThresholdError, match=said):
            resolve_core_thresholds(600, **arguments)

    def test_defaults_scaled_to_almost_nothing_are_a_plain_cut(self):
        """Toy sequences: 6 and 12 scale to 0 and 0 at 17 bp, and the run must still start."""
        thresholds = resolve_core_thresholds(17)
        assert (thresholds.min_split_mismatches, thresholds.max_lump_mismatches) == (0, 0)


@pytest.mark.parametrize("cls", [GapOptimizedClustering, TargetModeClustering])
def test_matrix_classes_keep_the_fractions(cls):
    parameters = inspect.signature(cls.__init__).parameters
    assert parameters["min_split"].default == FRACTION_MIN_SPLIT
    assert parameters["max_lump"].default == FRACTION_MAX_LUMP


def test_instances_of_the_matrix_classes():
    for instance in (GapOptimizedClustering(), HistogramGapClustering(), TargetModeClustering()):
        assert (instance.min_split, instance.max_lump) == (FRACTION_MIN_SPLIT, FRACTION_MAX_LUMP)


class TestBlastAnalyzer:
    def test_defaults_are_the_counts(self):
        parameters = inspect.signature(BlastAnalyzer.__init__).parameters
        for name in ("min_split", "max_lump", "min_split_mismatches", "max_lump_mismatches"):
            assert parameters[name].default is None
        thresholds = BlastAnalyzer().thresholds_for(620)
        assert (thresholds.min_split_mismatches, thresholds.max_lump_mismatches) == (MIN_SPLIT, MAX_LUMP)

    def test_counts_and_fractions(self):
        assert BlastAnalyzer(min_split_mismatches=4).thresholds_for(620).min_split_mismatches == 4
        fractions = BlastAnalyzer(min_split=0.005).thresholds_for(620)
        assert (fractions.min_split, fractions.max_lump) == (0.005, FRACTION_MAX_LUMP)
        assert BlastAnalyzer(0.005, 0.02).thresholds_for(620).reported == (0.005, 0.02)   # positional, as before

    @pytest.mark.parametrize("arguments, said", [
        (dict(min_split=0.01, min_split_mismatches=6), "not both"),
        (dict(min_split_mismatches=13, max_lump_mismatches=12), "must be below"),
        (dict(max_lump=0.01), "default min_split is 0.01"),
        (dict(min_split=-0.01), "non-negative"),
    ])
    def test_what_can_be_checked_is_checked_when_it_is_made(self, arguments, said):
        with pytest.raises(ValueError, match=said):
            BlastAnalyzer(**arguments)

    def test_a_result_reports_counts_and_the_fractions_they_come_to(self):
        from gaphack.utils import load_sequences_from_fasta
        sequences, headers, _ = load_sequences_from_fasta(str(RUSSULA_50))
        result = BlastAnalyzer(show_progress=False).analyze(sequences[:12], headers[:12])
        length = result.normalization_length
        assert (result.min_split_mismatches, result.max_lump_mismatches) == (MIN_SPLIT, MAX_LUMP)
        assert (result.min_split, result.max_lump) == (MIN_SPLIT / length, MAX_LUMP / length)
        diagnostics = result.to_dict()["diagnostics"]
        assert (diagnostics["min_split_mismatches"], diagnostics["max_lump_mismatches"]) == (MIN_SPLIT, MAX_LUMP)

        old_way = BlastAnalyzer(min_split=0.01, max_lump=0.02, show_progress=False).analyze(sequences[:12], headers[:12])
        assert (old_way.min_split, old_way.max_lump, old_way.min_split_mismatches) == (0.01, 0.02, None)


COMMANDS = [(cli_main, "gaphack"), (blast_main, "gaphack-blast")]


def _parsed(main, program, *arguments):
    parsed = {}
    parse_args = argparse.ArgumentParser.parse_args

    def parse_and_stop(parser, *args, **kwargs):
        parsed["args"] = parse_args(parser, *args, **kwargs)
        raise SystemExit(0)

    with patch.object(argparse.ArgumentParser, "parse_args", parse_and_stop), \
            patch("sys.argv", [program, "input.fasta", *arguments]), pytest.raises(SystemExit):
        main()
    return parsed["args"]


@pytest.mark.parametrize("main, program", COMMANDS)
def test_commands_leave_all_four_unset_so_that_the_resolver_decides(main, program):
    args = _parsed(main, program)
    assert (args.min_split_mismatches, args.max_lump_mismatches, args.min_split, args.max_lump) == (None,) * 4


@pytest.mark.parametrize("main, program", COMMANDS)
def test_command_help_states_the_defaults(main, program, capsys):
    with patch("sys.argv", [program, "--help"]), pytest.raises(SystemExit):
        main()
    text = " ".join(capsys.readouterr().out.split())
    assert f"default: {MIN_SPLIT} on full ITS" in text
    assert f"default: {MAX_LUMP} on full ITS" in text
    assert "Deprecated: min-split as a fraction" in text


def _run(main, program, *args) -> int:
    with patch("sys.argv", [program, *[str(a) for a in args]]):
        try:
            main()
        except SystemExit as stop:
            return stop.code or 0
    return 0


class TestGaphackCommand:
    def test_the_run_says_which_thresholds_it_used(self, tmp_path, caplog):
        with caplog.at_level(logging.INFO):
            assert _run(cli_main, "gaphack", RUSSULA_50, "--gap-method", "global", "--format", "tsv",
                        "-o", tmp_path / "out.tsv") == 0
        assert "min-split 6 mismatches, max-lump 12 mismatches, at a median length of" in caplog.text
        assert "deprecated" not in caplog.text

    def test_fractions_still_run_and_say_they_are_deprecated(self, tmp_path, caplog):
        with caplog.at_level(logging.WARNING):
            assert _run(cli_main, "gaphack", RUSSULA_50, "--min-split", "0.01", "--max-lump", "0.02",
                        "--gap-method", "global", "--format", "tsv", "-o", tmp_path / "out.tsv") == 0
        assert "deprecated" in caplog.text and "--min-split-mismatches" in caplog.text

    @pytest.mark.parametrize("arguments, said", [
        (["--min-split-mismatches", "6", "--min-split", "0.01"], "not both"),
        (["--min-split-mismatches", "12"], "must be below max-lump"),
        (["--max-lump", "0.01"], "default --min-split is 0.01"),
    ])
    def test_contradictions_stop_the_run_before_any_alignment(self, tmp_path, caplog, arguments, said):
        with patch("gaphack.cli.calculate_distance_matrix", side_effect=AssertionError("aligned")), \
                caplog.at_level(logging.ERROR):
            assert _run(cli_main, "gaphack", RUSSULA_50, *arguments, "-o", tmp_path / "out") == 1
        assert said in caplog.text

    def test_counts_reach_the_clustering_as_distances_just_above_them(self, tmp_path):
        seen = {}
        from gaphack import cli

        class Recorded(cli.HistogramGapClustering):
            def __init__(self, *args, **kwargs):
                seen.update(min_split=kwargs["min_split"], max_lump=kwargs["max_lump"])
                super().__init__(*args, **kwargs)

        with patch("gaphack.cli.HistogramGapClustering", Recorded):
            assert _run(cli_main, "gaphack", RUSSULA_50, "--min-split-mismatches", "5", "--max-lump-mismatches", "10",
                        "--gap-method", "global", "--format", "tsv", "-o", tmp_path / "out.tsv") == 0
        from gaphack.utils import load_sequences_from_fasta
        import numpy as np
        length = int(np.median([len(s) for s in load_sequences_from_fasta(str(RUSSULA_50))[0]]))
        assert 5 / length < seen["min_split"] < 6 / length
        assert 10 / length < seen["max_lump"] < 11 / length


class TestBlastCommand:
    def test_counts_and_deprecated_fractions(self, tmp_path, caplog):
        import json
        assert _run(blast_main, "gaphack-blast", RUSSULA_50, "-q", "-o", tmp_path / "counts.json") == 0
        diagnostics = json.loads((tmp_path / "counts.json").read_text())["diagnostics"]
        assert (diagnostics["min_split_mismatches"], diagnostics["max_lump_mismatches"]) == (MIN_SPLIT, MAX_LUMP)
        with caplog.at_level(logging.WARNING):
            assert _run(blast_main, "gaphack-blast", RUSSULA_50, "--min-split", "0.005", "-q",
                        "-o", tmp_path / "fractions.json") == 0
        assert "deprecated" in caplog.text
        diagnostics = json.loads((tmp_path / "fractions.json").read_text())["diagnostics"]
        assert (diagnostics["min_split"], diagnostics["max_lump"], diagnostics["min_split_mismatches"]) == (0.005, 0.02, None)

    def test_mixing_counts_and_fractions_stops_the_run(self, tmp_path, caplog):
        with caplog.at_level(logging.ERROR):
            assert _run(blast_main, "gaphack-blast", RUSSULA_50, "--min-split", "0.005",
                        "--max-lump-mismatches", "12", "-o", tmp_path / "out.json") == 1
        assert "not both" in caplog.text
        assert not (tmp_path / "out.json").exists()
