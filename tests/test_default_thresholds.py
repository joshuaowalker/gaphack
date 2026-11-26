"""The clustering tools share one pair of default thresholds.

`gaphack`, `gaphack --target` and `gaphack-blast`, and the classes behind them, default to
min_split 0.01 and max_lump 0.02 ("Default thresholds" in the README gives the reasons). The
value is written in five places; these tests keep them in step. gaphack-refine has its own
thresholds, in whole mismatches (tests/test_refine_stages.py).
"""
import argparse
import inspect
from unittest.mock import patch

import pytest

from gaphack.blast_analysis import BlastAnalyzer
from gaphack.blast_cli import main as blast_main
from gaphack.cli import main as cli_main
from gaphack.core import GapOptimizedClustering
from gaphack.gap_histogram import HistogramGapClustering
from gaphack.target_clustering import TargetModeClustering

MIN_SPLIT = 0.01
MAX_LUMP = 0.02


@pytest.mark.parametrize("cls", [GapOptimizedClustering, TargetModeClustering, BlastAnalyzer])
def test_library_defaults(cls):
    parameters = inspect.signature(cls.__init__).parameters
    assert parameters["min_split"].default == MIN_SPLIT
    assert parameters["max_lump"].default == MAX_LUMP


def test_instances_use_the_defaults():
    for instance in (GapOptimizedClustering(), HistogramGapClustering(), TargetModeClustering(),
                     BlastAnalyzer()):
        assert instance.min_split == MIN_SPLIT
        assert instance.max_lump == MAX_LUMP


COMMANDS = [(cli_main, "gaphack"), (blast_main, "gaphack-blast")]


@pytest.mark.parametrize("main, program", COMMANDS)
def test_command_defaults(main, program):
    """The values the commands parse when no threshold is given."""
    parsed = {}
    parse_args = argparse.ArgumentParser.parse_args

    def parse_and_stop(parser, *args, **kwargs):
        parsed["args"] = parse_args(parser, *args, **kwargs)
        raise SystemExit(0)

    with patch.object(argparse.ArgumentParser, "parse_args", parse_and_stop), \
            patch("sys.argv", [program, "input.fasta"]), pytest.raises(SystemExit):
        main()
    assert parsed["args"].min_split == MIN_SPLIT
    assert parsed["args"].max_lump == MAX_LUMP


@pytest.mark.parametrize("main, program", COMMANDS)
def test_command_help_states_the_defaults(main, program, capsys):
    with patch("sys.argv", [program, "--help"]), pytest.raises(SystemExit):
        main()
    text = " ".join(capsys.readouterr().out.split())
    assert f"default: {MIN_SPLIT}" in text
    assert f"default: {MAX_LUMP}" in text
