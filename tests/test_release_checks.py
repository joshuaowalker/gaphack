"""Defects found by the review before 0.8.0, one test each.

A cache that held every pair aligned on its own, a query lost to orientation, a target that
orientation had turned around, text output for a result without thresholds, integer types,
an empty sequence, a close threshold given through the configuration, and worker processes
started where none were asked for.
"""
import logging
import random
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from Bio.Seq import Seq

from gaphack import utils
from gaphack.analyze_cli import main as analyze_main
from gaphack.blast_analysis import BlastAnalyzer, format_text_output
from gaphack.blast_cli import main as blast_main
from gaphack.cli import main as gaphack_main
from gaphack.distance_providers import PairwiseDistanceProvider
from gaphack.refine_distances import PairwiseDistanceStore, make_aligner, score_pair
from gaphack.refine_thresholds import (MismatchThresholds, ThresholdError, core_threshold_mode,
                                       resolve_core_thresholds)
from gaphack.utils import (calculate_distance_matrix, compute_msa_distance_detailed,
                           load_sequences_from_fasta, pair_score_cache)

RUSSULA_50 = Path(__file__).parent / "test_data" / "russula_diverse_50.fasta"


def _run(main, program, *args) -> int:
    with patch("sys.argv", [program, *[str(a) for a in args]]):
        try:
            main()
        except SystemExit as stop:
            return stop.code or 0
    return 0


@pytest.fixture
def russula():
    sequences, headers, _ = load_sequences_from_fasta(str(RUSSULA_50))
    return sequences, headers


@pytest.fixture
def empty_pair_cache():
    """The process-wide cache, emptied and at its usual size, restored afterwards."""
    saved = pair_score_cache.max_entries, dict(pair_score_cache._entries)
    pair_score_cache.max_entries = 200_000
    pair_score_cache.clear()
    yield pair_score_cache
    pair_score_cache.clear()
    pair_score_cache.max_entries = saved[0]
    pair_score_cache._entries.update(saved[1])


class TestPairsAlignedOnTheirOwnStayOutOfTheCache:
    """The two rows of a pairwise alignment exist nowhere else, so a cache keyed by them never
    hits and only keeps them alive: about 1.5 kB a pair, 300 MB at the cache's limit."""

    def test_a_page_of_blast_hits_leaves_the_cache_empty(self, russula, empty_pair_cache):
        sequences, headers = russula
        BlastAnalyzer(show_progress=False).analyze(sequences[:20], headers[:20])
        assert len(empty_pair_cache) == 0

    def test_a_distance_matrix_leaves_the_cache_empty(self, russula, empty_pair_cache):
        sequences, _ = russula
        calculate_distance_matrix(sequences[:12], show_progress=False)
        assert len(empty_pair_cache) == 0

    def test_the_provider_and_the_store_leave_the_cache_empty(self, russula, empty_pair_cache):
        sequences, headers = russula
        provider = PairwiseDistanceProvider(sequences[:10], headers[:10])
        provider.get_distances_from_sequence(0, set(range(1, 10)))
        store = PairwiseDistanceStore(headers[:10], sequences[:10], in_process=True)
        try:
            store.pair_distances(np.zeros(9, dtype=np.int64), np.arange(1, 10))
        finally:
            store.close()
        assert len(empty_pair_cache) == 0

    def test_the_shared_alignment_still_uses_it(self, russula, empty_pair_cache):
        sequences, _ = russula
        calculate_distance_matrix(sequences[:8], show_progress=False, distance_method="spoa")
        assert len(empty_pair_cache) > 0

    def test_the_distance_is_the_same_with_and_without_the_cache(self, russula, empty_pair_cache):
        sequences, _ = russula
        aligner = make_aligner()
        for a, b in zip(sequences[:12], sequences[1:13]):
            a, b = sorted((a.upper(), b.upper()))
            uncached = score_pair(aligner, a, b, 600, 6)
            from gaphack.refine_distances import align_pair
            row_a, row_b = utils.replace_terminal_gaps(list(align_pair(aligner, a, b)))
            first = compute_msa_distance_detailed(row_a, row_b, len(a), len(b), 600, hp_normalize_min_length=6)
            again = compute_msa_distance_detailed(row_a, row_b, len(a), len(b), 600, hp_normalize_min_length=6)
            assert uncached == first == again
        assert empty_pair_cache.hits >= 12


def _orientation(turned=(), dropped=()):
    """A stand-in for pyitsx: reverse-complements the records named in ``turned`` and leaves
    out those in ``dropped``, as orient_sequences does for the reverse strand and for records
    it cannot place."""
    def orient(sequences, headers, organism="F"):
        out_sequences, out_headers, warnings = [], [], []
        for sequence, header in zip(sequences, headers):
            if header in dropped:
                warnings.append(f"Orientation failed (discarded): {header}")
                continue
            out_sequences.append(str(Seq(sequence).reverse_complement()) if header in turned else sequence)
            out_headers.append(header)
        return out_sequences, out_headers, warnings
    return orient


class TestOrientationAndTheQuery:
    def test_gaphack_blast_stops_when_orientation_leaves_out_the_query(self, russula, tmp_path, monkeypatch, caplog):
        _, headers = russula
        monkeypatch.setattr(utils, "orient_sequences", _orientation(dropped={headers[0]}))
        out = tmp_path / "result.json"
        with caplog.at_level(logging.ERROR):
            assert _run(blast_main, "gaphack-blast", RUSSULA_50, "--organism", "F", "--format", "json",
                        "-o", out) == 1
        assert "was left out by orientation" in caplog.text and headers[0] in caplog.text
        assert not out.exists()

    def test_gaphack_blast_goes_on_when_only_a_hit_is_left_out(self, russula, tmp_path, monkeypatch):
        import json
        _, headers = russula
        monkeypatch.setattr(utils, "orient_sequences", _orientation(dropped={headers[3]}))
        out = tmp_path / "result.json"
        assert _run(blast_main, "gaphack-blast", RUSSULA_50, "--organism", "F", "--format", "json", "-o", out) == 0
        result = json.loads(out.read_text())
        assert result["query"]["id"] == headers[0]
        assert len(result["sequences"]) == 49

    def _target_run(self, tmp_path, monkeypatch, orient, target_index=5):
        """gaphack --target --organism on the Russula file with one record on the reverse
        strand, which is also the target (given, as a user would, the way it is in the input)."""
        import gaphack.cli
        sequences, headers, _ = load_sequences_from_fasta(str(RUSSULA_50))
        reverse = str(Seq(sequences[target_index]).reverse_complement())
        mixed = tmp_path / "mixed_strands.fasta"
        mixed.write_text("".join(f">{h}\n{reverse if i == target_index else s}\n"
                                 for i, (h, s) in enumerate(zip(headers, sequences))))
        target = tmp_path / "target.fasta"
        target.write_text(f">the_target\n{reverse}\n")
        monkeypatch.setattr(gaphack.cli, "orient_sequences", orient(headers[target_index]))
        out = tmp_path / "clusters.tsv"
        code = _run(gaphack_main, "gaphack", mixed, "--target", target, "--organism", "F",
                    "--format", "tsv", "-t", 0, "-o", out)
        return code, out, sequences[target_index]

    def test_a_target_that_orientation_turned_around_is_still_found(self, tmp_path, monkeypatch):
        """Matching the target by content after orientation found nothing: the input record
        had been turned to the other strand, the target file had not."""
        code, out, forward = self._target_run(tmp_path, monkeypatch, lambda h: _orientation(turned={h}))
        assert code == 0
        # the same clusters as for the file with every record on the forward strand
        target = tmp_path / "forward_target.fasta"
        target.write_text(f">the_target\n{forward}\n")
        plain = tmp_path / "plain.tsv"
        assert _run(gaphack_main, "gaphack", RUSSULA_50, "--target", target, "--format", "tsv",
                    "-t", 0, "-o", plain) == 0
        assert out.read_text() == plain.read_text()
        assert "cluster" in out.read_text()

    def test_a_target_that_orientation_left_out_stops_the_run(self, tmp_path, monkeypatch, caplog):
        with caplog.at_level(logging.WARNING):
            code, out, _ = self._target_run(tmp_path, monkeypatch, lambda h: _orientation(dropped={h}))
        assert code == 1
        assert "was left out by orientation" in caplog.text
        assert not out.exists()


class TestAResultWithoutThresholds:
    def test_text_output_for_one_sequence_whose_length_makes_the_counts_contradict(self, tmp_path):
        """One 200 bp record with min-split 5: the default max-lump scales to 4 at that length,
        so no thresholds can be reported. The text format used to fail on the missing number."""
        record = tmp_path / "one.fasta"
        record.write_text(">only\n" + "ACGT" * 50 + "\n")
        for fmt in ("text", "tsv", "json"):
            assert _run(blast_main, "gaphack-blast", record, "--min-split-mismatches", 5,
                        "--format", fmt, "-o", tmp_path / f"out.{fmt}") == 0
        text = (tmp_path / "out.text").read_text()
        assert "min_split: 5 mismatches" in text

    def test_the_text_form_of_a_normal_result_is_unchanged(self, russula):
        sequences, headers = russula
        text = format_text_output(BlastAnalyzer(show_progress=False).analyze(sequences[:15], headers[:15]))
        assert "min_split: 6 mismatches (0." in text and "max_lump: 12 mismatches (0." in text


class TestCountsOfAnyIntegerType:
    def test_numpy_integers_are_counts(self):
        thresholds = resolve_core_thresholds(600, np.int64(4), np.int32(16))
        assert (thresholds.min_split_mismatches, thresholds.max_lump_mismatches) == (4, 16)
        assert type(thresholds.min_split_mismatches) is int and type(thresholds.max_lump_mismatches) is int
        assert thresholds == resolve_core_thresholds(600, 4, 16)
        assert core_threshold_mode(np.int64(4), np.int64(16)) == "mismatches"

    def test_the_analyzer_takes_them_and_writes_plain_integers(self, russula):
        import json
        sequences, headers = russula
        analyzer = BlastAnalyzer(show_progress=False, min_split_mismatches=np.int64(6),
                                 max_lump_mismatches=np.int64(12))
        result = analyzer.analyze(sequences[:15], headers[:15])
        plain = BlastAnalyzer(show_progress=False).analyze(sequences[:15], headers[:15])
        assert json.dumps(result.to_dict(), sort_keys=True) == json.dumps(plain.to_dict(), sort_keys=True)

    def test_refine_thresholds_take_them_too(self):
        thresholds = MismatchThresholds(min_split=np.int64(4), max_lump=np.int64(12), fallback_cut=np.int8(8))
        assert thresholds == MismatchThresholds(min_split=4, max_lump=12, fallback_cut=8)
        assert type(thresholds.min_split) is int

    @pytest.mark.parametrize("bad", [True, 4.0, "4", -1, np.float64(4)])
    def test_what_is_not_a_whole_number_is_still_refused(self, bad):
        with pytest.raises(ThresholdError):
            resolve_core_thresholds(600, bad, 12)
        with pytest.raises(ThresholdError):
            MismatchThresholds(min_split=bad)


class TestAnEmptySequence:
    def test_the_analyzer_names_it(self, russula):
        sequences, headers = russula
        with pytest.raises(ValueError, match=r"Sequence 6 \(the_empty_one\) is empty"):
            BlastAnalyzer(show_progress=False).analyze(sequences[:5] + [""], headers[:5] + ["the_empty_one"])

    def test_the_store_and_the_matrix_name_it(self, russula):
        sequences, headers = russula
        with pytest.raises(ValueError, match=r"Sequence 2 \(blank\) is empty"):
            PairwiseDistanceStore(["a", "blank", "c"], [sequences[0], "", sequences[1]], in_process=True)
        with pytest.raises(ValueError, match="Sequence 3 .*is empty"):
            calculate_distance_matrix([sequences[0], sequences[1], ""], show_progress=False)

    def test_gaphack_blast_says_which_record(self, tmp_path, caplog):
        records = list(open(RUSSULA_50).read().split(">")[1:6])
        fasta = tmp_path / "page.fasta"
        fasta.write_text("".join(f">{r}" for r in records) + ">no_bases_here\n\n")
        with caplog.at_level(logging.ERROR):
            assert _run(blast_main, "gaphack-blast", fasta, "--format", "json", "-o", tmp_path / "o.json") == 1
        assert "no_bases_here" in caplog.text and "is empty" in caplog.text


class TestACloseThresholdGivenThroughTheConfiguration:
    def _clusters(self, russula):
        sequences, headers = russula
        return {"a": headers[:25], "b": headers[25:]}, sequences, headers

    def test_it_is_carried_as_the_command_carries_its_deprecated_option(self, russula):
        """RefinementConfig(close_threshold=...) with nothing else given used to stop with
        "Give thresholds or fractional cutoffs, not both"."""
        from gaphack.cluster_refinement import RefinementConfig, refine_clusters
        clusters, sequences, headers = self._clusters(russula)
        through_config, _ = refine_clusters(clusters, sequences, headers,
                                            config=RefinementConfig(close_threshold=0.03, num_threads=0))
        through_thresholds, _ = refine_clusters(clusters, sequences, headers,
                                                thresholds=MismatchThresholds(legacy_close_fraction=0.03),
                                                config=RefinementConfig(num_threads=0))
        as_sets = lambda result: sorted(sorted(members) for members in result.values())
        assert as_sets(through_config) == as_sets(through_thresholds)

    def test_both_at_once_is_still_refused(self, russula):
        from gaphack.cluster_refinement import RefinementConfig, refine_clusters
        clusters, sequences, headers = self._clusters(russula)
        with pytest.raises(ValueError, match="not both"):
            refine_clusters(clusters, sequences, headers, thresholds=MismatchThresholds(),
                            config=RefinementConfig(close_threshold=0.03, num_threads=0))


class TestNoWorkerProcessesWhereNoneWereAskedFor:
    def _partials_case(self):
        rng = random.Random(3)
        base = "".join(rng.choice("ACGT") for _ in range(600))

        def variant(sequence, positions):
            s = list(sequence)
            for p in positions:
                s[p] = {"A": "C", "C": "G", "G": "T", "T": "A"}[s[p]]
            return "".join(s)

        other = variant(base, range(10, 600, 20))
        sequence_of = {f"a{i}": variant(base, [5 + i]) for i in range(4)}
        sequence_of.update({f"b{i}": variant(other, [7 + i]) for i in range(4)})
        clusters = {"A": [f"a{i}" for i in range(4)], "B": [f"b{i}" for i in range(4)]}
        sequence_of["clear"] = base[300:]
        sequence_of["other_half"] = other[:320]
        return clusters, sequence_of

    def test_partials_are_placed_in_this_process_at_zero_workers(self, monkeypatch):
        from gaphack import refine_partials
        from gaphack.refinement_types import ClusterIDGenerator
        clusters, sequence_of = self._partials_case()

        def place(workers):
            return refine_partials.place_partials(
                clusters, ["clear", "other_half"], sequence_of, max_lump=0.02,
                cluster_id_generator=ClusterIDGenerator(stage_name="refined"), workers=workers)

        with_workers = place(2)

        def no_pool(*args, **kwargs):
            raise AssertionError("a process pool was started at workers=0")
        monkeypatch.setattr(refine_partials, "ProcessPoolExecutor", no_pool)
        in_process = place(0)
        assert in_process == with_workers
        assert {r["header"]: r["status"] for r in in_process[1]} == {"clear": "placed", "other_half": "placed"}

    @pytest.mark.parametrize("main, program", [(gaphack_main, "gaphack"), (analyze_main, "gaphack-analyze")])
    def test_a_negative_thread_count_is_refused_when_the_options_are_read(self, main, program, tmp_path, capsys):
        assert _run(main, program, RUSSULA_50, "-t", "-3", "-o", tmp_path / "out") == 2
        assert "must be 0 or more" in capsys.readouterr().err
