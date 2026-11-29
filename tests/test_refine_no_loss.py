"""gaphack-refine must write out every sequence it was given.

Three ways it did not: a run resumed from a checkpoint (or started from output written with
--preserve-ids) numbered its new clusters from 1 again and replaced live clusters that had those
ids; the records of unassigned.fasta were read without their sequences and written back empty;
and input clusters that shared a sequence were resolved or not depending on the order of a set.
"""
from pathlib import Path
from unittest.mock import patch

import pytest
from Bio import SeqIO

from gaphack.cluster_refinement import compute_ami_for_refinement, execute_refinement_operations
from gaphack.refine_cli import load_unassigned_sequences, main as refine_main, write_output_clusters
from gaphack.refinement_types import ClusterIDGenerator

RUSSULA_100 = Path(__file__).parent / "test_data" / "russula_diverse_100.fasta"


class TestClusterIds:
    def test_numbering_continues_above_ids_in_use(self):
        generator = ClusterIDGenerator(stage_name="refined", refinement_count=0)
        generator.reserve(["cluster_00007R1", "cluster_00012R1", "initial_00040", "anything"])
        assert generator.next_id() == "cluster_00013R1"

    def test_reserving_never_moves_the_numbering_back(self):
        generator = ClusterIDGenerator(stage_name="refined", refinement_count=0, starting_number=50)
        generator.reserve(["cluster_00003R1"])
        assert generator.next_id() == "cluster_00050R1"

    def test_ids_of_other_shapes_leave_the_numbering_alone(self):
        generator = ClusterIDGenerator(stage_name="refined", refinement_count=0)
        generator.reserve(["cluster_00009", "sample.cluster_004", "initial_00002"])
        assert generator.next_id() == "cluster_00001R1"

    def test_a_new_cluster_never_replaces_a_live_one(self):
        current = {"cluster_00001R1": ["a1", "a2"], "cluster_00002R1": ["b1"], "cluster_00003R1": ["c1"]}
        operation = {
            "seed_id": "cluster_00001R1", "input_cluster_ids": {"cluster_00001R1"},
            "scope_cluster_ids": {"cluster_00001R1"}, "ami": 0.0,
            # Splits the first cluster, and one part is given the id of the untouched third
            "output_clusters": {"cluster_00004R1": ["a1"], "cluster_00003R1": ["a2"]},
            "scope_signature": (frozenset(["a1", "a2"]), frozenset([frozenset(["a1"]), frozenset(["a2"])])),
        }
        with pytest.raises(RuntimeError, match="already in use"):
            execute_refinement_operations(current, [operation])

    def test_an_input_id_may_be_issued_again(self):
        current = {"A": ["a1", "a2"], "B": ["b1"]}
        operation = {
            "seed_id": "A", "input_cluster_ids": {"A"}, "scope_cluster_ids": {"A"}, "ami": 0.0,
            "output_clusters": {"A": ["a1"], "A2": ["a2"]},
            "scope_signature": (frozenset(["a1", "a2"]), frozenset([frozenset(["a1"]), frozenset(["a2"])])),
        }
        result, changed, _ = execute_refinement_operations(current, [operation])
        assert changed
        assert result == {"A": ["a1"], "A2": ["a2"], "B": ["b1"]}


class TestNothingGoesMissing:
    def test_a_lost_sequence_stops_the_run(self, monkeypatch):
        """Whatever the cause, refinement does not return a result that lacks an input sequence."""
        from gaphack import cluster_refinement as cr
        from gaphack.refinement_types import ProcessingStageInfo

        def drops_a_cluster(all_clusters, *args, **kwargs):
            info = ProcessingStageInfo(stage_name="Iterative Refinement", clusters_before=dict(all_clusters))
            info.summary_stats = {"convergence_reason": "ami_convergence", "iterations": 1}
            return {"A": ["a1", "a2"]}, info

        monkeypatch.setattr(cr, "iterative_refinement", drops_a_cluster)
        with pytest.raises(RuntimeError, match="1 of the input sequences are missing"):
            cr.refine_clusters({"A": ["a1", "a2"], "B": ["b1"]},
                               ["ACGTACGTAC", "ACGTACGTAA", "TTGGTTGGTT"], ["a1", "a2", "b1"],
                               0.005, 0.02, 95, config=cr.RefinementConfig.previous_algorithm())


class TestSharedSequences:
    """Input clusters that share a sequence are a change waiting to be applied, whatever the order."""

    def test_any_partition_of_overlapping_clusters_is_a_change(self):
        before = {"A": ["s1", "s2", "x"], "B": ["x", "s3"]}
        for after in ({"n1": ["s1", "s2", "x"], "n2": ["s3"]},
                      {"n1": ["s1", "s2"], "n2": ["x", "s3"]},
                      {"n1": ["s1", "s2", "x", "s3"]}):
            assert compute_ami_for_refinement({"A", "B"}, after, before) == 0.0
            assert compute_ami_for_refinement({"B", "A"}, after, before) == 0.0

    def test_the_same_overlapping_clusters_are_no_change(self):
        before = {"A": ["s1", "s2", "x"], "B": ["x", "s3"]}
        assert compute_ami_for_refinement(set(before), {k: list(v) for k, v in before.items()}, before) == 1.0


class TestUnassigned:
    def _input(self, directory: Path) -> Path:
        directory.mkdir()
        (directory / "one.fasta").write_text(">a1\nACGTACGTAC\n>a2\nACGTACGTAA\n")
        (directory / "two.fasta").write_text(">b1\nTTGGTTGGTT\n")
        (directory / "unassigned.fasta").write_text(">u1 kept note\nGGGGCCCCAA\n>u2\nGGGGCCCCAT\n")
        return directory

    def test_unassigned_sequences_are_read(self, tmp_path):
        assert load_unassigned_sequences(self._input(tmp_path / "in")) == {"u1": "GGGGCCCCAA", "u2": "GGGGCCCCAT"}

    def test_unassigned_records_are_written_with_their_sequences(self, tmp_path):
        out = tmp_path / "out"
        out.mkdir()
        write_output_clusters(
            clusters={"one": ["a1", "a2"], "two": ["b1"]},
            sequences=["ACGTACGTAC", "ACGTACGTAA", "TTGGTTGGTT"], headers=["a1", "a2", "b1"],
            unassigned_headers=["u1", "u2"], output_dir=out,
            header_mapping={"u1": "u1 kept note", "u2": "u2"},
            unassigned_sequences={"u1": "GGGGCCCCAA", "u2": "GGGGCCCCAT"})
        records = list(SeqIO.parse(out / "unassigned.fasta", "fasta"))
        assert [(r.id, str(r.seq)) for r in records] == [("u1", "GGGGCCCCAA"), ("u2", "GGGGCCCCAT")]
        assert "kept note" in records[0].description


def _run(*args) -> int:
    with patch("sys.argv", ["gaphack-refine", *[str(a) for a in args]]):
        try:
            refine_main()
        except SystemExit as stop:
            return stop.code or 0
    return 0


def _ids(directory: Path) -> list:
    return sorted(r.id for f in directory.glob("*.fasta") for r in SeqIO.parse(f, "fasta"))


@pytest.fixture(scope="module")
def singletons(tmp_path_factory):
    """Every sequence of the 100-sequence Russula file as its own cluster."""
    directory = tmp_path_factory.mktemp("singletons")
    records = list(SeqIO.parse(RUSSULA_100, "fasta"))
    for i, record in enumerate(records):
        (directory / f"s_{i:03d}.fasta").write_text(f">{record.id}\n{record.seq}\n")
    return directory, sorted(r.id for r in records)


@pytest.mark.integration
class TestEverySequenceIsWritten:
    def test_a_run_resumed_from_a_checkpoint(self, singletons, tmp_path):
        directory, expected = singletons
        assert _run("--input-dir", directory, "--output-dir", tmp_path / "first", "--no-timestamp",
                    "--max-iterations", "1", "--log-level", "ERROR") == 0
        (checkpoint,) = (tmp_path / "first").glob("*_iter001")
        assert (checkpoint / "state.json").exists()
        assert _run("--input-dir", checkpoint, "--output-dir", tmp_path / "resumed", "--no-timestamp",
                    "--checkpoint-frequency", "0", "--log-level", "ERROR") == 0
        assert _ids(tmp_path / "resumed") == expected

    def test_output_written_with_preserved_ids_refined_again(self, singletons, tmp_path):
        directory, expected = singletons
        assert _run("--input-dir", directory, "--output-dir", tmp_path / "first", "--no-timestamp",
                    "--preserve-ids", "--max-iterations", "1", "--checkpoint-frequency", "0",
                    "--log-level", "ERROR") == 0
        assert any(f.stem.endswith("R1") for f in (tmp_path / "first").glob("*.fasta"))
        assert _run("--input-dir", tmp_path / "first", "--output-dir", tmp_path / "second", "--no-timestamp",
                    "--checkpoint-frequency", "0", "--log-level", "ERROR") == 0
        assert _ids(tmp_path / "second") == expected

    def test_unassigned_sequences_pass_through(self, singletons, tmp_path):
        directory, expected = singletons
        work = tmp_path / "in"
        work.mkdir()
        files = sorted(directory.glob("*.fasta"))
        for f in files[:-3]:
            (work / f.name).write_text(f.read_text())
        (work / "unassigned.fasta").write_text("".join(f.read_text() for f in files[-3:]))
        assert _run("--input-dir", work, "--output-dir", tmp_path / "out", "--no-timestamp",
                    "--checkpoint-frequency", "0", "--log-level", "ERROR") == 0
        assert _ids(tmp_path / "out") == expected
        unassigned = list(SeqIO.parse(tmp_path / "out" / "unassigned.fasta", "fasta"))
        assert len(unassigned) == 3 and all(len(r.seq) > 0 for r in unassigned)
