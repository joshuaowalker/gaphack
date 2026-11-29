"""Merging clusters that no barcode gap separates, and the pieces of a cluster at a fixed cut."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gaphack.refine_nogap import (_pooled_percentiles, cluster_pieces, cut_at, describe_clusters,
                                  merge_without_gap)
from gaphack.refine_thresholds import MismatchThresholds, ResolvedThresholds

LENGTH = 600


def blocks(sizes, within, between, wide=None):
    """Mismatch counts over LENGTH: ``within`` inside each block, ``between`` across blocks.
    ``wide`` maps a block number to its own within-block count."""
    n = sum(sizes)
    counts = np.full((n, n), float(between))
    start = 0
    for number, size in enumerate(sizes):
        counts[start:start + size, start:start + size] = (wide or {}).get(number, within)
        start += size
    np.fill_diagonal(counts, 0.0)
    return counts / LENGTH


def groups(sizes):
    edges = np.cumsum([0] + list(sizes))
    return [list(range(a, b)) for a, b in zip(edges[:-1], edges[1:])]


def cloud(rng, n, private):
    """One species whose members each carry their own mismatches from a shared ancestor."""
    own = rng.integers(private[0], private[1] + 1, n).astype(float)
    counts = own[:, None] + own[None, :]
    np.fill_diagonal(counts, 0.0)
    return counts / LENGTH


def merge(parts, matrix, max_lump=12, min_gap=1):
    return merge_without_gap(parts, matrix, (max_lump + 1e-6) / LENGTH, (min_gap - 1e-6) / LENGTH)


def reference_merge(parts, matrix, max_lump, min_gap, percentile=95):
    """The same rule written pair by pair, from sorted lists."""
    from gaphack.core import _percentile_from_sorted

    def between(a, b):
        values = sorted(float(v) for v in matrix[np.ix_(a, b)].ravel() if not np.isnan(v))
        if not values:
            return None
        return _percentile_from_sorted(values, 100 - percentile), _percentile_from_sorted(values, percentile)

    def width(a):
        values = sorted(float(matrix[i, j]) for k, i in enumerate(a) for j in a[k + 1:] if not np.isnan(matrix[i, j]))
        return _percentile_from_sorted(values, percentile) if values else 0.0

    parts = sorted((sorted(p) for p in parts), key=lambda p: p[0])
    while len(parts) > 1:
        worst = None
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                ends = between(parts[i], parts[j])
                if ends is None or ends[1] > max_lump:
                    continue
                gap = ends[0] - max(width(parts[i]), width(parts[j]))
                if worst is None or gap < worst[0]:
                    worst = (gap, i, j)
        if worst is None or not worst[0] < min_gap:
            break
        _, i, j = worst
        parts[i] = sorted(parts[i] + parts[j])
        del parts[j]
    return parts


class TestMergeWithoutGap:
    def test_clusters_with_a_gap_stay_apart(self):
        matrix = blocks([5, 5], within=2, between=6)
        assert merge(groups([5, 5]), matrix) == groups([5, 5])

    def test_pieces_of_one_wide_species_merge(self):
        rng = np.random.default_rng(1)
        matrix = cloud(rng, 40, private=(2, 6))             # pairs 4 to 12 mismatches apart
        clusters, singletons = cut_at(matrix, (8 + 1e-6) / LENGTH, normalization_length=LENGTH)
        pieces = clusters + [[i] for i in singletons]
        assert len(pieces) > 3                              # the cut breaks the species up
        assert merge(pieces, matrix) == [list(range(40))]

    def test_a_merge_needs_a_linkage_within_max_lump(self):
        # No gap between the two (each is as wide as they are far apart), but too far to lump
        matrix = blocks([6, 6], within=14, between=14)
        assert merge(groups([6, 6]), matrix, max_lump=12) == groups([6, 6])
        assert merge(groups([6, 6]), matrix, max_lump=14) == [list(range(12))]

    def test_gap_of_exactly_one_mismatch_separates(self):
        assert len(merge(groups([5, 5]), blocks([5, 5], within=4, between=5))) == 2
        assert len(merge(groups([5, 5]), blocks([5, 5], within=4, between=4))) == 1

    def test_tight_cluster_beside_a_wide_one_is_absorbed(self):
        # The wide cluster's own members are farther apart than the tight cluster is from it
        matrix = blocks([8, 4], within=1, between=6, wide={0: 8})
        assert merge(groups([8, 4]), matrix) == [list(range(12))]

    def test_merging_widens_a_cluster_and_can_bring_in_the_next(self):
        # 0 and 1 have no gap; their union is 6 wide, which leaves no gap to 2 either
        counts = np.array([[0, 5, 5, 9, 9, 9],
                           [5, 0, 5, 9, 9, 9],
                           [5, 5, 0, 6, 6, 6],
                           [9, 9, 6, 0, 2, 2],
                           [9, 9, 6, 2, 0, 2],
                           [9, 9, 6, 2, 2, 0]], dtype=float)
        merged = merge([[0, 1], [2], [3, 4, 5]], counts / LENGTH)
        assert merged == reference_merge([[0, 1], [2], [3, 4, 5]], counts / LENGTH,
                                         (12 + 1e-6) / LENGTH, (1 - 1e-6) / LENGTH)

    def test_unscored_pairs_are_left_out(self):
        matrix = blocks([4, 4], within=6, between=6)
        matrix[0, 5] = matrix[5, 0] = np.nan
        assert merge(groups([4, 4]), matrix) == [list(range(8))]
        nothing = blocks([3, 3], within=6, between=6)
        nothing[:3, 3:] = nothing[3:, :3] = np.nan          # no distance between the two at all
        assert merge(groups([3, 3]), nothing) == groups([3, 3])

    def test_single_cluster_and_singletons(self):
        matrix = blocks([3, 1, 1], within=1, between=9)
        assert merge([[0, 1, 2]], matrix) == [[0, 1, 2]]
        assert merge([[2, 0, 1], [4], [3]], matrix) == [[0, 1, 2], [3], [4]]

    @pytest.mark.parametrize("seed", range(40))
    def test_same_as_the_rule_written_pair_by_pair(self, seed):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(6, 45))
        species = int(rng.integers(1, 5))
        of = rng.integers(0, species, n)
        base = np.triu(rng.integers(0, 16, (species, species)), 1)
        counts = np.triu((base + base.T)[of][:, of] + rng.integers(0, 9, (n, n)), 1).astype(float)
        matrix = (counts + counts.T) / LENGTH
        if seed % 3 == 0:
            gone = np.triu(rng.random((n, n)) < 0.1, 1)
            matrix[gone | gone.T] = np.nan
        clusters, singletons = cut_at(np.nan_to_num(matrix, nan=1.0), (int(rng.integers(3, 9)) + 1e-6) / LENGTH,
                                      normalization_length=LENGTH)
        pieces = clusters + [[i] for i in singletons]
        max_lump, min_gap = (int(rng.integers(8, 16)) + 1e-6) / LENGTH, (1 - 1e-6) / LENGTH
        assert merge_without_gap(pieces, matrix, max_lump, min_gap) == reference_merge(pieces, matrix, max_lump, min_gap)

    def test_pooled_percentiles(self):
        block = np.array([[1.0, 5.0, np.nan, 9.0], [3.0, 7.0, 2.0, np.nan]])
        result = _pooled_percentiles(block, np.array([0, 0, 2, -1]), 3, (0.0, 0.5, 1.0))
        assert result[:, 0].tolist() == [1.0, 4.0, 7.0]     # 1, 3, 5, 7
        assert np.isinf(result[:, 1]).all()                 # a group with no column
        assert result[:, 2].tolist() == [2.0, 2.0, 2.0]     # one scored distance


class TestScopes:
    @staticmethod
    def _scope(matrix, merge, fallback_cut, min_split=1, max_lump=6):
        from gaphack.cluster_refinement import apply_full_gaphack_to_scope_with_metadata
        from gaphack.refinement_types import ClusterIDGenerator
        store = SimpleNamespace(scope_provider=lambda headers: SimpleNamespace(
            build_distance_matrix=lambda: matrix.copy(), normalization_length=LENGTH))
        thresholds = ResolvedThresholds(LENGTH, min_split, max_lump, max_lump, 1, fallback_cut=fallback_cut,
                                        fallback_merge=merge)
        clusters, metadata = apply_full_gaphack_to_scope_with_metadata(
            [""] * len(matrix), [str(i) for i in range(len(matrix))], gap_method="global",
            cluster_id_generator=ClusterIDGenerator(stage_name="refined", refinement_count=0),
            distance_store=store, thresholds=thresholds)
        return [[int(h) for h in members] for members in clusters.values()], metadata

    @staticmethod
    def _line(positions):
        """Sequences along a line, at these positions in mismatches."""
        at = np.array(positions, dtype=float)
        return np.abs(at[:, None] - at[None, :]) / LENGTH

    def test_pieces_within_max_lump_become_one_cluster_again(self):
        # Ten sequences one mismatch apart in a row: no partition has a gap
        matrix = self._line(range(10))
        cut, cut_info = self._scope(matrix, merge=False, fallback_cut=3, max_lump=9)
        assert cut == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
        assert cut_info["fallback_cut"] and cut_info["fallback_merges"] == 0
        merged, info = self._scope(matrix, merge=True, fallback_cut=3, max_lump=9)
        assert merged == [list(range(10))]
        assert info["fallback_cut"] and info["fallback_merges"] == 2

    def test_merging_stops_at_max_lump(self):
        matrix = self._line(range(10))
        merged, info = self._scope(matrix, merge=True, fallback_cut=3, max_lump=6)
        # [4..7] and [8, 9] are within 6 of each other at P95; [0..3] is not within 6 of either
        assert merged == [[4, 5, 6, 7, 8, 9], [0, 1, 2, 3]]
        assert info["fallback_merges"] == 1

    def test_scope_with_a_gap_is_not_touched(self):
        matrix = self._line([0, 0, 1, 20, 20, 21])
        clusters, info = self._scope(matrix, merge=True, fallback_cut=3)
        assert clusters == [[0, 1, 2], [3, 4, 5]]
        assert not info["fallback_cut"] and info["fallback_merges"] == 0


class TestThresholds:
    def test_merge_follows_the_cut(self):
        t = MismatchThresholds().for_length(600, with_merge=True)
        assert t.fallback_merge and t.as_dict()["fallback_merge"] is True
        assert 0 < t.scope_merge_gap(600) < 1 / 600
        assert t.fallback_cutoff == t.scope_fallback_cutoff(600)
        off = MismatchThresholds().for_length(600)
        assert not off.fallback_merge and off.scope_merge_gap(600) is None
        with pytest.raises(ValueError, match="follows the fallback cut"):
            MismatchThresholds().for_length(600, with_fallback=False, with_merge=True)

    def test_config_needs_the_cut(self):
        from gaphack.cluster_refinement import RefinementConfig
        assert RefinementConfig(fallback_cut=True, fallback_merge=True).fallback_merge
        with pytest.raises(ValueError, match="fallback_merge needs fallback_cut"):
            RefinementConfig(fallback_cut=False, fallback_merge=True)


class MatrixSource:
    """A distance source over a fixed matrix."""

    def __init__(self, matrix, headers, radius):
        self.matrix = np.asarray(matrix, dtype=float)
        self.index = {h: i for i, h in enumerate(headers)}
        self.length = LENGTH
        self.near = [np.array([j for j in np.flatnonzero(row <= radius) if j != i])
                     for i, row in enumerate(self.matrix)]

    def submatrix(self, rows, cols=None):
        cols = rows if cols is None else cols
        return self.matrix[np.ix_(list(rows), list(cols))]


class TestPiecesAndDescription:
    def _source(self):
        # A: two tight halves 10 apart (one cluster, two pieces at a cut of 8); B: tight, 14 from A;
        # C: a singleton far from everything
        counts = np.full((13, 13), 40.0)
        counts[:8, :8] = 10
        counts[:4, :4] = counts[4:8, 4:8] = 2
        counts[8:12, 8:12] = 1
        counts[:8, 8:12] = counts[8:12, :8] = 14
        np.fill_diagonal(counts, 0.0)
        headers = [f"s{i:02d}" for i in range(13)]
        clusters = {"A": headers[:8], "B": headers[8:12], "C": [headers[12]]}
        return MatrixSource(counts / LENGTH, headers, radius=16 / LENGTH), clusters, headers

    def test_pieces(self):
        source, clusters, headers = self._source()
        pieces = cluster_pieces(clusters, source, (8 + 1e-6) / LENGTH)
        assert pieces["A"] == [headers[:4], headers[4:8]]
        assert pieces["B"] == [headers[8:12]]
        assert pieces["C"] == [[headers[12]]]
        assert cluster_pieces(clusters, source, (12 + 1e-6) / LENGTH)["A"] == [headers[:8]]

    def test_description(self):
        source, clusters, _ = self._source()
        pieces = cluster_pieces(clusters, source, (8 + 1e-6) / LENGTH)
        a, b, c = describe_clusters(clusters, source, pieces=pieces)
        assert [r["cluster"] for r in (a, b, c)] == ["A", "B", "C"]        # largest first
        assert (a["sequences"], a["pieces"], a["largest_piece"]) == (8, 2, 4)
        assert a["width"] == pytest.approx(10) and b["width"] == pytest.approx(1)
        assert (a["nearest_cluster"], b["nearest_cluster"]) == ("B", "A")
        assert a["nearest_distance"] == pytest.approx(14) and a["gap"] == pytest.approx(4)
        assert b["gap"] == pytest.approx(4)                 # against the wider of the two
        assert (c["sequences"], c["pieces"], c["width"]) == (1, 1, 0.0)
        assert c["nearest_cluster"] is None and c["gap"] is None


class TestCommandLine:
    def test_run_writes_both_levels(self, tmp_path, monkeypatch):
        from gaphack import refine_cli
        from gaphack.utils import load_sequences_from_fasta
        fasta = Path(__file__).parent.parent / "examples" / "data" / "collybia_nuda_test.fasta"
        sequences, headers, _ = load_sequences_from_fasta(str(fasta))
        half = len(headers) // 2
        source = tmp_path / "in"
        source.mkdir()
        for name, chosen in (("first", range(half)), ("second", range(half, len(headers)))):
            with open(source / f"{name}.fasta", "w") as f:
                for i in chosen:
                    f.write(f">{headers[i]}\n{sequences[i]}\n")
        out = tmp_path / "out"
        monkeypatch.setattr("sys.argv", ["gaphack-refine", "--input-dir", str(source), "--output-dir", str(out),
                                         "--no-timestamp", "--log-level", "WARNING"])
        refine_cli.main()

        in_fasta = {}
        for path in out.glob("cluster_*.fasta"):
            for line in open(path):
                if line.startswith(">"):
                    in_fasta[line[1:].split()[0]] = path.stem
        assert sorted(in_fasta) == sorted(h.split()[0] for h in headers)

        rows = [line.rstrip("\n").split("\t") for line in open(out / "cluster_pieces.tsv")]
        assert rows[0] == ["sequence", "cluster", "piece"]
        assert {r[0]: r[1] for r in rows[1:]} == in_fasta
        pieces_of = {}
        for _, cluster, piece in rows[1:]:
            pieces_of.setdefault(cluster, set()).add(int(piece))
        table = [line.rstrip("\n").split("\t") for line in open(out / "cluster_summary.tsv")]
        assert table[0] == ["cluster", "sequences", "pieces", "largest_piece", "width", "nearest_cluster",
                            "nearest_distance", "gap"]
        assert [r[0] for r in table[1:]] == sorted(set(in_fasta.values()))
        for cluster, size, pieces, largest, width, *_ in table[1:]:
            assert int(size) == sum(1 for c in in_fasta.values() if c == cluster)
            assert pieces_of[cluster] == set(range(1, int(pieces) + 1))
            assert 1 <= int(largest) <= int(size) and float(width) >= 0
        summary = (out / "refine_summary.txt").read_text()
        assert "fallback_merge: True" in summary and "cluster_pieces.tsv" in summary
        assert "max_scope_size: 1000" in summary

    def test_tables_cover_sequences_placed_afterwards(self, tmp_path):
        from gaphack.refine_cli import write_cluster_tables
        clusters = {"c1": ["a", "b", "late"], "c2": ["c"], "c3": ["partial"]}
        info = SimpleNamespace(
            cluster_pieces={"c1": [["a"], ["b"]], "c2": [["c"]]},
            cluster_table=[{"cluster": "c1", "sequences": 2, "pieces": 2, "largest_piece": 1, "width": 9.0,
                            "nearest_cluster": "c2", "nearest_distance": 12.0, "gap": 3.0},
                           {"cluster": "c2", "sequences": 1, "pieces": 1, "largest_piece": 1, "width": 0.0,
                            "nearest_cluster": None, "nearest_distance": None, "gap": None}])
        names = {"c1": "cluster_00001", "c2": "cluster_00002", "c3": "cluster_00003"}
        assert write_cluster_tables(tmp_path, clusters, info, names)
        assert (tmp_path / "cluster_summary.tsv").read_text().splitlines()[1:] == [
            "cluster_00001\t3\t2\t1\t9.0\tcluster_00002\t12.0\t3.0",
            "cluster_00002\t1\t1\t1\t0.0\t\t\t",
            "cluster_00003\t1\t\t\t\t\t\t"]
        assert (tmp_path / "cluster_pieces.tsv").read_text().splitlines()[1:] == [
            "a\tcluster_00001\t1", "b\tcluster_00001\t2", "late\tcluster_00001\t",
            "c\tcluster_00002\t1", "partial\tcluster_00003\t"]
        assert not write_cluster_tables(tmp_path, clusters, SimpleNamespace(), names)

    def test_random_seed_is_accepted_but_has_no_effect(self, tmp_path, monkeypatch, caplog, capsys):
        from gaphack import refine_cli
        seen = []

        def stop(*args, config, **kwargs):
            seen.append(config)
            raise KeyboardInterrupt

        monkeypatch.setattr(refine_cli, "refine_clusters", stop)
        source = tmp_path / "in"
        source.mkdir()
        (source / "a.fasta").write_text(">s1\nACGTACGTAC\n>s2\nACGTACGTAA\n")
        (source / "b.fasta").write_text(">s3\nACGTACGTCC\n>s4\nACGTACGTCA\n")
        monkeypatch.setattr("sys.argv", ["gaphack-refine", "--input-dir", str(source),
                                         "--output-dir", str(tmp_path / "out"), "--random-seed", "42"])
        with caplog.at_level("WARNING"):
            with pytest.raises((KeyboardInterrupt, SystemExit)):
                refine_cli.main()
        assert len(seen) == 1
        assert "--random-seed is deprecated and has no effect" in caplog.text

        monkeypatch.setattr("sys.argv", ["gaphack-refine", "--help"])
        with pytest.raises(SystemExit):
            refine_cli.main()
        assert "--random-seed" not in capsys.readouterr().out

    def test_merge_can_be_turned_off(self, tmp_path, monkeypatch):
        from gaphack import cluster_refinement, refine_cli
        seen = {}

        def stop(*args, config, **kwargs):
            seen["merge"], seen["cut"] = config.fallback_merge, config.fallback_cut
            raise KeyboardInterrupt

        monkeypatch.setattr(refine_cli, "refine_clusters", stop)
        source = tmp_path / "in"
        source.mkdir()
        (source / "a.fasta").write_text(">s1\nACGTACGTAC\n>s2\nACGTACGTAA\n")
        (source / "b.fasta").write_text(">s3\nACGTACGTCC\n>s4\nACGTACGTCA\n")
        for flags, expected in (([], (True, True)), (["--no-fallback-merge"], (False, True)),
                                (["--no-fallback-cut"], (False, False)),
                                (["--gap-method", "local"], (False, True))):
            monkeypatch.setattr("sys.argv", ["gaphack-refine", "--input-dir", str(source),
                                             "--output-dir", str(tmp_path / "out"), *flags])
            with pytest.raises((KeyboardInterrupt, SystemExit)):
                refine_cli.main()
            assert (seen["merge"], seen["cut"]) == expected
