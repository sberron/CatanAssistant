import json
from pathlib import Path

import pytest

from catan_reader.board import RESOURCES, Board
from catan_scorer.cli import main
from catan_scorer.geometry import GRAPH
from catan_scorer.scorer import blocked_by, load_weights, score_board

EXPECTED = Path(__file__).parent / "fixtures" / "expected"


def board(n: int = 1) -> Board:
    d = json.loads((EXPECTED / f"board{n}.json").read_text())
    return Board.from_compact(d) if "tiles" in d else Board.from_dict(d)


# ---- geometry --------------------------------------------------------------
def test_graph_shape():
    assert len(GRAPH.pos) == 54
    assert len(GRAPH.edges) == 72
    counts = sorted(len(h) for h in GRAPH.hexes)
    assert counts.count(3) == 24 and counts.count(2) == 12 and counts.count(1) == 18
    assert all(2 <= len(n) <= 3 for n in GRAPH.neighbours)


def test_ports_sit_on_coastal_edges():
    assert len(GRAPH.port_of) == 18
    by_port = {}
    for v, p in GRAPH.port_of.items():
        by_port.setdefault(p, []).append(v)
        assert len(GRAPH.hexes[v]) <= 2  # coast
    for p, (a, b) in by_port.items():
        assert b in GRAPH.neighbours[a]  # the port's two spots share an edge


def test_within():
    d = GRAPH.within(0, 2)
    assert d[0] == 0 and all(d[n] == 1 for n in GRAPH.neighbours[0])


# ---- scoring ----------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_pips_match_tiles(n):
    b = board(n)
    bs = score_board(b)
    for s in bs.spots:
        assert s.pips == sum(b.hexes[h].pips for h in GRAPH.hexes[s.vertex])
    assert sum(bs.res_totals.values()) == 58  # all number pips on a base board


def test_weights_normalised():
    w = load_weights()
    for s in [w["overall"], *w["strategies"].values()]:
        assert sum(s["resources"].values()) == pytest.approx(len(RESOURCES))
        assert "room" in s and "diversity" in s


def test_scarcest_resource_is_worth_most():
    bs = score_board(board(1))
    scarcest = min(bs.res_totals, key=bs.res_totals.get)
    assert bs.scarcity[scarcest] == max(bs.scarcity.values()) > 1


def test_strategies_prefer_their_resources():
    bs = score_board(board(1))
    top_city = bs.top(1, "cities")[0]
    assert {"ore", "wheat"} & set(top_city.res_pips)
    top_road = bs.top(1, "longest_road")[0]
    assert {"wood", "brick"} & set(top_road.res_pips)


def test_top_spots_are_strong_and_explained():
    bs = score_board(board(1))
    top = bs.top(5)
    assert all(s.pips >= 10 for s in top)
    assert all(s.reason.startswith(f"{s.pips} pips, best for ") for s in top)
    assert [s.score for s in top] == sorted((s.score for s in top), reverse=True)


def test_taken_spots_block_neighbours():
    best = score_board(board(1)).top(1)[0].vertex
    bs = score_board(board(1), taken=[best])
    blocked = blocked_by([best])
    assert all(s.vertex not in blocked for s in bs.ranked())
    assert not any(s.legal for s in bs.spots if s.vertex in GRAPH.neighbours[best])


def test_port_reason():
    bs = score_board(board(1))
    on_port = [s for s in bs.spots if s.port]
    assert len(on_port) == 18
    assert all("port" in s.reason for s in on_port)


def test_weights_change_scores(tmp_path):
    import yaml

    w = yaml.safe_load(Path(load_weights.__globals__["WEIGHTS_FILE"]).read_text())
    w["strategies"]["cities"]["resources"]["ore"] = 5.0
    p = tmp_path / "w.yaml"
    p.write_text(yaml.safe_dump(w))
    top = score_board(board(1), load_weights(p)).top(1, "cities")[0]
    assert "ore" in top.res_pips


def test_cli(tmp_path, capsys):
    b = tmp_path / "b.json"
    board(1).save(b)
    assert main([str(b), "--png", str(tmp_path / "h.png"), "--top", "3"]) == 0
    out = capsys.readouterr().out
    assert "1. [spot" in out and "Cities to 10" in out
    assert (tmp_path / "h.png").exists()
