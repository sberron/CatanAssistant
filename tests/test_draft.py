import json
from pathlib import Path

import numpy as np
import pytest

from catan_reader.board import Board
from catan_scorer.cli import main
from catan_scorer.draft import (
    SNAKE,
    analyze,
    build_model,
    my_pick_indexes,
    read_seats,
    report,
    resolve_spot,
    top_plans,
)
from catan_scorer.geometry import GRAPH
from catan_scorer.scorer import load_weights, score_board, score_pair

EXPECTED = Path(__file__).parent / "fixtures" / "expected"
LIVE = EXPECTED / "live-2026-12-07.json"
# Sam's game of 2026-12-07: seats 1-3 took these, Sam (seat 4) then took 44 and 31
LIVE_PLACED = [12, 22, 41]


def board(name) -> Board:
    p = LIVE if name == "live" else EXPECTED / f"board{name}.json"
    d = json.loads(p.read_text())
    return Board.from_compact(d) if "tiles" in d else Board.from_dict(d)


def test_snake():
    assert [my_pick_indexes(s) for s in (1, 2, 3, 4)] == [[0, 7], [1, 6], [2, 5], [3, 4]]


def test_resolve_spot_by_tiles():
    bs = score_board(board("live"))
    assert resolve_spot(bs, "wheat8+wood4+ore3") == 12
    assert resolve_spot(bs, "wheat8/sheep5/wheat10") == 22
    assert resolve_spot(bs, "sheep6 wood9 brick3") == 44
    assert resolve_spot(bs, "31") == 31
    with pytest.raises(ValueError):
        resolve_spot(bs, "sheep6")  # two sheep 6 hexes, many spots


def test_seat_read_shifts_toward_matching_picker():
    w = load_weights()
    b = board("live")
    m = build_model(score_board(b, w), w)
    best_greedy = int(np.argmax(m.values["greedy"]))
    post = read_seats(m, [best_greedy])
    prior = 1 / len(w["draft"]["mix"])
    assert post[1]["greedy"] > prior
    assert post[2]["greedy"] == pytest.approx(prior)  # other seats unchanged


def test_live_game_predictions():
    """Seats 2 and 3's real picks were the model's top guesses at the time."""
    w = load_weights()
    m = build_model(score_board(b := board("live"), w), w)
    for k in (1, 2):
        mask = m.open_mask(LIVE_PLACED[:k])
        mix = np.mean([m.pick_probs(p, mask, None) for p in m.profiles], axis=0)
        top3 = list(np.argsort(-mix)[:3])
        assert LIVE_PLACED[k] in top3


def test_back_to_back_seat4_pairs_are_exact():
    res = analyze(board("live"), 4, LIVE_PLACED, runs=60)
    plans = top_plans(res, 3)
    assert len(plans) == 3
    taken_out = {v for u in LIVE_PLACED for v in (u, *GRAPH.neighbours[u])}
    pairs = set()
    for p in plans:
        a, b = p.first, p.best_partner
        assert a not in taken_out and b not in taken_out and b not in GRAPH.neighbours[a]
        assert p.available == 1.0 and p.partner_share(b) == 1.0  # nobody picks in between
        assert p.value == pytest.approx(score_pair(res.bs, a, b))
        pairs.add(frozenset((a, b)))
    assert len(pairs) == 3  # no pair listed twice
    # best plan beats Sam's real pick (44 + 31: no wheat)
    assert plans[0].value > score_pair(res.bs, 44, 31)


def test_open_probabilities():
    res = analyze(board(1), 2, [], runs=80)
    p = res.base.open_end
    assert all(0.0 <= q <= 1.0 for q in p.values())
    # 8 settlements take at least 8 spots, so some spots are usually gone
    assert sum(1 for q in p.values() if q < 0.5) >= 8


def test_rollouts_repeat_with_seed():
    a = analyze(board(2), 3, [], runs=50, seed=7)
    b = analyze(board(2), 3, [], runs=50, seed=7)
    assert [(p.first, p.value) for p in a.plans] == [(p.first, p.value) for p in b.plans]


def test_room_with_everything_open_matches_no_draft():
    w = load_weights()
    b = board(3)
    a = score_board(b, dict(w, room_assume_taken=0))
    c = score_board(b, w, open_prob={v: 1.0 for v in range(54)})
    assert [s.room_pips for s in a.spots] == pytest.approx([s.room_pips for s in c.spots])


def test_second_pick_and_done():
    res = analyze(board("live"), 1, LIVE_PLACED + [44, 31, 40], runs=40)
    assert res.plans and all(p.available <= 1.0 for p in res.plans)
    assert "with your" in report(res)
    done = analyze(board("live"), 4, LIVE_PLACED + [44, 31], runs=20)
    assert not done.plans and "both your settlements are down" in report(done)


def test_cli_draft(tmp_path, capsys):
    png = tmp_path / "d.png"
    args = [str(LIVE), "--seat", "4", "--placed", "wheat8+wood4+ore3", "22", "41", "--runs", "40", "--png", str(png)]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "Top 3 placements" in out and "Seat 1 (placed wheat 8 / wood 4 / ore 3)" in out
    assert png.exists()
    assert main([str(LIVE), "--seat", "4", "--placed", "sheep6"]) == 2
