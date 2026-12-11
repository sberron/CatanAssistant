import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from catan_reader.board import Board
from catan_scorer.colours import seat_colours, text_on
from catan_scorer.draft import SNAKE
from catan_scorer.geometry import GRAPH
from catan_ui import api
from catan_ui.server import make_server

FIX = Path(__file__).parent / "fixtures"
LIVE = Board.load(FIX / "expected" / "live-2026-12-07.json").to_dict()
LIVE_PLACED = [12, 22, 41]


def test_layout_has_the_whole_board():
    lay = api.layout()
    assert len(lay["hexes"]) == 19 and len(lay["spots"]) == 54 and len(lay["ports"]) == 9
    assert all(len(p["spots"]) == 2 for p in lay["ports"])
    assert lay["snake"] == list(SNAKE)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_read_image_matches_expected(n):
    out = api.read_image((FIX / "screenshots" / f"board{n}.png").read_bytes())
    want = Board.load(FIX / "expected" / f"board{n}.json")
    assert Board.from_dict(out["board"]).compact() == want.compact()
    assert out["problems"] == []


def test_read_image_rejects_junk():
    with pytest.raises(api.InputError):
        api.read_image(b"not an image")


def test_analyze_live_game_pair():
    out = api.analyze({"board": LIVE, "seat": 4, "placed": LIVE_PLACED})
    assert out["ok"] and out["mode"] == "pair"
    assert len(out["plans"]) == 3
    for p in out["plans"]:
        assert {"pips", "resources", "strategy", "reason", "partner"} <= set(p)
    assert {s["seat"] for s in out["seats"]} == {1, 2, 3}
    assert len(out["spots"]) == 54
    assert not out["spots"][12]["open"]  # placed
    assert "Top 3 placements" in out["report"]


def test_analyze_modes():
    assert api.analyze({"board": LIVE, "seat": 1})["mode"] == "next"
    out = api.analyze({"board": LIVE, "seat": 2, "placed": [12, 22, 41, 44, 31, 2]})
    assert out["mode"] == "second" and out["plans"][0]["with"]["spot"] == 22
    assert api.analyze({"board": LIVE, "seat": 4, "placed": LIVE_PLACED + [44, 31]})["mode"] == "done"


def test_analyze_compact_board():
    compact = {"tiles": [h["resource"] if h["number"] is None else f"{h['resource']} {h['number']}" for h in LIVE["hexes"]],
               "ports": [p["type"] for p in LIVE["ports"]]}
    assert api.analyze({"board": compact, "seat": 3})["ok"]


@pytest.mark.parametrize(
    "payload",
    [
        {"board": LIVE, "seat": 0},
        {"board": LIVE, "seat": 4, "placed": [12, GRAPH.neighbours[12][0]]},  # neighbours: distance rule
        {"board": LIVE, "seat": 4, "placed": [99]},
        {"board": {"nope": 1}, "seat": 1},
    ],
)
def test_analyze_rejects_bad_input(payload):
    with pytest.raises(api.InputError):
        api.analyze(payload)


def test_analyze_waits_for_a_fixed_board():
    bad = json.loads(json.dumps(LIVE))
    bad["hexes"][0]["number"] = None  # wood with no number
    out = api.analyze({"board": bad, "seat": 1})
    assert not out["ok"] and out["problems"]


def test_seat_colours():
    assert seat_colours()[1] == seat_colours(["red", "blue", "orange", "green"])[1]
    with pytest.raises(ValueError):
        seat_colours(["red", "blue"])
    with pytest.raises(ValueError):
        seat_colours(["red", "blue", "orange", "teal"])
    assert text_on((242, 242, 242)) == (20, 20, 20) and text_on((58, 58, 58)) == (255, 255, 255)


@pytest.fixture()
def server():
    srv = make_server(0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _post(url, body, ctype):
    req = urllib.request.Request(url, data=body, headers={"Content-Type": ctype}, method="POST")
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def test_server_round_trip(server):
    with urllib.request.urlopen(server + "/") as r:
        assert b"Catan placement helper" in r.read()
    read = _post(server + "/api/read", (FIX / "screenshots" / "board1.png").read_bytes(), "image/png")
    out = _post(server + "/api/analyze", json.dumps({"board": read["board"], "seat": 2}).encode(), "application/json")
    assert out["ok"] and len(out["plans"]) == 3


def test_server_reports_bad_input(server):
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(server + "/api/analyze", b'{"board": {}, "seat": 9}', "application/json")
    assert e.value.code == 400
    assert "error" in json.loads(e.value.read())


def test_draft_picture_uses_game_colours():
    from catan_scorer.draft import analyze
    from catan_scorer.heatmap import draft_picture

    b = Board.from_dict(LIVE)
    res = analyze(b, 4, LIVE_PLACED, runs=40)
    img = draft_picture(res, b, colours=["green", "blue", "orange", "red"])
    assert img.width > 760
    with pytest.raises(ValueError):
        draft_picture(res, b, colours=["green"])
