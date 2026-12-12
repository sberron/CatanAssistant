"""What the web page asks for, as plain functions (JSON in, JSON out).

The server only moves bytes; everything here is testable without it.

- layout(): where hexes, spots and ports sit, so the page can draw the board.
- read_image(bytes): screenshot -> board JSON plus anything to check.
- analyze(payload): board + your seat + settlements placed so far ->
  top 3 placements and the read on the other seats.
"""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image

from catan_reader.board import AXIAL, PIPS, PORT_SLOTS, PORT_TYPES, TILE_TYPES, Board
from catan_reader.reader import ReadError, read_board
from catan_scorer.draft import (
    SNAKE,
    analyze as run_draft,
    my_pick_indexes,
    plan_lines,
    profile_label,
    report,
    rival_gap,
    top_plans,
)
from catan_scorer.geometry import GRAPH, SIDE_ANGLE, hex_centre
from catan_scorer.scorer import blocked_by, load_weights

MAX_IMAGE_BYTES = 25 * 1024 * 1024


class InputError(ValueError):
    """Something in the request the user can fix (shown on the page as is)."""


def layout() -> dict:
    """Board geometry in hex-spacing units (centre hex at 0, 0)."""
    ports = []
    for pid, (h, side) in enumerate(PORT_SLOTS):
        x, y = hex_centre(h)
        a = math.radians(SIDE_ANGLE[side])
        spots = sorted(v for v, p in GRAPH.port_of.items() if p == pid)
        ports.append({"id": pid, "x": x + 1.05 * math.cos(a), "y": y + 1.05 * math.sin(a), "spots": spots})
    return {
        "hexes": [{"id": i, "x": hex_centre(i)[0], "y": hex_centre(i)[1]} for i in range(len(AXIAL))],
        "spots": [{"id": v, "x": x, "y": y, "hexes": list(GRAPH.hexes[v])} for v, (x, y) in enumerate(GRAPH.pos)],
        "ports": ports,
        "neighbours": [list(n) for n in GRAPH.neighbours],
        "snake": list(SNAKE),
        "pips": {str(k): v for k, v in PIPS.items()},
        "tile_types": list(TILE_TYPES),
        "port_types": list(PORT_TYPES),
    }


def _checks(board: Board) -> dict:
    return {"problems": board.validate(), "unsure": board.low_confidence()}


def read_image(data: bytes) -> dict:
    """Read a colonist.io screenshot (PNG/JPEG bytes)."""
    if len(data) > MAX_IMAGE_BYTES:
        raise InputError("that image is too big (over 25 MB)")
    try:
        with Image.open(io.BytesIO(data)) as im:
            rgb = np.array(im.convert("RGB"))
    except (OSError, ValueError) as e:
        raise InputError(f"can't open that image: {e}") from e
    try:
        board = read_board(rgb, source="screenshot")
    except ReadError as e:
        raise InputError(f"couldn't find a board in the screenshot: {e}") from e
    # validate() problems are also in notes; the page shows them separately
    board.notes = [n for n in board.notes if n not in board.validate()]
    return {"board": board.to_dict(), **_checks(board)}


def board_from(d: dict) -> Board:
    try:
        return Board.from_compact(d) if "tiles" in d else Board.from_dict(d)
    except (KeyError, TypeError, ValueError, IndexError) as e:
        raise InputError(f"that doesn't look like a board: {e}") from e


def check_placed(placed: list[int]) -> None:
    if len(placed) > len(SNAKE):
        raise InputError("at most 8 opening settlements")
    for k, v in enumerate(placed):
        if not 0 <= v < len(GRAPH.pos):
            raise InputError(f"there is no spot {v}")
        if v in blocked_by(placed[:k]):
            raise InputError(f"spot {v} is on or next to a settlement placed earlier")


def analyze(payload: dict) -> dict:
    """payload: {"board": board dict, "seat": 1-4, "placed": [spot ids in draft order],
    optional "runs", "seed"}."""
    board = board_from(payload.get("board") or {})
    seat = int(payload.get("seat") or 0)
    if seat not in (1, 2, 3, 4):
        raise InputError("pick your seat (1 to 4)")
    placed = [int(v) for v in payload.get("placed") or []]
    check_placed(placed)
    checks = _checks(board)
    if any("unknown tile" in p or "has no number" in p for p in checks["problems"]):
        return {"ok": False, **checks}

    w = load_weights()
    res = run_draft(board, seat, placed, w, runs=payload.get("runs"), seed=int(payload.get("seed") or 0))
    bs = res.bs
    k = len(placed)
    mine = [v for i, v in enumerate(placed) if SNAKE[i] == seat]
    left = [i for i in my_pick_indexes(seat) if i >= k]

    if not left:
        mode, head = "done", f"Seat {seat}: both your settlements are down."
    else:
        nxt = left[0]
        back_to_back = len(left) == 2 and left[1] == nxt + 1
        mode = "second" if mine else ("pair" if back_to_back else "next")
        head = f"Seat {seat}, pick {nxt + 1} of 8."
        if nxt > k:
            head += f" {nxt - k} more pick{'s' if nxt - k > 1 else ''} before yours: take the first of these still open."
        if mode == "pair":
            head += " Your two picks are back to back."
        elif mode == "next":
            head += f" {left[1] - nxt - 1} rival picks between your two."

    plans = []
    for i, p in enumerate(top_plans(res, 3) if left else [], 1):
        d = plan_lines(res, p)
        a = bs.spots[p.first]
        item = {
            "rank": i,
            "spot": a.vertex,
            "name": a.name,
            **d,
            "available": round(p.available, 2),
        }
        if mode == "second":
            item["with"] = {"spot": mine[0], "name": bs.spots[mine[0]].name}
        elif mode == "pair":
            b = bs.spots[p.best_partner]
            item["partner"] = {"spot": b.vertex, "name": b.name}
        else:
            item["then"] = [
                {"spot": v, "name": bs.spots[v].name, "share": round(p.partner_share(v), 2)}
                for v, _ in p.partner.most_common(2)
            ]
        plans.append(item)

    seats = []
    for s in res.seats:
        seats.append(
            {
                "seat": s.seat,
                "placed": [{"spot": v, "name": bs.spots[v].name} for v in s.placed],
                "style": [{"label": profile_label(w, n), "p": round(q, 2)} for n, q in s.style] if s.placed else [],
                "likely": [{"spot": v, "name": bs.spots[v].name, "p": round(q, 2)} for v, q in s.likely],
                "heavy": s.heavy,
            }
        )

    legal = [s for s in bs.spots if s.legal and s.pips > 0]
    lo, hi = (min(s.score for s in legal), max(s.score for s in legal)) if legal else (0, 1)
    rp = res.base.rival_pips
    return {
        "ok": True,
        **checks,
        "mode": mode,
        "headline": head,
        "plans": plans,
        "seats": seats,
        "rival_pips": [{"resource": r, "pips": round(rp[r], 1)} for r in sorted(rp, key=rp.get, reverse=True)],
        "gap": rival_gap(res),
        "spots": [
            {
                "spot": s.vertex,
                "name": s.name,
                "score": round(s.score, 1),
                "pips": s.pips,
                "heat": round((s.score - lo) / ((hi - lo) or 1), 3),
                "open": bool(s.legal and s.pips > 0),
                "reason": s.reason,
            }
            for s in bs.spots
        ],
        "report": report(res, 3),
    }
