"""Command line: read a screenshot, fix misreads, draw a board.

    python -m catan_reader read shot.png [-o board.json] [--png board.png]
    python -m catan_reader fix board.json "hex 7 ore 9" "port 2 wheat"
    python -m catan_reader show board.json [--png board.png]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .board import Board
from .reader import ReadError, read_board


def summary(board: Board) -> str:
    rows, i = [], 0
    for n in (3, 4, 5, 4, 3):
        cells = []
        for h in board.hexes[i : i + n]:
            label = h.resource if h.number is None else f"{h.resource} {h.number}"
            flag = "?" if h.confidence < 0.6 else ""
            cells.append(f"{h.id:>2}:{label + flag:<9}")
        rows.append(" " * (5 - n) * 6 + " ".join(cells))
        i += n
    ports = ", ".join(f"{p.id}:{p.type}{'?' if p.confidence < 0.6 else ''}" for p in board.ports)
    out = "\n".join(rows) + f"\nports (clockwise from top-left): {ports}"
    problems = board.validate()
    unsure = board.low_confidence()
    if problems:
        out += "\nPROBLEMS:\n  " + "\n  ".join(problems)
    if unsure:
        out += "\nLOW CONFIDENCE, please check:\n  " + "\n  ".join(unsure)
    if not problems and not unsure:
        out += "\nlooks legal: tile, number and port counts all match the base game"
    return out


def _write_png(board: Board, png: str, screenshot: str | None = None, ids: bool = False) -> None:
    from PIL import Image

    from .render import render, side_by_side

    img = side_by_side(Image.open(screenshot), board, show_ids=ids) if screenshot else render(board, show_ids=ids)
    img.save(png)
    print(f"wrote {png}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="catan_reader", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("read", help="read a board screenshot")
    r.add_argument("screenshot")
    r.add_argument("-o", "--out", help="write board JSON here (default: print it)")
    r.add_argument("--png", help="also draw the parsed board next to the screenshot")
    r.add_argument("--ids", action="store_true", help="label hexes with their ids (0-18) in the picture")
    r.add_argument("--fix", action="append", default=[], help='correction to apply, e.g. "hex 7 ore 9"')

    f = sub.add_parser("fix", help="correct a misread in a board JSON file")
    f.add_argument("board")
    f.add_argument("fixes", nargs="+", help='e.g. "hex 7 ore 9", "hex 16 desert", "port 2 wheat"')

    s = sub.add_parser("show", help="print (and optionally draw) a board JSON file")
    s.add_argument("board")
    s.add_argument("--png")
    s.add_argument("--ids", action="store_true", help="label hexes with their ids (0-18) in the picture")

    a = ap.parse_args(argv)
    try:
        if a.cmd == "read":
            board = read_board(a.screenshot)
            for fx in a.fix:
                board.apply_fix(fx)
            print(summary(board), file=sys.stderr)
            if a.out:
                board.save(a.out)
                print(f"wrote {a.out}", file=sys.stderr)
            else:
                print(board.to_json())
            if a.png:
                _write_png(board, a.png, a.screenshot, a.ids)
        elif a.cmd == "fix":
            board = Board.load(a.board)
            for fx in a.fixes:
                board.apply_fix(fx)
            board.notes = board.validate()
            board.save(a.board)
            print(summary(board))
        elif a.cmd == "show":
            board = Board.load(a.board)
            print(summary(board))
            if a.png:
                _write_png(board, a.png, ids=a.ids)
    except (ReadError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0
