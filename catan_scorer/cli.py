"""python -m catan_scorer board.json [--top 5] [--png heat.png] [--taken 12 30] [--weights w.yaml]

With --seat, runs the opponent / draft model instead:
    python -m catan_scorer board.json --seat 4 --placed 12 22 41 --png draft.png
    python -m catan_scorer board.json --seat 4 --placed wheat8+wood4+ore3 wheat8+sheep5+wheat10 ...
--placed lists settlements already down, in the order they were placed
(seat 1, 2, 3, 4, 4, 3, 2, 1), as spot ids or as the tiles they touch.
"""

from __future__ import annotations

import argparse
import sys

from catan_reader.board import Board

from .scorer import load_weights, score_board


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="catan_scorer", description="Rank settlement spots on a board JSON.")
    ap.add_argument("board", help="board JSON from catan_reader")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--png", help="write a heatmap picture here")
    ap.add_argument("--taken", type=int, nargs="*", default=[], help="spot ids already settled")
    ap.add_argument("--weights", help="use another weights file")
    ap.add_argument("--title", default="")
    ap.add_argument("--seat", type=int, choices=[1, 2, 3, 4], help="your seat: run the draft model")
    ap.add_argument("--placed", nargs="*", default=[], help="settlements already down, in draft order")
    ap.add_argument("--runs", type=int, help="draft rollouts (default in weights.yaml)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--colours", help="seat colours in this game, seats 1-4, e.g. green,blue,orange,red")
    a = ap.parse_args(argv)

    board = Board.load(a.board)
    if a.seat:
        return _draft(a, board)
    bs = score_board(board, load_weights(a.weights), taken=a.taken)
    print(f"Top {a.top} spots:")
    for i, s in enumerate(bs.top(a.top), 1):
        print(f"{i}. [spot {s.vertex}] {s.name}  score {s.score:.1f}")
        print(f"   {s.reason}")
    print("\nBest port spots:")
    for rank, s in bs.top_ports(3):
        print(f"  #{rank} [spot {s.vertex}] {s.name}  score {s.score:.1f}")
        print(f"     {s.reason}")
    print("\nBest per strategy:")
    for k, cfg in bs.weights["strategies"].items():
        names = "; ".join(f"{s.name} ({s.strategy[k]:.1f})" for s in bs.top(3, k))
        print(f"  {cfg['label']}: {names}")
    if a.png:
        from .heatmap import heatmap

        heatmap(bs, board, title=a.title or a.board, top_n=a.top, taken=a.taken).save(a.png)
        print(f"\nwrote {a.png}")
    return 0


def _draft(a, board) -> int:
    from .draft import analyze, report, resolve_spot

    w = load_weights(a.weights)
    try:
        bs = score_board(board, w)
        placed = [resolve_spot(bs, t) for t in a.placed]
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    res = analyze(board, a.seat, placed, w, runs=a.runs, seed=a.seed)
    top = min(a.top, 3) if a.top == 5 else a.top
    print(report(res, top))
    if a.png:
        from .heatmap import draft_picture

        try:
            pic = draft_picture(res, board, title=a.title or a.board, top=top, colours=a.colours.split(",") if a.colours else None)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        pic.save(a.png)
        print(f"\nwrote {a.png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
