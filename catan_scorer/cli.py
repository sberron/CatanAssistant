"""python -m catan_scorer board.json [--top 5] [--png heat.png] [--taken 12 30] [--weights w.yaml]"""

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
    a = ap.parse_args(argv)

    board = Board.load(a.board)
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


if __name__ == "__main__":
    sys.exit(main())
