"""Picture of a scored board: spot heatmap on the left, ranked list on the right."""

from __future__ import annotations

import math

from PIL import Image, ImageDraw

from catan_reader.render import _font, render

from .geometry import GRAPH
from .scorer import BoardScores

# one-hue sequential ramp (light = weak spot, dark = strong spot)
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, MUTED = (25, 25, 25), (95, 95, 95)


def _rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i : i + 2], 16) for i in (1, 3, 5))


def _ramp(t: float) -> tuple[int, int, int]:
    t = min(max(t, 0.0), 1.0) * (len(RAMP) - 1)
    i = min(int(t), len(RAMP) - 2)
    a, b = _rgb(RAMP[i]), _rgb(RAMP[i + 1])
    f = t - i
    return tuple(round(a[k] + (b[k] - a[k]) * f) for k in range(3))


def heatmap(bs: BoardScores, board, size: int = 760, title: str = "", top_n: int = 5, taken=()) -> Image.Image:
    base = render(board, size=size)
    img = Image.blend(base, Image.new("RGB", base.size, (255, 255, 255)), 0.45)
    dr = ImageDraw.Draw(img)
    d = size / 7.2
    cx, cy = size / 2, size / 2 + d * 0.15

    legal = [s for s in bs.spots if s.legal and s.pips > 0]
    lo, hi = min(s.score for s in legal), max(s.score for s in legal)
    top = bs.top(top_n)
    rank = {s.vertex: i + 1 for i, s in enumerate(top)}
    f_rank = _font(int(d * 0.2))
    for s in sorted(legal, key=lambda s: s.score):
        x, y = GRAPH.pos[s.vertex]
        px, py = cx + d * x, cy + d * y
        t = (s.score - lo) / (hi - lo or 1)
        r = d * (0.09 + 0.07 * t) if s.vertex not in rank else d * 0.17
        dr.ellipse([px - r - 2, py - r - 2, px + r + 2, py + r + 2], fill="white")
        dr.ellipse([px - r, py - r, px + r, py + r], fill=_ramp(t))
        if s.vertex in rank:
            dr.text((px, py), str(rank[s.vertex]), font=f_rank, fill="white", anchor="mm")

    # settlements already placed
    for v in taken:
        x, y = GRAPH.pos[v]
        px, py = cx + d * x, cy + d * y
        r = d * 0.14
        dr.rectangle([px - r, py - r, px + r, py + r], fill=(40, 40, 40), outline="white", width=2)

    # colour key
    kx, ky, kw = 20, size - 34, 180
    for i in range(kw):
        dr.line([(kx + i, ky), (kx + i, ky + 10)], fill=_ramp(i / (kw - 1)))
    f_key = _font(13)
    dr.text((kx, ky + 14), f"weaker ({lo:.0f})", font=f_key, fill=INK)
    dr.text((kx + kw, ky + 14), f"stronger ({hi:.0f})", font=f_key, fill=INK, anchor="ra")

    # ranked list panel
    panel_w = 640
    out = Image.new("RGB", (size + panel_w, size + 400), "white")
    out.paste(img, (0, 0))
    dr = ImageDraw.Draw(out)
    f_h, f_b, f_s = _font(22), _font(16), _font(14)
    x0, y = size + 20, 18
    if title:
        dr.text((x0, y), title, font=f_h, fill=INK)
        y += 34
    dr.text((x0, y), "Top spots (numbers on the map)", font=f_b, fill=INK)
    y += 26
    for i, s in enumerate(top, 1):
        dr.text((x0, y), f"{i}. {s.name}   score {s.score:.1f}", font=f_b, fill=INK)
        y += 21
        for line in _wrap(s.reason, 78):
            dr.text((x0 + 22, y), line, font=f_s, fill=MUTED)
            y += 18
        y += 6
    y += 4
    dr.text((x0, y), "Best port spots (overall rank)", font=f_b, fill=INK)
    y += 24
    for rank, s in bs.top_ports(3):
        dr.text((x0 + 22, y), f"#{rank} {s.name}  ({s.score:.1f})", font=f_s, fill=INK)
        y += 17
        for line in _wrap(s.reason, 76):
            dr.text((x0 + 40, y), line, font=f_s, fill=MUTED)
            y += 17
        y += 3
    y += 10
    dr.text((x0, y), "Best 3 per strategy", font=f_b, fill=INK)
    y += 24
    for k, cfg in bs.weights["strategies"].items():
        dr.text((x0, y), cfg["label"], font=f_s, fill=INK)
        y += 18
        for s in bs.top(3, k):
            dr.text((x0 + 22, y), f"{s.name}  ({s.strategy[k]:.1f})", font=f_s, fill=MUTED)
            y += 17
        y += 6
    y += 4
    sc = ", ".join(f"{r} {bs.res_totals[r]} pips" for r in sorted(bs.res_totals, key=bs.res_totals.get))
    for line in _wrap("Board supply (scarcest first): " + sc, 80):
        dr.text((x0, y), line, font=f_s, fill=MUTED)
        y += 18
    return out.crop((0, 0, out.width, max(size, y + 16)))


def _wrap(text: str, width: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        if len(cur) + len(word) + 1 > width and cur:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    return lines + ([cur] if cur else [])


def draft_picture(res, board, size: int = 760, title: str = "", top: int = 3, colours=None) -> Image.Image:
    """Board with placed settlements (squares, by seat), your top placements
    (dark circles: 1, 2, 3; a pair shares its number), and each rival's
    likely next spots (small seat-coloured dots with chance), plus the report.
    `colours`: 4 colonist.io colour names in seat order (see colours.py)."""
    from .colours import seat_colours, text_on
    from .draft import SNAKE, report, top_plans

    SEAT_COLOURS = seat_colours(colours)

    base = render(board, size=size)
    img = Image.blend(base, Image.new("RGB", base.size, (255, 255, 255)), 0.5)
    dr = ImageDraw.Draw(img)
    d = size / 7.2
    cx, cy = size / 2, size / 2 + d * 0.15

    def at(v):
        x, y = GRAPH.pos[v]
        return cx + d * x, cy + d * y

    f_s, f_m = _font(int(d * 0.13)), _font(int(d * 0.2))
    # rivals' likely next spots: one small list per spot, below it, one line
    # per seat (dot + chance), so labels for the same spot never overlap
    rivals: dict[int, list[tuple[int, float]]] = {}
    for s in res.seats:
        for v, q in s.likely[:2]:
            rivals.setdefault(v, []).append((s.seat, q))
    f_p = _font(int(d * 0.12))
    for v, items in rivals.items():
        px, py = at(v)
        for i, (seat, q) in enumerate(sorted(items)):
            y = py + d * (0.27 + 0.15 * i)
            r = d * 0.05
            dr.ellipse([px - d * 0.1 - r, y - r, px - d * 0.1 + r, y + r], fill=SEAT_COLOURS[seat], outline="white")
            dr.text((px - d * 0.03, y), f"{q:.0%}", font=f_p, fill="white", anchor="lm", stroke_width=2, stroke_fill=(30, 30, 30))
    # your top placements
    mine = [v for k, v in enumerate(res.placed) if SNAKE[k] == res.seat]
    left = [k for k in range(len(SNAKE)) if SNAKE[k] == res.seat and k >= len(res.placed)]
    pair_now = len(left) == 2 and left[1] == left[0] + 1  # both picks back to back: show the pair
    labels: dict[int, list[str]] = {}
    for i, p in enumerate(top_plans(res, top), 1):
        for v in [p.first, p.best_partner] if pair_now else [p.first]:
            labels.setdefault(v, []).append(str(i))
    for v, ls in labels.items():
        px, py = at(v)
        r = d * (0.17 if len(ls) == 1 else 0.22)
        dr.ellipse([px - r - 2, py - r - 2, px + r + 2, py + r + 2], fill="white")
        dr.ellipse([px - r, py - r, px + r, py + r], fill=(14, 61, 126))
        dr.text((px, py), ",".join(ls), font=f_m if len(ls) == 1 else f_s, fill="white", anchor="mm")
    # placed settlements
    for k, v in enumerate(res.placed):
        px, py = at(v)
        r = d * 0.14
        c = SEAT_COLOURS[SNAKE[k]]
        dr.rectangle([px - r, py - r, px + r, py + r], fill=c, outline="white", width=2)
        dr.text((px, py), str(SNAKE[k]), font=f_m, fill=text_on(c), anchor="mm")
    # key
    f_key = _font(14)
    ky = size - 64
    dr.text((20, ky), "squares: placed (seat no.)   dark circles: your top 3" + (" pairs" if pair_now else " next picks"), font=f_key, fill=INK)
    x = 20
    dr.text((x, ky + 20), "rivals' likely next:", font=f_key, fill=INK)
    x += 140
    for s in res.seats:
        dr.ellipse([x, ky + 22, x + 12, ky + 34], fill=SEAT_COLOURS[s.seat], outline=(90, 90, 90))
        dr.text((x + 16, ky + 20), f"seat {s.seat}", font=f_key, fill=INK)
        x += 75

    panel_w = 700
    text = report(res, top)
    lines = []
    for raw in text.split("\n"):
        indent = len(raw) - len(raw.lstrip())
        wrapped = _wrap(raw, 84 - indent) or [""]
        lines += [(" " * indent if j == 0 else " " * (indent + 2)) + t for j, t in enumerate(wrapped)]
    h = max(size, 60 + 19 * len(lines))
    out = Image.new("RGB", (size + panel_w, h), "white")
    out.paste(img, (0, 0))
    dr = ImageDraw.Draw(out)
    y = 18
    if title:
        dr.text((size + 20, y), title, font=_font(22), fill=INK)
        y += 34
    f_b = _font(15)
    for ln in lines:
        bold = ln and not ln.startswith(" ")
        dr.text((size + 20 + 7 * (len(ln) - len(ln.lstrip())), y), ln.strip(), font=f_b, fill=INK if bold else MUTED)
        y += 19
    return out
