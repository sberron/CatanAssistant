"""Draw a parsed board as a clean diagram, to check a read at a glance."""

from __future__ import annotations

import math

from PIL import Image, ImageDraw, ImageFont

from .board import AXIAL, PIPS, Board

FILL = {
    "wood": (46, 125, 50),
    "brick": (206, 98, 48),
    "sheep": (139, 195, 74),
    "wheat": (240, 190, 60),
    "ore": (150, 155, 160),
    "desert": (222, 208, 160),
}
PORT_FILL = {"3:1": (66, 110, 220), **FILL}
SIDE_ANGLE = {"E": 0, "NE": -60, "NW": -120, "W": 180, "SW": 120, "SE": 60}
SEA = (40, 92, 150)
LOW = (230, 30, 30)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def render(board: Board, size: int = 700, flag_below: float = 0.6, show_ids: bool = False) -> Image.Image:
    d = size / 7.2  # hex spacing in px
    rad = d / math.sqrt(3)  # hex corner radius
    cx, cy = size / 2, size / 2 + d * 0.15
    img = Image.new("RGB", (size, int(size * 1.0)), SEA)
    dr = ImageDraw.Draw(img)
    f_num, f_small, f_id = _font(int(d * 0.3)), _font(int(d * 0.14)), _font(int(d * 0.13))

    def centre(i):
        q, r = AXIAL[i]
        return cx + d * (q + r / 2), cy + d * math.sqrt(3) / 2 * r

    # ports first so hexes draw over the piers
    for p in board.ports:
        hx, hy = centre(p.hex)
        a = math.radians(SIDE_ANGLE[p.side])
        px, py = hx + d * 1.05 * math.cos(a), hy + d * 1.05 * math.sin(a)
        for s in (-30, 30):  # piers to the edge's two corners
            ca = a + math.radians(s)
            dr.line([(px, py), (hx + rad * math.cos(ca), hy + rad * math.sin(ca))], fill=(150, 110, 70), width=4)
        pr = d * 0.3
        outline = LOW if p.confidence < flag_below else (255, 255, 255)
        dr.ellipse([px - pr, py - pr, px + pr, py + pr], fill=PORT_FILL.get(p.type, (0, 0, 0)), outline=outline, width=3)
        label = "3:1" if p.type == "3:1" else f"2:1\n{p.type}"
        dr.multiline_text((px, py), label, font=f_small, fill="white", anchor="mm", align="center")

    for h in board.hexes:
        x, y = centre(h.id)
        pts = [(x + rad * math.cos(math.radians(60 * k - 90)), y + rad * math.sin(math.radians(60 * k - 90))) for k in range(6)]
        low = h.confidence < flag_below
        dr.polygon(pts, fill=FILL.get(h.resource, (0, 0, 0)), outline=LOW if low else (250, 240, 210), width=5 if low else 3)
        dr.text((x, y - rad * 0.62), h.resource, font=f_id, fill=(30, 30, 30), anchor="mm")
        if show_ids:
            dr.text((x - rad * 0.55, y + rad * 0.45), str(h.id), font=f_id, fill=(60, 60, 60), anchor="mm")
        if h.number is not None:
            tr = d * 0.22
            dr.ellipse([x - tr, y - tr, x + tr, y + tr], fill=(245, 240, 225))
            col = (200, 30, 30) if h.number in (6, 8) else (20, 20, 20)
            dr.text((x, y - tr * 0.15), str(h.number), font=f_num, fill=col, anchor="mm")
            n = PIPS[h.number]
            for k in range(n):
                px = x + (k - (n - 1) / 2) * tr * 0.22
                dr.ellipse([px - 2, y + tr * 0.62 - 2, px + 2, y + tr * 0.62 + 2], fill=col)
        if low:
            dr.text((x + rad * 0.5, y + rad * 0.45), "?", font=f_num, fill=LOW, anchor="mm")
    return img


def side_by_side(screenshot: Image.Image, board: Board, height: int = 700, show_ids: bool = False) -> Image.Image:
    """Screenshot on the left, the parsed board on the right."""
    shot = screenshot.convert("RGB")
    shot = shot.resize((int(shot.width * height / shot.height), height))
    drawn = render(board, size=height, show_ids=show_ids)
    out = Image.new("RGB", (shot.width + drawn.width + 20, height), (255, 255, 255))
    out.paste(shot, (0, 0))
    out.paste(drawn, (shot.width + 20, 0))
    return out
