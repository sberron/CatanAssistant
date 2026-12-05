"""Read a colonist.io base-game board from a screenshot.

The method is deliberately simple and explainable:

1. Find the number tokens. They are the only near-white, solid squares of
   their size on the board (port labels are white too, but wide and short).
2. Fit a hex grid to the token centres. That gives the board's position and
   scale, so screenshots can be any crop or zoom. The one grid point with no
   token is the desert.
3. Resource: let the pixels around each hex centre vote for the nearest
   reference tile colour.
4. Number: count the pips under the number (that narrows it to a pair such as
   5/9), then tell the pair apart by the glyph's width (12 vs 2) or by its
   number of holes (9 vs 5, 8 vs 6).
5. Ports: the 9 port positions are fixed relative to the grid; read each
   port's type from the colour of its flag.

Every field gets a confidence, and the result is checked against the official
tile, number and port counts so likely misreads are flagged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .board import AXIAL, HEX_ID, PIPS, PORT_SLOTS, Board, Hex, Port

SQRT3 = math.sqrt(3)

# Background colours of each tile type (RGB), sampled from colonist.io's
# default theme.
TILE_COLORS = {
    "wood": (69, 147, 70),
    "brick": (213, 114, 62),
    "sheep": (152, 180, 57),
    "wheat": (220, 170, 70),
    "ore": (162, 166, 162),
    "desert": (209, 202, 149),
}

# Port flag colours (RGB). "3:1" ports have a blue flag with a "?".
PORT_COLORS = {
    "3:1": (67, 110, 224),
    "wood": (69, 147, 70),
    "brick": (213, 114, 62),
    "sheep": (152, 180, 57),
    "wheat": (220, 170, 70),
    "ore": (162, 166, 162),
}

# Where the hex centre is relative to its number token, in units of the
# hex spacing d (tokens sit a little below the centre).
TOKEN_OFFSET_Y = 0.19

# Port flag centres relative to the board centre, in units of d, in the order
# of PORT_SLOTS. Measured on colonist.io's base map.
PORT_FLAG_POS = (
    (-1.561, -2.80),
    (0.504, -2.80),
    (2.006, -1.93),
    (3.006, -0.21),
    (1.997, 1.52),
    (0.497, 2.39),
    (-1.553, 2.39),
    (-2.556, 0.66),
    (-2.556, -1.07),
)


class ReadError(Exception):
    """The screenshot could not be read as a base-game board."""


@dataclass
class Grid:
    cx: float  # centre-hex token position
    cy: float
    d: float  # distance between neighbouring hex centres

    def token_xy(self, q: int, r: int) -> tuple[float, float]:
        return self.cx + self.d * (q + r / 2), self.cy + self.d * SQRT3 / 2 * r

    def hex_xy(self, q: int, r: int) -> tuple[float, float]:
        x, y = self.token_xy(q, r)
        return x, y - TOKEN_OFFSET_Y * self.d

    def board_xy(self, u: float, v: float) -> tuple[float, float]:
        """A point given in d-units from the board centre."""
        x, y = self.hex_xy(0, 0)
        return x + u * self.d, y + v * self.d


# --------------------------------------------------------------------------
# step 1: tokens


@dataclass
class Token:
    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2


def find_tokens(rgb: np.ndarray) -> list[Token]:
    mx, mn = rgb.max(2).astype(int), rgb.min(2).astype(int)
    mask = ((mn > 198) & (mx - mn < 30)).astype(np.uint8)
    # Fill each white region's holes (the digits and pips) so a token
    # becomes one solid square whatever its number.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 12 or h < 12:
            continue
        if not (0.8 < w / h < 1.25):
            continue
        if cv2.contourArea(c) / (w * h) < 0.8:
            continue
        cands.append(Token(int(x), int(y), int(w), int(h)))
    if not cands:
        raise ReadError("no number tokens found")
    # Tokens are all the same size; keep the dominant size group.
    sizes = np.array([c.w for c in cands])
    best = max(cands, key=lambda c: int(np.sum(np.abs(sizes - c.w) < 0.1 * c.w)))
    return [c for c in cands if abs(c.w - best.w) < 0.15 * best.w]


# --------------------------------------------------------------------------
# step 2: grid


def fit_grid(tokens: list[Token]) -> tuple[Grid, dict[tuple[int, int], Token]]:
    pts = np.array([t.center for t in tokens])
    if len(pts) < 10:
        raise ReadError(f"only found {len(pts)} number tokens; is this a base-game board?")
    dists = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    np.fill_diagonal(dists, np.inf)
    d = float(np.median(dists.min(1)))
    cx, cy = pts.mean(0)

    for _ in range(3):
        rs = np.round((pts[:, 1] - cy) / (d * SQRT3 / 2))
        qs = np.round((pts[:, 0] - cx) / d - rs / 2)
        # least squares for cx, cy, d
        a = np.zeros((2 * len(pts), 3))
        b = np.zeros(2 * len(pts))
        a[0::2, 0] = 1
        a[0::2, 2] = qs + rs / 2
        b[0::2] = pts[:, 0]
        a[1::2, 1] = 1
        a[1::2, 2] = SQRT3 / 2 * rs
        b[1::2] = pts[:, 1]
        (cx, cy, d), *_ = np.linalg.lstsq(a, b, rcond=None)

    grid = Grid(float(cx), float(cy), float(d))
    placed: dict[tuple[int, int], Token] = {}
    for t, q, r in zip(tokens, qs.astype(int), rs.astype(int)):
        x, y = grid.token_xy(q, r)
        tx, ty = t.center
        if math.hypot(tx - x, ty - y) > 0.2 * d:
            continue  # not on the grid
        if (q, r) not in HEX_ID or (q, r) in placed:
            continue
        placed[(q, r)] = t
    return grid, placed


# --------------------------------------------------------------------------
# step 3: resources


def _vote(pixels: np.ndarray, palette: dict[str, tuple]) -> tuple[str, float]:
    names = list(palette)
    if len(pixels) == 0:  # e.g. the spot is cropped out of the screenshot
        return names[0], 0.0
    ref = np.array([palette[n] for n in names], float)
    dist = np.sqrt(((pixels[:, None, :] - ref[None]) ** 2).sum(-1))
    nearest = dist.argmin(1)
    ok = dist.min(1) < 45  # ignore icons, shadows, pieces
    if ok.sum() == 0:
        return names[int(np.bincount(nearest, minlength=len(names)).argmax())], 0.0
    counts = np.bincount(nearest[ok], minlength=len(names))
    order = counts.argsort()[::-1]
    win, second = counts[order[0]], counts[order[1]]
    # confidence: how clearly the winner beat the runner-up, and how much of
    # the sample matched any tile colour at all
    conf = (1 - second / max(win, 1)) * min(1.0, ok.mean() / 0.4)
    return names[order[0]], float(round(conf, 2))


def _disk(rgb: np.ndarray, x: float, y: float, radius: float, exclude=None) -> np.ndarray:
    h, w = rgb.shape[:2]
    x0, x1 = int(max(0, x - radius)), int(min(w, x + radius + 1))
    y0, y1 = int(max(0, y - radius)), int(min(h, y + radius + 1))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = (xx - x) ** 2 + (yy - y) ** 2 <= radius**2
    if exclude is not None:
        ex0, ey0, ex1, ey1 = exclude
        m &= ~((xx >= ex0) & (xx <= ex1) & (yy >= ey0) & (yy <= ey1))
    return rgb[y0:y1, x0:x1][m].astype(float)


def read_resource(rgb: np.ndarray, grid: Grid, q: int, r: int) -> tuple[str, float]:
    x, y = grid.hex_xy(q, r)
    tx, ty = grid.token_xy(q, r)
    half = 0.22 * grid.d
    px = _disk(rgb, x, y, 0.36 * grid.d, exclude=(tx - half, ty - half, tx + half, ty + half))
    return _vote(px, TILE_COLORS)


# --------------------------------------------------------------------------
# step 4: numbers


@dataclass
class Glyph:
    pips: int  # pips counted one by one
    pips_by_width: int  # pips estimated from the width of the pip row
    red: bool
    aspect: float  # width / height of the number's ink
    holes: int


TOKEN_PX = 96  # tokens are rescaled to this size before reading


def analyse_token(rgb: np.ndarray, tok: Token) -> Glyph:
    pad = int(round(tok.w * 0.05))
    crop = rgb[tok.y + pad : tok.y + tok.h - pad, tok.x + pad : tok.x + tok.w - pad]
    crop = cv2.resize(crop, (TOKEN_PX, TOKEN_PX), interpolation=cv2.INTER_CUBIC).astype(int)
    r, g, b = crop[..., 0], crop[..., 1], crop[..., 2]
    # Number ink is dark green, or red for 6 and 8. Requiring green-over-blue
    # keeps out the dark outlines of settlements that overlap a token.
    red_ink = (r > 140) & (g < 110) & (r - g > 60)
    green_ink = (crop.max(2) < 160) & (g > b + 12) & (g >= r)
    ink = red_ink | green_ink
    red = red_ink.sum() > 0.5 * ink.sum()

    n, lab, stats, cents = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    hgt = TOKEN_PX
    small, glyph_ids = [], []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 6:
            continue
        cy = cents[i][1]
        if cy > 0.72 * hgt and h < 0.15 * hgt and w < 0.15 * hgt:
            small.append((i, cy, area))
        elif h > 0.3 * hgt:
            glyph_ids.append(i)
    # Pips sit in one row and are the same size.
    pips = []
    if small:
        my = np.median([c[1] for c in small])
        ma = np.median([c[2] for c in small])
        pips = [c for c in small if abs(c[1] - my) < 0.06 * hgt and 0.4 * ma < c[2] < 2.5 * ma]

    # Second opinion: the pip row's width. At 96px, pips are ~8px wide and
    # ~14.7px apart.
    by_width = 0
    if pips:
        left = min(stats[c[0]][0] for c in pips)
        right = max(stats[c[0]][0] + stats[c[0]][2] for c in pips)
        by_width = int(round((right - left - 8) / 14.7)) + 1

    glyph = np.isin(lab, glyph_ids).astype(np.uint8)
    ys, xs = np.nonzero(glyph)
    aspect = (np.ptp(xs) + 1) / (np.ptp(ys) + 1) if len(xs) else 0.0

    # holes: background regions fully enclosed by the glyph
    holes = 0
    if len(xs):
        sub = glyph[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        sub = np.pad(sub, 1)
        nb, _, bstats, _ = cv2.connectedComponentsWithStats((1 - sub).astype(np.uint8), connectivity=4)
        min_area = 0.004 * sub.size
        holes = sum(1 for i in range(1, nb) if bstats[i][4] > min_area) - 1  # minus the outside
    return Glyph(len(pips), by_width, bool(red), float(aspect), max(0, holes))


def classify_number(gl: Glyph) -> tuple[int | None, float]:
    wide = gl.aspect > 0.95
    by_pips = {1: (2, 12), 2: (3, 11), 3: (4, 10), 4: (5, 9), 5: (6, 8)}
    conf = 1.0
    if gl.pips in by_pips:
        a, b = by_pips[gl.pips]
        if gl.pips == 5:
            n = 8 if gl.holes >= 2 else 6
            if not gl.red:
                conf -= 0.4  # 6 and 8 should be red
        elif gl.pips == 4:
            n = 9 if gl.holes >= 1 else 5
        else:
            n = b if wide else a
        if gl.red and gl.pips != 5:
            conf -= 0.4
        if gl.pips_by_width != gl.pips:
            conf -= 0.3
        return n, conf
    # pip count failed: fall back on colour, width and holes alone
    if gl.red:
        return (8 if gl.holes >= 2 else 6), 0.4
    if wide:
        return None, 0.0
    return (9 if gl.holes >= 1 else 5), 0.2


# --------------------------------------------------------------------------
# step 5: ports


def read_port(rgb: np.ndarray, grid: Grid, slot: int) -> tuple[str, float]:
    u, v = PORT_FLAG_POS[slot]
    x, y = grid.board_xy(u, v)
    px = _disk(rgb, x, y, 0.10 * grid.d)
    return _vote(px, PORT_COLORS)


# --------------------------------------------------------------------------


def load_rgb(path) -> np.ndarray:
    try:
        with Image.open(path) as im:
            return np.array(im.convert("RGB"))
    except (OSError, ValueError) as e:
        raise ReadError(f"can't open image {path}: {e}") from e


def read_board(image, source: str | None = None) -> Board:
    """Read a board from a file path or an RGB numpy array."""
    if not isinstance(image, np.ndarray):
        source = source or str(image)
        image = load_rgb(image)
    rgb = image
    tokens = find_tokens(rgb)
    grid, placed = fit_grid(tokens)
    notes = []

    hexes = []
    for i, (q, r) in enumerate(AXIAL):
        res, rconf = read_resource(rgb, grid, q, r)
        number, nconf = None, 1.0
        tok = placed.get((q, r))
        if tok is None:
            if res != "desert":
                notes.append(f"hex {i}: no number token found but it looks like {res}")
                nconf = 0.0
        else:
            number, nconf = classify_number(analyse_token(rgb, tok))
            if res == "desert":
                notes.append(f"hex {i}: has a number token but looks like desert")
                rconf = min(rconf, 0.3)
        hexes.append(Hex(i, q, r, res, number, round(min(rconf, nconf), 2)))

    ports = []
    for i, (h, side) in enumerate(PORT_SLOTS):
        t, c = read_port(rgb, grid, i)
        ports.append(Port(i, h, side, t, c))

    board = Board(hexes, ports, source=source, notes=notes)
    board.notes += board.validate()
    return board


def debug_grid(image) -> dict:
    """Grid and token details, for tuning."""
    rgb = image if isinstance(image, np.ndarray) else load_rgb(image)
    tokens = find_tokens(rgb)
    grid, placed = fit_grid(tokens)
    return {"grid": grid, "tokens": len(tokens), "placed": len(placed)}
