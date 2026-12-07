"""Board model for the base-game Catan board (19 hexes, 9 ports).

Coordinates
-----------
colonist.io draws hexes "pointy-top", in rows of 3, 4, 5, 4, 3. We use axial
coordinates (q, r) with the centre hex at (0, 0); r grows downward and q grows
to the right. Hexes also get a simple id 0..18 in reading order (top row left
to right, then the next row, and so on), which is what the JSON and the
renderer show.

    row 0:        0   1   2
    row 1:      3   4   5   6
    row 2:    7   8   9  10  11
    row 3:     12  13  14  15
    row 4:       16  17  18

Ports sit on a fixed set of 9 coastal edges (the same on every colonist.io
base board); only their types are shuffled. Each port slot is named by the
hex it touches and which side of that hex it is on.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

RESOURCES = ("wood", "brick", "sheep", "wheat", "ore")
TILE_TYPES = RESOURCES + ("desert",)
PORT_TYPES = ("3:1",) + RESOURCES

# Official base-game distribution, used to sanity-check a parsed board.
EXPECTED_TILES = {"wood": 4, "sheep": 4, "wheat": 4, "brick": 3, "ore": 3, "desert": 1}
EXPECTED_NUMBERS = {2: 1, 3: 2, 4: 2, 5: 2, 6: 2, 8: 2, 9: 2, 10: 2, 11: 2, 12: 1}
EXPECTED_PORTS = {"3:1": 4, "wood": 1, "brick": 1, "sheep": 1, "wheat": 1, "ore": 1}

PIPS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}

ROW_LENGTHS = (3, 4, 5, 4, 3)


def _axial_coords() -> list[tuple[int, int]]:
    coords = []
    for row, _ in enumerate(ROW_LENGTHS):
        r = row - 2
        q_min = max(-2, -2 - r)
        q_max = min(2, 2 - r)
        coords.extend((q, r) for q in range(q_min, q_max + 1))
    return coords


AXIAL = _axial_coords()  # index = hex id
HEX_ID = {qr: i for i, qr in enumerate(AXIAL)}

# The 9 port slots, clockwise from the top-left: (hex id, side of that hex).
# Sides of a pointy-top hex: NE, E, SE, SW, W, NW.
PORT_SLOTS = (
    (0, "NW"),
    (1, "NE"),
    (6, "NE"),
    (11, "E"),
    (15, "SE"),
    (17, "SE"),
    (16, "SW"),
    (12, "W"),
    (3, "W"),
)


@dataclass
class Hex:
    id: int
    q: int
    r: int
    resource: str
    number: int | None
    # 0..1, how sure the reader was. Manual edits set this to 1.0.
    confidence: float = 1.0

    @property
    def pips(self) -> int:
        return PIPS.get(self.number, 0) if self.number else 0


@dataclass
class Port:
    id: int
    hex: int
    side: str
    type: str
    confidence: float = 1.0


@dataclass
class Board:
    hexes: list[Hex]
    ports: list[Port]
    source: str | None = None
    notes: list[str] = field(default_factory=list)

    # ---- serialisation -------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "hexes": [asdict(h) for h in self.hexes],
            "ports": [asdict(p) for p in self.ports],
            "notes": list(self.notes),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, d: dict) -> "Board":
        return cls(
            hexes=[Hex(**h) for h in d["hexes"]],
            ports=[Port(**p) for p in d["ports"]],
            source=d.get("source"),
            notes=list(d.get("notes", [])),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Board":
        """Load a board JSON, full or compact (hand-written) form."""
        d = json.loads(Path(path).read_text())
        return cls.from_compact(d, source=str(path)) if "tiles" in d else cls.from_dict(d)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n")

    # ---- compact form, handy for tests and hand-written fixtures ---------
    def compact(self) -> dict:
        """{"tiles": ["wheat 5", ...], "ports": ["3:1", ...]} in id order."""
        tiles = [
            h.resource if h.number is None else f"{h.resource} {h.number}" for h in self.hexes
        ]
        return {"tiles": tiles, "ports": [p.type for p in self.ports]}

    @classmethod
    def from_compact(cls, d: dict, source: str | None = None) -> "Board":
        hexes = []
        for i, s in enumerate(d["tiles"]):
            parts = s.split()
            number = int(parts[1]) if len(parts) > 1 else None
            q, r = AXIAL[i]
            hexes.append(Hex(i, q, r, parts[0], number))
        ports = [Port(i, h, side, t) for i, ((h, side), t) in enumerate(zip(PORT_SLOTS, d["ports"]))]
        return cls(hexes, ports, source=source)

    # ---- checks ----------------------------------------------------------
    def validate(self) -> list[str]:
        """Return a list of problems; empty means the board looks legal.

        A legal parse can still be wrong, but an illegal one is certainly
        wrong, so this is the first thing to look at after a read.
        """
        problems = []
        tiles = Counter(h.resource for h in self.hexes)
        for t, n in EXPECTED_TILES.items():
            if tiles.get(t, 0) != n:
                problems.append(f"expected {n} {t} tiles, found {tiles.get(t, 0)}")
        for t in tiles:
            if t not in EXPECTED_TILES:
                problems.append(f"unknown tile type {t!r}")

        nums = Counter(h.number for h in self.hexes if h.number is not None)
        for n, c in EXPECTED_NUMBERS.items():
            if nums.get(n, 0) != c:
                problems.append(f"expected {c}x number {n}, found {nums.get(n, 0)}")
        for h in self.hexes:
            if h.resource == "desert" and h.number is not None:
                problems.append(f"hex {h.id} is desert but has number {h.number}")
            if h.resource != "desert" and h.number is None:
                problems.append(f"hex {h.id} ({h.resource}) has no number")

        ports = Counter(p.type for p in self.ports)
        for t, n in EXPECTED_PORTS.items():
            if ports.get(t, 0) != n:
                problems.append(f"expected {n} {t} port(s), found {ports.get(t, 0)}")
        return problems

    def low_confidence(self, threshold: float = 0.6) -> list[str]:
        out = [
            f"hex {h.id}: {h.resource} {h.number or ''} ({h.confidence:.2f})".replace(" (", " (", 1)
            for h in self.hexes
            if h.confidence < threshold
        ]
        out += [
            f"port {p.id}: {p.type} ({p.confidence:.2f})" for p in self.ports if p.confidence < threshold
        ]
        return out

    # ---- manual correction ---------------------------------------------
    def apply_fix(self, fix: str) -> None:
        """Apply one correction such as "hex 7 ore 9", "hex 16 desert" or "port 2 wheat".

        Fixes are trusted, so their confidence becomes 1.0.
        """
        parts = fix.lower().replace("=", " ").split()
        if len(parts) < 3 or parts[0] not in ("hex", "port"):
            raise ValueError(f"can't read fix {fix!r}; try 'hex 7 ore 9' or 'port 2 wheat'")
        idx = int(parts[1])
        if parts[0] == "port":
            t = parts[2]
            if t in ("3", "3:1", "any", "generic", "?"):
                t = "3:1"
            if t not in PORT_TYPES:
                raise ValueError(f"unknown port type {parts[2]!r}")
            p = self.ports[idx]
            p.type, p.confidence = t, 1.0
            return
        h = self.hexes[idx]
        for tok in parts[2:]:
            if tok.isdigit():
                n = int(tok)
                if n not in PIPS:
                    raise ValueError(f"{n} is not a valid number token")
                h.number = n
            elif tok in TILE_TYPES:
                h.resource = tok
                if tok == "desert":
                    h.number = None
            else:
                raise ValueError(f"don't know what {tok!r} means in {fix!r}")
        h.confidence = 1.0
