"""The fixed graph of the base board: 54 settlement spots (vertices) and 72 road edges.

Positions use the same layout as catan_reader.render: a pointy-top hex with
centre (q + r/2, r * sqrt(3)/2) in units of hex spacing. Vertices are found by
listing every hex corner and merging corners that land on the same point.
Vertex ids run in reading order (top to bottom, then left to right).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from catan_reader.board import AXIAL, PORT_SLOTS

R = 1 / math.sqrt(3)  # corner radius when hex spacing is 1
# corner k of a pointy-top hex sits at angle 60k - 90 degrees (k=0 is the top)
CORNER_ANGLES = [60 * k - 90 for k in range(6)]
SIDE_ANGLE = {"E": 0, "NE": -60, "NW": -120, "W": 180, "SW": 120, "SE": 60}


def hex_centre(h: int) -> tuple[float, float]:
    q, r = AXIAL[h]
    return q + r / 2, r * math.sqrt(3) / 2


def _corner(h: int, angle_deg: float) -> tuple[float, float]:
    x, y = hex_centre(h)
    a = math.radians(angle_deg)
    return x + R * math.cos(a), y + R * math.sin(a)


def _key(p: tuple[float, float]) -> tuple[int, int]:
    return round(p[0] * 1000), round(p[1] * 1000)


@dataclass(frozen=True)
class Graph:
    pos: list[tuple[float, float]]  # vertex id -> (x, y)
    hexes: list[tuple[int, ...]]  # vertex id -> touching hex ids (1 to 3)
    neighbours: list[tuple[int, ...]]  # vertex id -> vertices one road away
    edges: list[tuple[int, int]]
    port_of: dict[int, int]  # vertex id -> port id (2 vertices per port)

    def within(self, v: int, roads: int) -> dict[int, int]:
        """Vertices reachable from v by at most `roads` roads -> their road distance."""
        dist = {v: 0}
        frontier = [v]
        for d in range(1, roads + 1):
            nxt = []
            for u in frontier:
                for w in self.neighbours[u]:
                    if w not in dist:
                        dist[w] = d
                        nxt.append(w)
            frontier = nxt
        return dist


def build_graph() -> Graph:
    corners: dict[tuple[int, int], tuple[tuple[float, float], set[int]]] = {}
    hex_corner_keys: list[list[tuple[int, int]]] = []
    for h in range(len(AXIAL)):
        keys = []
        for a in CORNER_ANGLES:
            p = _corner(h, a)
            k = _key(p)
            corners.setdefault(k, (p, set()))[1].add(h)
            keys.append(k)
        hex_corner_keys.append(keys)

    order = sorted(corners, key=lambda k: (k[1], k[0]))
    vid = {k: i for i, k in enumerate(order)}
    pos = [corners[k][0] for k in order]
    hexes = [tuple(sorted(corners[k][1])) for k in order]

    edge_set = set()
    for keys in hex_corner_keys:
        for i in range(6):
            a, b = vid[keys[i]], vid[keys[(i + 1) % 6]]
            edge_set.add((min(a, b), max(a, b)))
    edges = sorted(edge_set)
    nb: list[list[int]] = [[] for _ in pos]
    for a, b in edges:
        nb[a].append(b)
        nb[b].append(a)

    port_of = {}
    for pid, (h, side) in enumerate(PORT_SLOTS):
        for s in (-30, 30):
            port_of[vid[_key(_corner(h, SIDE_ANGLE[side] + s))]] = pid

    return Graph(pos, hexes, [tuple(sorted(n)) for n in nb], edges, port_of)


GRAPH = build_graph()
