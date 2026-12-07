"""Score every settlement spot on a board, overall and per strategy.

Everything is a plain sum of named parts (see weights.yaml), so each score can
be explained by listing its biggest parts.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from catan_reader.board import RESOURCES, Board

from .geometry import GRAPH, Graph

WEIGHTS_FILE = Path(__file__).with_name("weights.yaml")
ROOM_ROADS = 2  # "expansion room" looks this many roads away
ROOM_BEST = 2
BALANCED = "port_balanced"  # ... and counts the best this many spots there


def load_weights(path: str | Path | None = None) -> dict:
    w = yaml.safe_load(Path(path or WEIGHTS_FILE).read_text())
    for s in [w["overall"], *w["strategies"].values()]:
        res = s["resources"]
        mean = sum(res.get(r, 0) for r in RESOURCES) / len(RESOURCES)
        s["resources"] = {r: res.get(r, 0) / mean for r in RESOURCES}
        for k, v in w["base"].items():
            s.setdefault(k, v)
    return w


@dataclass
class Spot:
    vertex: int
    hexes: list[tuple[int, str, int | None]]  # (hex id, resource, number)
    pips: int
    res_pips: dict[str, int]
    distinct: int
    repeats: int
    port: str | None
    room_spots: list[tuple[int, int]]  # (vertex, pips) of the best spots 2 roads away
    legal: bool = True
    room_open: list[float] = field(default_factory=list)  # chance each room spot is still open after the draft
    room_pips: float = 0.0  # pips counted as room (expected pips when the draft model is used)
    strategy: dict[str, float] = field(default_factory=dict)
    parts: dict[str, dict[str, float]] = field(default_factory=dict)  # strategy -> part -> value
    best: str = ""
    score: float = 0.0
    reason: str = ""

    @property
    def name(self) -> str:
        """Human label, e.g. 'ore 8 / wheat 6 / sheep 5'."""
        tiles = sorted(self.hexes, key=lambda t: -_pips(t[2]))
        s = " / ".join(r if n is None else f"{r} {n}" for _, r, n in tiles)
        return s + (f" + {self.port} port" if self.port else "")


def _pips(n):
    from catan_reader.board import PIPS

    return PIPS.get(n, 0) if n else 0


@dataclass
class BoardScores:
    spots: list[Spot]
    scarcity: dict[str, float]  # resource -> pip value multiplier
    res_totals: dict[str, int]  # resource -> pips on the whole board
    weights: dict
    room_cut: tuple[float, float] = (0.0, 99.0)  # board's 25th / 75th percentile of room

    def ranked(self, strategy: str | None = None, legal_only: bool = True) -> list[Spot]:
        key = (lambda s: s.score) if strategy is None else (lambda s: s.strategy[strategy])
        return sorted((s for s in self.spots if s.legal or not legal_only), key=key, reverse=True)

    def top(self, n: int = 5, strategy: str | None = None) -> list[Spot]:
        return self.ranked(strategy)[:n]

    def top_ports(self, n: int = 3) -> list[tuple[int, Spot]]:
        """Best spots that sit on a port, with their overall rank. Port spots touch
        only 1 or 2 hexes, so they rarely reach the overall top 5."""
        r = self.ranked()
        return [(i + 1, s) for i, s in enumerate(r) if s.port][:n]


def blocked_by(taken: list[int], graph: Graph = GRAPH) -> set[int]:
    """Spots ruled out by the distance rule: the taken spots and their neighbours."""
    out = set(taken)
    for v in taken:
        out.update(graph.neighbours[v])
    return out


def score_board(
    board: Board,
    weights: dict | None = None,
    taken: list[int] = (),
    graph: Graph = GRAPH,
    open_prob: dict[int, float] | None = None,
) -> BoardScores:
    """Score every spot. `open_prob` (spot -> chance it is still open when the
    opening draft ends, from catan_scorer.draft) sets expansion room; without it
    room falls back to the greedy guess in weights.yaml (room_assume_taken)."""
    w = weights or load_weights()
    hexes = {h.id: h for h in board.hexes}
    ports = {p.id: p.type for p in board.ports}
    blocked = blocked_by(list(taken), graph)

    totals = {r: 0 for r in RESOURCES}
    for h in board.hexes:
        if h.resource in totals:
            totals[h.resource] += h.pips
    avg = sum(totals.values()) / len(RESOURCES)
    scarcity = {r: (avg / max(totals[r], 1)) ** w["scarcity_power"] for r in RESOURCES}

    pips_at = [sum(hexes[h].pips for h in graph.hexes[v]) for v in range(len(graph.pos))]

    spots = []
    for v in range(len(graph.pos)):
        tiles = [(h, hexes[h].resource, hexes[h].number) for h in graph.hexes[v]]
        res_pips = Counter()
        for _, r, n in tiles:
            if r in totals:
                res_pips[r] += _pips(n)
        nums = Counter(n for _, _, n in tiles if n)
        repeats = sum(c for c in nums.values() if c > 1)
        pid = graph.port_of.get(v)
        spot = Spot(
            vertex=v,
            hexes=tiles,
            pips=sum(res_pips.values()),
            res_pips=dict(res_pips),
            distinct=len(res_pips),
            repeats=repeats,
            port=ports.get(pid) if pid is not None else None,
            room_spots=[],
            legal=v not in blocked,
        )
        for name, s in [("overall", w["overall"]), *w["strategies"].items()]:
            parts = {
                "income": sum(p * s["resources"][r] * scarcity[r] for r, p in res_pips.items()),
                "diversity": s["diversity"] * max(spot.distinct - 1, 0),
                "repeat": s["repeat_number"] * repeats,
                "port": 0.0,
                "room": 0.0,  # filled in below, once the likely draft is known
            }
            if spot.port == "3:1":
                parts["port"] = s["port_3to1"]
            elif spot.port:
                parts["port"] = s["port_2to1"] + s["port_2to1_per_pip"] * res_pips.get(spot.port, 0)
            spot.parts[name] = parts
            spot.strategy[name] = sum(parts.values())

        spots.append(spot)

    # Expansion room: the best spots 2 roads away that are realistically still
    # open when the opening draft ends.
    pre = [s.strategy["overall"] for s in spots]
    order = sorted(range(len(spots)), key=lambda v: -pre[v])
    # settlements already on the board count toward the opening's 8
    others = max(0, w.get("room_assume_taken", 0) - len(taken))
    for spot in spots:
        v = spot.vertex
        near = graph.within(v, ROOM_ROADS)
        ring = [u for u, d in near.items() if d == ROOM_ROADS and u not in blocked]
        if open_prob is not None:
            # draft model: count each spot's pips times its chance to stay open
            exp = sorted(((u, pips_at[u], open_prob.get(u, 0.0)) for u in ring), key=lambda t: -t[1] * t[2])[:ROOM_BEST]
            spot.room_spots = [(u, p) for u, p, _ in exp]
            spot.room_open = [q for _, _, q in exp]
            spot.room_pips = sum(p * q for _, p, q in exp)
        else:
            # fallback: this spot is yours and the others greedily take the best spots left
            gone = set(blocked) | {v, *graph.neighbours[v]}
            picks = 0
            for u in order:
                if picks >= others:
                    break
                if u not in gone:
                    gone |= {u, *graph.neighbours[u]}
                    picks += 1
            cand = [u for u in ring if u not in gone]
            spot.room_spots = sorted(((u, pips_at[u]) for u in cand), key=lambda t: -t[1])[:ROOM_BEST]
            spot.room_open = [1.0] * len(spot.room_spots)
            spot.room_pips = float(sum(p for _, p in spot.room_spots))
        for name, st in [("overall", w["overall"]), *w["strategies"].items()]:
            spot.parts[name]["room"] = st["room"] * spot.room_pips
            spot.strategy[name] = sum(spot.parts[name].values())
        spot.score = spot.strategy.pop("overall")

    # Label: the strategy whose resource weights lift this spot's income most
    # over the neutral weights. No clear lift, or a fed 2:1 port, means
    # ports / balanced.
    for s in spots:
        base = max(s.parts["overall"]["income"], 0.1)
        lift = {k: s.parts[k]["income"] / base for k in w["strategies"] if k != BALANCED}
        k = max(lift, key=lift.get)
        fed_port = s.port and s.port != "3:1" and s.res_pips.get(s.port, 0) >= 4
        s.best = BALANCED if (lift[k] < w["label_min_lift"] or fed_port) else k

    rooms = sorted(s.room_pips for s in spots if s.pips)
    cut = (rooms[len(rooms) // 4], rooms[(3 * len(rooms)) // 4])
    result = BoardScores(spots, scarcity, totals, w, cut)
    for s in spots:
        s.reason = explain(s, result)
    return result


def explain(spot: Spot, bs: BoardScores, strategy: str | None = None) -> str:
    """One line: pips and resources, then the strategy and what stands out."""
    strategy = strategy or spot.best
    label = bs.weights["strategies"][strategy]["label"]
    bits = []
    scarce = [r for r, p in sorted(spot.res_pips.items(), key=lambda t: -t[1]) if p >= 3 and bs.scarcity[r] >= 1.12]
    if scarce:
        bits.append(f"{' and '.join(scarce)} {'is' if len(scarce) == 1 else 'are'} scarce here")
    if spot.port == "3:1":
        bits.append("3:1 port")
    elif spot.port:
        own = spot.res_pips.get(spot.port, 0)
        bits.append(f"2:1 {spot.port} port" + (f" fed by {own} {spot.port} pips here" if own else f" (no {spot.port} here to feed it)"))
    if spot.distinct >= 3:
        bits.append("3 resources")
    if spot.repeats:
        bits.append("repeats a number")
    room = spot.room_pips
    if room > bs.room_cut[1]:
        spots = ", ".join(
            f"{p}-pip" + (f" {q:.0%} open" if q < 0.995 else "") for (_, p), q in zip(spot.room_spots, spot.room_open)
        )
        bits.append(f"strong expansion ({spots} after the draft, 2 roads out)")
    elif room < bs.room_cut[0]:
        bits.append("little room to expand once the draft is done")
    if any(r == "desert" for _, r, _ in spot.hexes):
        bits.append("touches the desert")
    head = f"{spot.pips} pips, best for {label}"
    return head + (": " + ", ".join(bits) if bits else "")


def score_pair(bs: BoardScores, a: int, b: int) -> float:
    """Overall score of two settlements together: the sum of both spots, plus
    the pair adjustments in weights.yaml (a penalty when neither has wheat)."""
    sa, sb = bs.spots[a], bs.spots[b]
    total = sa.score + sb.score
    if "wheat" not in sa.res_pips and "wheat" not in sb.res_pips:
        total += bs.weights.get("pairs", {}).get("no_wheat", 0.0)
    return total


def top_pairs(bs: BoardScores, n: int = 5, graph: Graph = GRAPH) -> list[tuple[float, int, int]]:
    """Best legal pairs (not neighbours, both legal), ignoring opponents."""
    legal = [s.vertex for s in bs.spots if s.legal and s.pips]
    out = [
        (score_pair(bs, a, b), a, b)
        for i, a in enumerate(legal)
        for b in legal[i + 1 :]
        if b not in graph.neighbours[a]
    ]
    return sorted(out, reverse=True)[:n]
