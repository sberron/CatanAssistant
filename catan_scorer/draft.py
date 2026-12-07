"""Opponent / draft model (milestone 3).

The opening is a snake draft of 8 settlements: seats 1, 2, 3, 4, then 4, 3, 2, 1.
This module predicts what the other three seats take and picks your
settlements against those predictions.

How it works, in plain steps (all knobs are in weights.yaml under `draft`):

1. Pickers. Each opponent is one of a few simple pickers ("profiles"):
   greedy (most pips), "typical online player" (pips plus a soft spot for 6/8
   and wheat), and one per strategy in weights.yaml. A picker scores every
   open spot and chooses at random, leaning hard toward its best spots
   (softmax with a temperature). For its second settlement it also likes
   resources its first one lacks.
2. Reading the seats. Every opponent starts as an even mix of pickers. Each
   settlement a seat has already placed shifts its mix toward the pickers
   that would likely have chosen it (Bayes' rule).
3. Rollouts. Play the rest of the draft a few hundred times with pickers
   drawn from each seat's mix. That gives, for every spot, the chance it is
   still open at your next pick and when the draft ends.
4. Your picks. For each strong candidate spot, take it in every rollout, let
   the opponents pick until your next turn, then take the best partner still
   open. A candidate's value is the average pair score over the rollouts.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from catan_reader.board import RESOURCES, Board

from .geometry import GRAPH, Graph
from .scorer import BALANCED, BoardScores, Spot, blocked_by, load_weights, score_board, score_pair

SNAKE = (1, 2, 3, 4, 4, 3, 2, 1)  # seat that makes each of the 8 opening picks


def my_pick_indexes(seat: int) -> list[int]:
    return [k for k, s in enumerate(SNAKE) if s == seat]


# ---------------------------------------------------------------------------
# pickers


def profile_values(bs: BoardScores, cfg: dict) -> dict[str, np.ndarray]:
    """Each picker's value for each spot, scaled so the board's best spot is
    worth `scale` (about a pip scale, so one temperature fits all pickers).
    Expansion room is left out: pickers judge what a spot makes."""
    n = len(bs.spots)
    out: dict[str, np.ndarray] = {}
    pips = np.array([s.pips for s in bs.spots], float)
    red = np.array([sum(1 for _, _, num in s.hexes if num in (6, 8)) for s in bs.spots], float)
    wheat = np.array([1.0 if "wheat" in s.res_pips else 0.0 for s in bs.spots])
    t = cfg["typical"]
    for name in cfg["mix"]:
        if name == "greedy":
            v = pips.copy()
        elif name == "typical":
            v = pips + t["red_number"] * red + t["wheat"] * wheat
        else:  # a strategy from weights.yaml
            v = np.array([sum(x for k, x in s.parts[name].items() if k != "room") for s in bs.spots])
        v = np.maximum(v, 0.0)
        out[name] = v * (cfg["scale"] / max(v.max(), 1e-9)) if n else v
    return out


@dataclass
class Model:
    bs: BoardScores
    cfg: dict
    values: dict[str, np.ndarray]
    res_sets: list[frozenset]
    graph: Graph = GRAPH

    @property
    def profiles(self) -> list[str]:
        return list(self.values)

    def pick_probs(self, profile: str, open_mask: np.ndarray, first: int | None) -> np.ndarray:
        """Chance that `profile` picks each spot, given which spots are open and
        the seat's first settlement (None if this is its first)."""
        v = self.values[profile].copy()
        if first is not None:
            have = self.res_sets[first]
            v += self.cfg["second_new_resource"] * np.array([len(r - have) for r in self.res_sets])
        v = np.where(open_mask, v, -np.inf)
        z = (v - v[open_mask].max()) / self.cfg["temperature"]
        p = np.exp(z)
        return p / p.sum()

    def open_mask(self, taken) -> np.ndarray:
        m = np.array([s.pips > 0 for s in self.bs.spots])
        for v in blocked_by(list(taken), self.graph):
            m[v] = False
        return m


def build_model(bs: BoardScores, weights: dict, graph: Graph = GRAPH) -> Model:
    cfg = weights["draft"]
    res_sets = [frozenset(s.res_pips) for s in bs.spots]
    return Model(bs, cfg, profile_values(bs, cfg), res_sets, graph)


def read_seats(model: Model, placed: list[int]) -> dict[int, dict[str, float]]:
    """Each seat's mix of pickers after seeing the settlements it placed.
    `placed` lists settlements in the order they were placed."""
    mix0 = model.cfg["mix"]
    total = sum(mix0.values())
    post = {seat: {p: mix0[p] / total for p in mix0} for seat in (1, 2, 3, 4)}
    first: dict[int, int] = {}
    for k, v in enumerate(placed):
        seat = SNAKE[k]
        mask = model.open_mask(placed[:k])
        like = {p: model.pick_probs(p, mask, first.get(seat))[v] for p in mix0}
        z = sum(post[seat][p] * like[p] for p in mix0)
        if z > 0:
            post[seat] = {p: post[seat][p] * like[p] / z for p in mix0}
        first.setdefault(seat, v)
    return post


# ---------------------------------------------------------------------------
# rollouts


def _simulate(model, rng, taken, firsts, profile_of, start, stop, me, my_pick=None, log=None):
    """Play picks start..stop-1 (indexes into SNAKE), changing `taken` and
    `firsts` in place. My own picks call `my_pick(taken, firsts)`."""
    for k in range(start, stop):
        seat = SNAKE[k]
        mask = model.open_mask(taken)
        if not mask.any():
            return
        if seat == me:
            v = my_pick(taken, firsts)
        else:
            p = model.pick_probs(profile_of[seat], mask, firsts.get(seat))
            v = int(rng.choice(len(p), p=p))
        taken.append(v)
        firsts.setdefault(seat, v)
        if log is not None:
            log.append((k, seat, v))


def _sample_profiles(model, rng, mixes, me):
    out = {}
    for seat, mix in mixes.items():
        if seat == me:
            continue
        names = list(mix)
        out[seat] = names[rng.choice(len(names), p=np.array([mix[n] for n in names]))]
    return out


def _my_greedy(bs: BoardScores, model: Model, me: int):
    """A stand-in for your own picks in the baseline rollouts: best spot, then
    best partner for it."""

    def pick(taken, firsts):
        mask = model.open_mask(taken)
        legal = np.flatnonzero(mask)
        if me in firsts:
            a = firsts[me]
            return int(max(legal, key=lambda b: score_pair(bs, a, int(b))))
        return int(max(legal, key=lambda v: bs.spots[v].score))

    return pick


@dataclass
class Baseline:
    open_end: dict[int, float]  # spot -> chance still open when the draft ends
    takes: dict[int, Counter]  # seat -> spot -> times taken (opponent picks still to come)
    rival_pips: dict[str, float]  # resource -> pips the three opponents end up producing together
    runs: int


def baseline(model: Model, placed: list[int], me: int, mixes, n: int, rng) -> Baseline:
    pick = _my_greedy(model.bs, model, me)
    still_open = Counter()
    takes: dict[int, Counter] = defaultdict(Counter)
    res = Counter()
    for _ in range(n):
        taken, firsts = list(placed), {}
        for k, v in enumerate(placed):
            firsts.setdefault(SNAKE[k], v)
        prof = _sample_profiles(model, rng, mixes, me)
        log = []
        _simulate(model, rng, taken, firsts, prof, len(placed), len(SNAKE), me, pick, log)
        for v in np.flatnonzero(model.open_mask(taken)):
            still_open[int(v)] += 1
        for _, seat, v in log:
            if seat != me:
                takes[seat][v] += 1
        for k, v in enumerate(taken):
            if SNAKE[k] != me:
                for r, p in model.bs.spots[v].res_pips.items():
                    res[r] += p
    rivals = {r: res[r] / n for r in RESOURCES}
    return Baseline({v: still_open[v] / n for v in range(len(model.bs.spots))}, dict(takes), rivals, n)


# ---------------------------------------------------------------------------
# recommendations


@dataclass
class Plan:
    first: int  # the spot you take now (or your second settlement, if you have one)
    partner: Counter  # your other settlement -> times it was the best partner
    value: float  # average pair score over the rollouts where `first` was open
    available: float  # chance `first` is still open at your pick
    runs: int
    denies: Counter = field(default_factory=Counter)  # seat -> times it took `first` when you didn't

    @property
    def best_partner(self) -> int:
        return self.partner.most_common(1)[0][0]

    def partner_share(self, v: int) -> float:
        return self.partner[v] / max(sum(self.partner.values()), 1)


def evaluate(model: Model, placed: list[int], me: int, mixes, n: int, rng, candidates: int) -> list[Plan]:
    """Value of each strong candidate for your next pick, against sampled drafts."""
    bs = model.bs
    mine = [v for k, v in enumerate(placed) if SNAKE[k] == me]
    picks = my_pick_indexes(me)
    left = [k for k in picks if k >= len(placed)]
    if not left:
        return []
    nxt = left[0]
    later = left[1] if len(left) > 1 else None

    # candidates: strongest legal spots now (by spot score, or pair score with your first)
    mask_now = model.open_mask(placed)
    legal = [int(v) for v in np.flatnonzero(mask_now)]
    if mine:
        key = lambda v: score_pair(bs, mine[0], v)  # noqa: E731
    else:
        key = lambda v: bs.spots[v].score  # noqa: E731
    cands = sorted(legal, key=key, reverse=True)[:candidates]

    plans = {c: Plan(c, Counter(), 0.0, 0.0, 0) for c in cands}
    seen = Counter()
    taker = defaultdict(Counter)  # spot -> seat -> times an opponent took it after your pick
    for _ in range(n):
        taken, firsts = list(placed), {}
        for k, v in enumerate(placed):
            firsts.setdefault(SNAKE[k], v)
        prof = _sample_profiles(model, rng, mixes, me)
        _simulate(model, rng, taken, firsts, prof, len(placed), nxt, me)  # opponents before you
        mask = model.open_mask(taken)
        for c in cands:
            if not mask[c]:
                continue
            seen[c] += 1
            plan = plans[c]
            if mine:
                b, val = mine[0], score_pair(bs, mine[0], c)
                t2, f2, log = taken + [c], dict(firsts), []
                f2.setdefault(me, c)
                _simulate(model, rng, t2, f2, prof, nxt + 1, len(SNAKE), me, None, log)
            else:
                t2, f2, log = taken + [c], dict(firsts), []
                f2.setdefault(me, c)
                _simulate(model, rng, t2, f2, prof, nxt + 1, later, me, None, log)
                m2 = model.open_mask(t2)
                opts = [int(v) for v in np.flatnonzero(m2)]
                b = max(opts, key=lambda v: score_pair(bs, c, v)) if opts else c
                val = score_pair(bs, c, b) if opts else bs.spots[c].score
                t2.append(b)
                f3 = dict(f2)
                _simulate(model, rng, t2, f3, prof, later + 1, len(SNAKE), me, None, log)
            plan.partner[b] += 1
            plan.value += val
            for _, seat, v in log:
                if seat != me:
                    taker[v][seat] += 1
    out = []
    for c, plan in plans.items():
        if not seen[c]:
            continue
        plan.value /= seen[c]
        plan.available = seen[c] / n
        plan.runs = seen[c]
        # who takes this spot when you go elsewhere instead
        others = sum(seen[d] for d in cands if d != c)
        plan.denies = Counter({s: t / max(others, 1) for s, t in taker[c].items()})
        out.append(plan)
    out.sort(key=lambda p: p.value, reverse=True)
    return out


# ---------------------------------------------------------------------------
# the whole analysis


@dataclass
class SeatRead:
    seat: int
    placed: list[int]
    style: list[tuple[str, float]]  # likeliest pickers, best first
    likely: list[tuple[int, float]]  # spots it likely takes from here on, with chance
    heavy: list[str]  # resources it likely ends up long in


@dataclass
class DraftResult:
    seat: int
    placed: list[int]
    bs: BoardScores
    plans: list[Plan]
    seats: list[SeatRead]
    base: Baseline
    model: Model


def analyze(
    board: Board,
    seat: int,
    placed: list[int] = (),
    weights: dict | None = None,
    runs: int | None = None,
    seed: int = 0,
    graph: Graph = GRAPH,
) -> DraftResult:
    """Read the seats, run the draft, and rank your next pick.

    `placed` lists settlements already on the board in the order they were
    placed (so pick 1 is seat 1's, pick 4 is seat 4's, and so on)."""
    w = weights or load_weights()
    placed = list(placed)
    if len(placed) > len(SNAKE):
        raise ValueError("at most 8 opening settlements")
    cfg = w["draft"]
    n = runs or cfg["runs"]
    rng = np.random.default_rng(seed)

    # 1. pickers judge spots without expansion room, so any room guess will do here
    model = build_model(score_board(board, w, taken=placed, graph=graph), w, graph)
    mixes = read_seats(model, placed)
    # 2. baseline draft -> how likely each spot is still open at the end -> room
    base = baseline(model, placed, seat, mixes, n, rng)
    bs = score_board(board, w, taken=placed, graph=graph, open_prob=base.open_end)
    model = build_model(bs, w, graph)
    base = baseline(model, placed, seat, mixes, n, rng)  # again, with your own picks using real room
    # 3. your next pick
    plans = evaluate(model, placed, seat, mixes, n, rng, cfg["candidates"])

    seats = []
    for s in (1, 2, 3, 4):
        if s == seat:
            continue
        own = [v for k, v in enumerate(placed) if SNAKE[k] == s]
        style = sorted(mixes[s].items(), key=lambda t: -t[1])[:2]
        likely = [(v, c / n) for v, c in base.takes.get(s, Counter()).most_common(3)]
        res = Counter()
        for v in own:
            res.update(bs.spots[v].res_pips)
        for v, c in base.takes.get(s, Counter()).items():
            for r, p in bs.spots[v].res_pips.items():
                res[r] += p * c / n
        heavy = [r for r, _ in res.most_common(2)]
        seats.append(SeatRead(s, own, style, likely, heavy))
    return DraftResult(seat, placed, bs, plans, seats, base, model)


# ---------------------------------------------------------------------------
# words


def profile_label(w: dict, name: str) -> str:
    if name == "greedy":
        return "most pips"
    if name == "typical":
        return "typical online (6/8 and wheat)"
    return w["strategies"][name]["label"]


def pair_label(bs: BoardScores, spots: list[Spot]) -> str:
    """Strategy the pair suits best, by the same rule as single spots."""
    w = bs.weights
    res = Counter()
    for s in spots:
        res.update(s.res_pips)

    def income(name):
        r = w["overall"]["resources"] if name == "overall" else w["strategies"][name]["resources"]
        return sum(p * r[k] * bs.scarcity[k] for k, p in res.items())

    base = max(income("overall"), 0.1)
    lift = {k: income(k) / base for k in w["strategies"] if k != BALANCED}
    k = max(lift, key=lift.get)
    fed = any(s.port and s.port != "3:1" and res.get(s.port, 0) >= 4 for s in spots)
    return w["strategies"][BALANCED if (lift[k] < w["label_min_lift"] or fed) else k]["label"]


def rival_gap(res: DraftResult) -> str | None:
    """The resource the opponents will likely produce least, if clearly least
    (under 75% of their average)."""
    rp = res.base.rival_pips
    r = min(rp, key=rp.get)
    return r if rp[r] < 0.75 * sum(rp.values()) / len(rp) else None


def top_plans(res: DraftResult, n: int = 3) -> list[Plan]:
    """Best plans, skipping a pair already listed the other way round."""
    out, seen = [], set()
    mine = [v for k, v in enumerate(res.placed) if SNAKE[k] == res.seat]
    for p in res.plans:
        key = frozenset((p.first, mine[0] if mine else p.best_partner))
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
        if len(out) == n:
            break
    return out


def plan_lines(res: DraftResult, plan: Plan) -> dict:
    """Pips, resources, strategy and a one-line reason for a plan."""
    bs, me = res.bs, res.seat
    mine = [v for k, v in enumerate(res.placed) if SNAKE[k] == me]
    a = bs.spots[plan.first]
    other = bs.spots[mine[0]] if mine else bs.spots[plan.best_partner]
    pair = [a, other]
    res_p = Counter()
    for s in pair:
        res_p.update(s.res_pips)
    resources = ", ".join(f"{r} {p}" for r, p in res_p.most_common())
    bits = []
    missing = [r for r in RESOURCES if r not in res_p]
    if not missing:
        bits.append("all 5 resources")
    elif len(missing) == 1:
        bits.append(f"everything but {missing[0]}")
    scarce = [r for r in RESOURCES if res_p.get(r, 0) >= 4 and bs.scarcity[r] >= 1.12]
    if scarce:
        bits.append(f"holds scarce {' and '.join(scarce)}")
    if plan.denies:
        s, p = plan.denies.most_common(1)[0]
        if p >= 0.25:
            bits.append(f"seat {s} takes it {p:.0%} of the time if you don't")
    if plan.available < 0.95:
        bits.append(f"open at your pick {plan.available:.0%} of drafts")
    gap = rival_gap(res)
    if gap and res_p.get(gap, 0) >= 4:
        bits.append(f"rivals will be short of {gap}")
    for s in pair:
        if s.port:
            bits.append(f"{s.port} port")
    for s in pair:
        if s.room_pips > bs.room_cut[1]:
            bits.append("room to expand")
            break
    return {
        "pips": f"{a.pips} + {other.pips} = {a.pips + other.pips}",
        "resources": resources,
        "strategy": pair_label(bs, pair),
        "reason": "; ".join(bits) or "solid numbers",
    }


def resolve_spot(bs: BoardScores, text: str) -> int:
    """A spot from its id ("31") or its tiles ("brick5+ore9+brick10",
    "wheat8/sheep5/wheat10"); a port spot can name just its tiles."""
    text = text.strip().lower()
    if text.isdigit():
        return int(text)
    import re

    toks = [t for t in re.split(r"[+/,\s]+", text) if t]
    want = []
    for t in toks:
        m = re.fullmatch(r"([a-z]+)\s*(\d*)", t)
        if not m:
            raise ValueError(f"can't read tile '{t}' in '{text}'")
        want.append((m.group(1), int(m.group(2)) if m.group(2) else None))

    def matches(s: Spot) -> bool:
        tiles = list(s.hexes)
        for r, n in want:
            hit = next((x for x in tiles if x[1] == r and (n is None or x[2] == n)), None)
            if hit is None:
                return False
            tiles.remove(hit)
        return True

    hits = [s for s in bs.spots if matches(s)]
    exact = [s for s in hits if len(s.hexes) == len(want)]
    hits = exact or hits
    if len(hits) != 1:
        found = "; ".join(f"{s.vertex}: {s.name}" for s in hits[:6]) or "none"
        raise ValueError(f"'{text}' matches {len(hits)} spots ({found}); add a tile or use the spot id")
    return hits[0].vertex


def report(res: DraftResult, top: int = 3) -> str:
    """The text answer: top placements, then a read of the other seats."""
    bs, w, me = res.bs, res.bs.weights, res.seat
    k = len(res.placed)
    mine = [v for i, v in enumerate(res.placed) if SNAKE[i] == me]
    left = [i for i in my_pick_indexes(me) if i >= k]
    lines = []
    if not left:
        lines.append(f"Seat {me}: both your settlements are down.")
    else:
        nxt = left[0]
        between = (left[1] - nxt - 1) if len(left) > 1 else 0
        head = f"Seat {me}, pick {nxt + 1} of 8 ({k} placed)."
        if nxt > k:
            head += f" {nxt - k} more pick{'s' if nxt - k > 1 else ''} before yours."
        if len(left) == 2:
            head += " Your two picks are back to back." if between == 0 else f" {between} rival picks between your two."
        lines += [head, ""]
        if nxt > k:
            lines.append(f"Top {top} placements (in order: take the first still open at your turn)")
        else:
            lines.append(f"Top {top} placements")
        for i, p in enumerate(top_plans(res, top), 1):
            d = plan_lines(res, p)
            a = bs.spots[p.first]
            if mine:
                lines.append(f"{i}. {a.name}   [spot {a.vertex}]  (with your {bs.spots[mine[0]].name})")
            elif len(left) == 2 and between == 0:
                b = bs.spots[p.best_partner]
                lines.append(f"{i}. {a.name}  +  {b.name}   [spots {a.vertex}, {b.vertex}]")
            else:
                alts = [v for v, _ in p.partner.most_common(3)]
                then = ", or ".join(f"{bs.spots[v].name} ({p.partner_share(v):.0%})" for v in alts[:2])
                lines.append(f"{i}. {a.name}   [spot {a.vertex}]")
                lines.append(f"   second settlement, best still open: {then} of drafts")
            lines.append(f"   Pips {d['pips']} | {d['resources']} | {d['strategy']}")
            lines.append(f"   Why: {d['reason']}")
    lines += ["", "The other seats"]
    for s in res.seats:
        placed = ", ".join(bs.spots[v].name for v in s.placed)
        style = " or ".join(f"{profile_label(w, n)} {q:.0%}" for n, q in s.style)
        style = f"plays like {style}" if s.placed else "no read yet"
        head = f"Seat {s.seat}" + (f" (placed {placed})" if placed else "")
        lines.append(f"{head}: {style}; likely ends up heavy in {' and '.join(s.heavy)}.")
        if s.likely:
            lines.append("   likely picks: " + "; ".join(f"{bs.spots[v].name} ({q:.0%})" for v, q in s.likely))
    rp = res.base.rival_pips
    lines.append(
        "Rivals' likely production (pips): " + ", ".join(f"{r} {rp[r]:.0f}" for r in sorted(rp, key=rp.get, reverse=True))
    )
    gap = rival_gap(res)
    if gap:
        lines.append(f"They will be short of {gap}: it should trade well.")
    return "\n".join(lines)
