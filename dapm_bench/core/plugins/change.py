"""Changes: the world moves by itself (WorldChange, P5), the robot's own action has a side effect (SideEffect,
P4), or a grasp slips by a hidden offset (Offsets, P3)."""

from __future__ import annotations

import math

from ..draft import Step
from ..rng import Rng
from . import Plugin, box, register


def plan_swaps(rng: Rng, n: int, involve: int, start: int, final: int, t0: float, dur: float, gap: float, far: float,
               near: float, tries: int = 500, ncups: int = 3) -> list[dict]:
    """``n`` swaps of neighbouring places from ``t0``, moving the cup that starts at ``start`` at least ``involve``
    times and ending it at ``final`` (!= start). tasks/shell_game.plan_swaps, made to end at a chosen place."""
    if start == final:
        raise ValueError("the item's cup must end at another place than it started")
    if ncups > 3:
        return _plan_path(rng, n, involve, start, final, t0, dur, gap, far, near, ncups, tries)
    pairs_all = [(k, k + 1) for k in range(ncups - 1)]
    for _ in range(tries):
        pairs = [pairs_all[rng.integers(len(pairs_all))] for _ in range(n)]
        at, moved = start, 0
        for a, b in pairs:
            if at in (a, b):
                moved += 1
                at = b if at == a else a
        if moved >= involve and at == final:
            return [{"a": a, "b": b, "t0": float(t0 + i * (dur + gap)), "dur": float(dur), "far": float(far),
                     "near": float(near)} for i, (a, b) in enumerate(pairs)]
    raise ValueError(f"no {n} swaps take place {start} to {final} moving it {involve}+ times")


def _plan_path(rng: Rng, n: int, involve: int, start: int, final: int, t0: float, dur: float, gap: float, far: float,
               near: float, ncups: int, tries: int = 500) -> list[dict]:
    """More than three places: the item's cup walks from ``start`` to ``final`` by neighbour swaps (the direct
    path plus back-and-forth pairs, at least ``involve`` moves), the other swaps trade two neighbours it is not
    in. Any distance up to ``n`` (a random search of three-place schedules rarely finds a long walk)."""
    dist, toward = abs(final - start), (1 if final > start else -1)
    k = dist + max(0, involve - dist + 1) // 2 * 2
    if k > n:
        raise ValueError(f"no {n} swaps take place {start} to {final} moving it {involve}+ times")
    k += 2 * rng.integers((n - k) // 2 + 1)
    for _ in range(tries):
        moves = [toward] * dist + [1, -1] * ((k - dist) // 2)
        order = rng.permutation(len(moves))
        moves = [moves[i] for i in order]
        at, path = start, []
        for m in moves:
            at += m
            path.append(at)
        if min(path) < 0 or max(path) >= ncups:
            continue
        slots = set(rng.permutation(n)[:k])
        pairs, at, it = [], start, iter(moves)
        for i in range(n):
            if i in slots:
                nxt = at + next(it)
                pairs.append((min(at, nxt), max(at, nxt)))
                at = nxt
            else:
                free = [(j, j + 1) for j in range(ncups - 1) if at not in (j, j + 1)]
                pairs.append(free[rng.integers(len(free))])
        return [{"a": a, "b": b, "t0": float(t0 + i * (dur + gap)), "dur": float(dur), "far": float(far),
                 "near": float(near)} for i, (a, b) in enumerate(pairs)]
    raise ValueError(f"no {n} swaps take place {start} to {final} within {ncups} places")


@register
class Swap(Plugin):
    """Covers trade places in scripted swaps after the item was hidden (the shell game). Z = the final place."""
    kind, type, means = "change", "Swap", "track"
    facts = ("change_end", "target")

    def ncups(self, d=None) -> int:
        if d is not None:
            return int(d.plugins.get("concealment", {}).get("n", self.cfg.get("places", 3)))
        return int(self.cfg.get("places", 3))

    def z_values(self) -> list:
        return list(range(self.ncups()))

    def end(self) -> float:
        p = self.get("swaps")
        return float(self.cfg["t_shuffle"]) + p["n"] * p["dur"] + (p["n"] - 1) * p["gap"]

    def sample(self, d, rng) -> None:
        p = self.get("swaps")
        ncups, final = self.ncups(d), d.stratum.z
        if ncups != self.ncups():
            raise ValueError(f"Swap places ({self.ncups()}) must equal the covers ({ncups}): set change.places")
        others = [k for k in range(ncups) if k != final]
        start = others[rng.integers(len(others))]
        d.hidden.update(start_place=start, final_place=final,
                        swaps=plan_swaps(rng, p["n"], p["involve"], start, final, float(self.cfg["t_shuffle"]),
                                         p["dur"], p["gap"], p["far"], p["near"], ncups=ncups))
        d.dynamics = {"t_lower": float(self.cfg["t_lower"]), "lower_s": float(self.cfg.get("lower_s", 1.5)),
                      "t_shuffle": float(self.cfg["t_shuffle"]), "end": self.end()}

    def public(self, d) -> dict:
        return {"rule": f"the cups swap places by themselves until about {math.ceil(self.end())} s after the start "
                        f"and cannot be lifted before then"}

    def steps(self, facts, d) -> list[Step]:
        return [Step("wait_until", {"t": float(facts["change_end"]) + 1.0}, "change")]

    def fake_facts(self, d, changed) -> dict:
        at = d.hidden["final_place"] if changed else d.hidden["start_place"]
        return {"change_end": self.end(), "target": box([-0.15 + 0.15 * at, -0.04, 0.75], (0.012, 0.024, 0.008))}


@register
class PullTray(Plugin):
    """The item stands on a tray out of reach; pulling the tray moves it (and may tip it) out of the head
    camera's view (tasks/pull_tray_retrieve.py)."""
    kind, type, means = "change", "PullTray", "look_again"
    primitives = ("tray",)
    facts = ("tray", "target")

    def sample(self, d, rng) -> None:
        for key in ("tray.model_id", "tray.x", "tray.y", "tray.friction", "item.dx"):
            d.u[key] = rng.random()

    def public(self, d) -> dict:
        noun = d.roles["item"]["noun"]
        return {"where": "out of reach on the tray", "referring": f"the {noun} on the tray at the back of the table"}

    def steps(self, facts, d) -> list[Step]:
        return [Step("hook_pull", {"tray": facts["tray"], "until": "within_reach",
                                   "max_pull": float(self.get("max_pull", 0.30))}, "change"),
                Step("look", {"at": facts["target"]["center"]}, "look")]

    def fake_facts(self, d, changed) -> dict:
        y = 0.03 if changed else 0.26
        return {"tray": box([0.0, 0.22 - (0.23 if changed else 0.0), 0.755], (0.15, 0.1, 0.015)),
                "target": box([0.02, y, 0.8]), "conds": {"within_reach": bool(changed)}}


@register
class GraspSlip(Plugin):
    """A grasp that slips by a hidden angle as the item is lifted (tasks/_detail.GraspSlip): the held item leans,
    and only a look at the hand shows by how much. Z (an offset) is not stratified."""
    kind, type = "offsets", "GraspSlip"
    facts = ("held",)

    def sample(self, d, rng) -> None:
        lo, hi = self.get("slip_deg")
        mag = rng.uniform(float(lo), float(hi))
        d.hidden["slip_deg"] = mag if rng.random() < 0.5 else -mag

    def fake_facts(self, d, changed) -> dict:
        if not changed:
            return {"held": None}
        return {"held": {"lean_deg": float(d.hidden["slip_deg"]), "tip": [0.05, -0.05, 0.9], "axis": [0, 0.3, -1]}}
