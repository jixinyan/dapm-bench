"""V0, the template lint (design §9): a complete configuration, a compatible cell, known plugins, a goal that
references Z, an instruction independent of Z, a start that singles out no place, an instruction that states every
condition of the goal and describes one thing only, P5 changes late enough for the frozen facts, a stable plan.

    python -m dapm_bench.core.lint [FILE.yaml ...]     (default: every template in dapm_bench/templates)
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

from .areas import area_class
from .factors import STRENGTHS
from .plugins import make
from .rng import Rng
from .strata import seed_for
from .template import TIERS, Template, load_all, load_template, plugins_for, structural_lint, tier_value

#: the frozen facts are taken a few seconds after t = 0: a P5 change must start later than this (simulated s)
EARLIEST_CHANGE_S = 30.0


def _strength_of(cfgs: dict) -> str:
    found = []
    for kind, cfg in cfgs.items():
        try:
            s = make(kind, cfg, "easy").strength
        except KeyError:
            continue
        if s:
            found.append(s)
    return max(found, key=STRENGTHS.index) if found else "M0"


#: concealments an arm has to pull open, and destinations taller than their lowest handle: the arm pulling a bottom
#: drawer reaches across from the far side with its forearm below such a rim, and a destination may not move with
#: Z (T11 drawer_basket 0.1.1: every bottom-drawer seed failed V7)
PULLED_OPEN = ("ClosedPlace",)
TALL_DESTINATIONS = ("Basket",)
#: destinations as high as the lowest handle (the box's rim): they block that drawer when they stand near the middle
#: of a one-cabinet scene, so there they must stand at the far end, their ``x`` range from FAR_X up (T11 drawer_box
#: easy 0.1.1: 0 of 4 left bottom-drawer seeds solved with the box at x 0.05-0.06, 2 of 2 at 0.10-0.12)
LEVEL_DESTINATIONS = ("Box",)
FAR_X = 0.9


#: goal predicates finishing the placement covers; any other term is a condition the instruction must state (rule
#: 2026-11-24: one success per instruction), by a clause matching STATED
PLACEMENT = ("on", "inside", "inserted", "released")
STATED = {"not_lifted": r"\blifting\b", "upright": r"\bstands?\b|\bupright\b",
          "inside(others)": r"\bleave the other\b"}
#: drafts per tier the instruction checks read (their draws differ per seed)
DRAFTS_READ = 8


def _condition(term) -> str | None:
    """The condition a goal term adds beyond the placement, or None."""
    if term.pred == "inside" and term.args and term.args[0] == "others":
        return "inside(others)"
    return None if term.pred in PLACEMENT else term.pred


def _instruction_codes(a, d) -> list[str]:
    """Goal conditions the instruction leaves out, and other roles the target's description also fits."""
    codes = [f"goal_unstated:{c}" for c in filter(None, map(_condition, a.goal(d).terms))
             if not re.search(STATED.get(c, r"(?!)"), d.instruction, re.IGNORECASE)]
    target = d.layout.get("target")
    noun = d.roles.get(target, {}).get("noun") if target else None
    if noun:
        for role, spec in d.roles.items():
            if role != target and isinstance(spec, dict) and \
                    re.search(rf"\b{re.escape(noun)}\b", str(spec.get("noun", "")), re.IGNORECASE):
                codes.append(f"distractor_named:{spec['noun']}")
    return codes


def _blocks_drawers(cfgs: dict) -> bool:
    """A destination in the far arm's path to a drawer it must pull (TALL_DESTINATIONS, LEVEL_DESTINATIONS)."""
    hider, dest = cfgs.get("concealment", {}), cfgs.get("destination", {})
    if hider.get("type") not in PULLED_OPEN:
        return False
    if dest.get("type") in TALL_DESTINATIONS:
        return True
    return dest.get("type") in LEVEL_DESTINATIONS and any(
        int(tier_value(hider.get("cabinets", 1), tier)) == 1 and tier_value(dest.get("x", (0.0, 1.0)), tier)[0] < FAR_X
        for tier in TIERS)


def lint(t: Template) -> list[str]:
    codes = list(structural_lint(t, strength_of=_strength_of))
    unknown = []
    for v in t.variants:
        for kind, cfg in plugins_for(t, v).items():
            try:
                make(kind, cfg, "easy")
            except KeyError as e:
                unknown.append(str(e).strip("'\""))
    codes += sorted(set(unknown))
    for v in t.variants:
        if _blocks_drawers(plugins_for(t, v)):
            codes.append("tall_destination_blocks_drawers")
    if unknown or any(c.startswith(("spec_incomplete", "unknown_base", "no_variants")) for c in codes):
        return codes
    for v in t.variants:
        a = area_class(t, v)
        for tier in TIERS:
            try:
                codes += _semantic(a, tier)
            except (KeyError, ValueError) as e:
                codes.append(f"sample_error:{tier}:{type(e).__name__}: {e}")
    return list(dict.fromkeys(codes))


def _semantic(a, tier: str) -> list[str]:
    codes = []
    strata = a.strata(tier)
    d = a.draft(tier, seed_for(0, 0))
    if not (a.goal(d).roles() & a.z_roles(d)):
        codes.append("goal_independent")
    zs = a.z_values(tier, d.stratum.variant)
    if len(zs) > 1:
        try:
            texts = {a.sample(replace(strata[0], z=z), Rng("lint"), tier, 0).instruction for z in zs}
        except KeyError:
            texts = {"", "leak"}                       # a phrase read what it may not
        if len(texts) > 1:
            codes.append("instr_leak")
    concealment = a.plugins(tier, d.stratum.variant).get("concealment")
    if concealment is not None:
        states = concealment.place_states(d)
        if states is None:
            codes.append("start_state_undeclared")
        elif len(states) > 1 and 1 in Counter(states).values():
            # a place in a state no other place shares: one drawer open among closed ones, one lid ajar (ruling
            # 2026-11-24); two drawers open alike among closed ones point at neither
            codes.append("start_state_singles_out_place")
    if a.area == "P5":
        change = a.plugins(tier, d.stratum.variant).get("change")
        times = [float(change.cfg[k]) for k in ("t_lower", "t_shuffle", "t_start") if change and k in change.cfg]
        if times and min(times) < EARLIEST_CHANGE_S:
            codes.append("change_too_early")
    for k in range(DRAFTS_READ):
        codes += _instruction_codes(a, d if k == 0 else a.draft(tier, seed_for(k % len(strata), k)))
    ops = lambda changed: [s.op for s in a.plan(a.fake_facts(d, changed), d)]
    if ops(False) != ops(True):
        codes.append("plan_unstable")
    return list(dict.fromkeys(codes))


def main(argv: list[str] | None = None) -> int:
    paths = [Path(p) for p in (argv if argv is not None else sys.argv[1:])]
    templates = {load_template(p).task_name: load_template(p) for p in paths} if paths else load_all()
    bad = 0
    for name, t in templates.items():
        codes = lint(t)
        bad += bool(codes)
        print(f"{name}: {'ok' if not codes else ', '.join(codes)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
