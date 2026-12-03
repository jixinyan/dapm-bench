"""Template tasks in RoboTwin: each variant task builds, passes its build checks (it hides its key
information), rebuilds identically from its seed, succeeds when its goal is made true and fails on a wrong outcome
(validation stage V12, one negative per task)."""

from __future__ import annotations

import pytest

from dapm_bench.core.registry import area_task
from dapm_bench.core.strata import allocate, seed_for

pytestmark = pytest.mark.sim

TASKS = ("T11_fetch_from_closed.drawer_plate", "T11_fetch_from_closed.drawer_coaster",
         "T39_track_covered.swaps_plate", "T39_track_covered.swaps_six_basket",
         "T32_retrieve_after_disturbance.tray_plate", "T32_retrieve_after_disturbance.tray_box",
         "T03_choose_by_marking.in_drawer_plate", "T03_choose_by_marking.in_drawer_basket",
         "T24_insert.pen_cup", "T24_insert.pen_end",
         "T11_fetch_from_closed.drawer_box_far", "T39_track_covered.swaps_six",
         "T32_retrieve_after_disturbance.tray_coaster", "T03_choose_by_marking.in_drawer_box",
         "T24_insert.pen_end_narrow")


#: attempts per stratum: the generator rejects builds RoboTwin finds unstable, builds that show the key information
#: at the start (V4; in_drawer_pick keeps about 1 in 20 of its easy seeds) and builds a realizer's start codes refuse;
#: the test takes, as the generator does, the stratum's first attempt that passes, and remembers it for the others
ATTEMPTS = 60
#: verdicts that are bugs, not a seed the generator would skip (it skips every other rejection)
BUILD_FAILURES = ("build_error", "draft_mismatch")
_FOUND: dict = {}


def _strata(task: str, tier: str, n: int = 2) -> list[int]:
    strata = area_task(task).strata(tier)
    return [strata.index(s) for s in allocate(strata, n, key=f"{task}/{tier}/sim-test")]


CASES = [(t, tier, i) for t in TASKS for tier in ("easy", "hard") for i in _strata(t, tier)]


def _build(world, task: str, tier: str, index: int):
    """The stratum's first attempt that passes its build checks: (seed, verdict). A build failing for any other
    reason than a seed-level rejection ends the search (that verdict is returned)."""
    from dapm_bench.validate.instances import build_check

    key = (task, tier, index)
    ks = [_FOUND[key]] if key in _FOUND else range(ATTEMPTS)
    seen = []
    for k in ks:
        seed = seed_for(index, k, "dev")
        v = build_check(world, task, tier, seed, area_task(task).draft(tier, seed).sha())
        if v.ok:
            _FOUND[key] = k
            return seed, v
        if v.code.startswith(BUILD_FAILURES):
            return seed, v
        if v.infra:                   # a machine fault says nothing about the seed (the generator's rule too)
            pytest.fail(f"{task} {tier} stratum {index}: machine fault at seed {seed}, not a verdict: {v.detail}")
        seen.append((seed, v.code, v.detail[:120]))
    pytest.fail(f"{task} {tier} stratum {index}: no build passed in {len(ks)} attempts; last {seen[-3:]}")


@pytest.fixture
def world():
    """A world per test: an episode that met its goal stays over, and its clock no longer moves."""
    from dapm_bench.sim.world import RealtimeTwin, prepare

    prepare()
    w = RealtimeTwin()
    yield w
    w.close()


def _settle(world, seconds: float = 1.0) -> None:
    world.wait_until(world.status()["sim_time"] + seconds)


def _onto_destination(env, role: str, beside: float = 0.0) -> None:
    """Put the role's actor where the goal wants it: on/in the destination, or (an insert task) upright in the
    receptacle (as tests/sim/teleports.pen_into_cup does); ``beside`` moves it that far along x instead."""
    from helpers import teleport

    from dapm_bench.tasks.base import UPRIGHT

    if "destination" not in env.facts():
        p = env.actor("receptacle").get_pose().p
        teleport(env.actor(role), [float(p[0]) + beside, float(p[1]), float(p[2]) + 0.035], UPRIGHT)
        return
    dest = env.facts()["destination"]
    x, y, z = dest["place_at"]
    actor = env.actor(role)
    b = env.box(actor)
    lift = z - b["min"][2] + 0.01
    p = env.xyz(actor)
    teleport(actor, [p[0] + (x + beside - b["center"][0]), p[1] + (y - b["center"][1]), p[2] + lift])


@pytest.mark.parametrize("task, tier, index", CASES)
def test_builds_hides_and_rebuilds_identically(world, task, tier, index):
    from dapm_bench.validate.instances import build_check

    seed, v = _build(world, task, tier, index)
    assert v.ok, (seed, v.code, v.detail)
    d = area_task(task).draft(tier, seed)
    first = world.env.key_positions()
    assert build_check(world, task, tier, seed, d.sha()).ok
    again = world.env.key_positions()
    assert again.keys() == first.keys()
    for role in first:
        assert again[role] == pytest.approx(first[role], abs=1e-6)


def _after_change(world) -> None:
    """Run the world past its scripted change, if it has one (the covers are free to move then)."""
    end = world.env.facts().get("change_end")
    if end is not None:
        world.wait_until(float(end) + 1.0)


@pytest.mark.parametrize("task, tier, index", CASES)
def test_goal_made_true_succeeds(world, task, tier, index):
    assert _build(world, task, tier, index)[1].ok
    env = world.env
    _after_change(world)
    _onto_destination(env, env.draft.layout["target"])
    _settle(world)
    assert env.check_success() is True


@pytest.mark.parametrize("task, tier, index", CASES)
def test_wrong_outcome_fails_the_goal(world, task, tier, index):
    assert _build(world, task, tier, index)[1].ok
    env = world.env
    _after_change(world)
    if env.actor_or_none("decoy_0") is not None:          # hard: a decoy put where the item should go
        _onto_destination(env, "decoy_0")
    else:                                                  # easy: the item put down beside the destination
        _onto_destination(env, env.draft.layout["target"], beside=0.25)
    _settle(world)
    assert env.check_success() is False


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_cover_regions_follow_the_moving_cups(world, tier):
    import numpy as np

    task = "T39_track_covered.swaps_plate"
    seed, v = _build(world, task, tier, _strata(task, tier)[0])
    assert v.ok, (seed, v.code)
    env = world.env
    swaps = env.draft.hidden["swaps"]
    before = env.facts()["covers"]
    world.wait_until(swaps[0]["t0"] + swaps[0]["dur"] + 0.5)
    after = env.facts()["covers"]
    a, b = swaps[0]["a"], swaps[0]["b"]
    assert after[a]["cup"] == before[b]["cup"] and after[b]["cup"] == before[a]["cup"]
    for place in (a, b):            # the region at each place is where the cup now there stands
        c = np.asarray(after[place]["axis"])
        lo, hi = np.asarray(after[place]["region"]["min"][:2]), np.asarray(after[place]["region"]["max"][:2])
        assert np.allclose((lo + hi) / 2, c, atol=1e-6)
        assert np.linalg.norm(c - np.asarray(before[place]["axis"])) < 0.01   # the cups traded places
    k = before[a]["cup"]
    moved = np.asarray(after[b]["axis"]) - np.asarray(before[a]["axis"])
    assert np.linalg.norm(moved) > 0.1 and after[b]["cup"] == k


def test_a_wrong_cup_lifted_fails_the_game(world):
    from helpers import teleport

    from dapm_bench.tasks._hide import set_kinematic

    task = "T39_track_covered.swaps_plate"
    seed, v = _build(world, task, "easy", _strata(task, "easy")[0])
    env = world.env
    _after_change(world)
    covers = env.facts()["covers"]
    wrong = next(c["cup"] for i, c in enumerate(covers) if i != env.facts()["cover_of_item"])
    cup = env.actor(f"cover_{wrong}")
    p = env.xyz(cup)
    set_kinematic(cup, True)
    teleport(cup, [p[0], p[1], p[2] + 0.08])
    _settle(world, 0.5)
    _onto_destination(env, env.draft.layout["target"])
    _settle(world)
    assert env.check_success() is False
