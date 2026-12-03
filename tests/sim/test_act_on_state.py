"""act_on_state (P2, F2.2 Reveal-and-judge, T19): a lidded pot is empty or holds a small item (a look-alike of the
item in hard); the item goes into an empty pot under its lid again, else on the plate with the contents left in.
The goal is false at the start, the wrong outcome (the item put into an occupied pot) fails, the instruction is the
same whatever the pot holds, and the start views hide what the pot holds."""

import numpy as np
import pytest

from helpers import opened, teleport

pytestmark = pytest.mark.sim

TASK = "act_on_state"
#: seeds the scan looks at per tier (enough for both hidden values with ~50/50 odds)
SCAN = 10


def dev_seed(tier: str, k: int = 0) -> int:
    """The ``k``-th dev seed recorded for the task in ``tier``, else ``k``."""
    import json
    from pathlib import Path

    f = Path(__file__).resolve().parents[2] / "dapm_bench" / "seeds" / f"{TASK}.json"
    try:
        return int(json.loads(f.read_text())[tier]["dev"][k])
    except (OSError, KeyError, IndexError, ValueError):
        return k


_SCANNED: dict[str, list[dict]] = {}


def scan(tier: str) -> list[dict]:
    """Build seeds 0..SCAN-1 of the tier once: per seed that builds, the hidden value, the target's side, the
    instruction, the instruction asked again with the hidden value flipped, and whether the start passes the
    task's clue checks (every lid seated, every content in its pot: the scenes the seed search keeps)."""
    if tier in _SCANNED:
        return _SCANNED[tier]
    from dapm_bench.sim.world import RealtimeTwin, prepare

    prepare()
    out = []
    world = RealtimeTwin()
    try:
        for seed in range(SCAN):
            try:
                world.open_task(TASK, seed, tier)
            except Exception as exc:  # noqa: BLE001 - an unstable seed is not one to test with; others fail
                if "unstable" not in type(exc).__name__.lower():      # RoboTwin's UnStableError
                    raise
                continue
            env = world.env
            text = env.task_instruction()
            env.occupied = not env.occupied
            flipped = env.task_instruction()
            env.occupied = not env.occupied
            out.append({"seed": seed, "occupied": bool(env.occupied), "side": env.side, "text": text,
                        "flipped": flipped, "start_ok": env.passive_ok({}, {})[0]})
    finally:
        world.close()
    _SCANNED[tier] = out
    return out


def seed_with(tier: str, occupied: bool) -> int:
    for row in scan(tier):
        if row["occupied"] == occupied and row["start_ok"]:      # lids seated, contents in
            return row["seed"]
    pytest.fail(f"no seed of {SCAN} in {tier} with occupied={occupied} and a valid start")


def settle(world, s: float = 0.6) -> None:
    world.wait_until(world.status()["sim_time"] + s)


def still(actor) -> None:
    """Stop a teleported actor (test only): no velocity carried into its new place."""
    from dapm_bench.tasks._hide import rigid_body

    body = rigid_body(actor)
    body.set_linear_velocity([0.0, 0.0, 0.0])
    body.set_angular_velocity([0.0, 0.0, 0.0])


def lid_aside(env, k: int) -> None:
    """Take pot ``k``'s lid off: beside the table, well clear of the plate and the item (test only)."""
    lid = env.pots.pots[k].lid
    p = np.asarray(lid.get_pose().p, float)
    teleport(lid, [float(np.sign(p[0]) * 1.5), p[1], p[2]])
    still(lid)


def into_pot(env, actor, k: int, above: float = 0.0) -> None:
    """Set ``actor`` on pot ``k``'s floor (or ``above`` that, e.g. on what lies there), at its axis (test only)."""
    from dapm_bench.tasks._hide import settle_at

    pot = env.pots.pots[k]
    c = pot.center()
    settle_at(env, actor, (float(c[0]), float(c[1])), pot.floor_z() + 0.003 + above)
    still(actor)


def onto_plate(env, actor) -> None:
    from dapm_bench.tasks._hide import settle_at

    p = env.xyz(env.plate)
    settle_at(env, actor, p[:2], env.box(env.plate)["min"][2] + 0.012)
    still(actor)


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_goal_false_at_start(tier):
    with opened(TASK, dev_seed(tier), tier) as world:
        world.start("paused", 1.0)
        settle(world, 1.0)
        env = world.env
        pots = env.pots
        assert len(pots.pots) == (1 if tier == "easy" else 2)
        assert all(pot.lid_on() for pot in pots.pots)
        assert pots.slot_of(env.item) is None                       # the item stands on the table
        assert not env.on_plate(env.item)
        if env.occupied:
            assert env.contents and all(pots.slot_of(c) == env.target_pot for c in env.contents)
        else:
            assert not pots.items.get(env.target_pot)
        if tier == "hard":
            other = 1 - env.target_pot
            assert bool(pots.items.get(other)) != env.occupied     # the other pot is in the other state
            xs = [pot.center()[0] for pot in pots.pots]
            assert (xs[env.target_pot] < xs[other]) == (env.side == "left")
        assert env.check_success() is False
        assert not any(env.stages().values())


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_wrong_outcome_fails(tier):
    """The item put into an occupied pot (and the lid put back on) fails; on the plate it succeeds."""
    with opened(TASK, seed_with(tier, occupied=True), tier) as world:
        world.start("paused", 1.0)
        env = world.env
        k = env.target_pot
        top = float(max(env.world_vertices(c)[:, 2].max() for c in env.contents))
        lid = env.pots.pots[k].lid
        seat = env.pots.pots[k].body.actor.get_pose()             # the lid's built seat
        lid_aside(env, k)
        into_pot(env, env.item, k, above=top - env.pots.pots[k].floor_z())
        settle(world)
        assert env.pots.slot_of(env.item) == k
        assert env.check_success() is False
        pot = env.pots.pots[k]
        if env.world_vertices(env.item)[:, 2].max() < pot.floor_z() + pot.free_height():
            teleport(lid, seat.p, seat.q)                           # covered again (if the stack fits): still wrong
            still(lid)
            settle(world)
            assert env.check_success() is False
        onto_plate(env, env.item)                                   # the right outcome
        settle(world)
        assert all(env.pots.slot_of(c) == k for c in env.contents)
        assert env.check_success() is True


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_empty_pot_needs_item_inside_and_lid_on(tier):
    with opened(TASK, seed_with(tier, occupied=False), tier) as world:
        world.start("paused", 1.0)
        env = world.env
        k = env.target_pot
        onto_plate(env, env.item)                                   # the other branch's outcome
        settle(world)
        assert env.check_success() is False
        lid = env.pots.pots[k].lid
        seat = env.pots.pots[k].body.actor.get_pose()             # the lid's built seat
        lid_aside(env, k)
        into_pot(env, env.item, k)
        settle(world)
        assert env.stages()["revealed"] and env.stages()["placed"]
        assert env.check_success() is False                        # the lid is still off
        teleport(lid, seat.p, seat.q)
        still(lid)
        settle(world)
        assert env.pots.pots[k].lid_on()
        assert env.check_success() is True
        stages = env.stages()                       # stages hold now; the trace keeps when each was first reached
        assert stages["placed"] and stages["covered"] and not stages["revealed"]


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_instruction_independent_of_hidden_value(tier):
    rows = scan(tier)
    assert {r["occupied"] for r in rows} == {True, False}, "the scan should meet both hidden values"
    for r in rows:
        assert r["text"] == r["flipped"]
    by_side: dict = {}
    for r in rows:
        by_side.setdefault(r["side"], set()).add(r["text"])
    assert all(len(texts) == 1 for texts in by_side.values()), by_side
    if tier == "easy":
        assert set(by_side) == {None}
    else:
        assert set(by_side) <= {"left", "right"}
    for r in rows:
        assert "apple" in r["text"] and "empty" in r["text"] and "plate" in r["text"]


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_start_views_hide_key(tier):
    from dapm_bench.validate.seeds import check_episode

    with opened(TASK, dev_seed(tier), tier) as world:
        world.start("paused", 1.0)
        env = world.env
        assert env.key_entity_ids() or env.key_points()
        ok, why = check_episode(world)
        assert ok, why


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_instruction_says_which_apple_and_to_leave_the_contents(tier):
    for r in scan(tier):
        # hard: the occupant is an apple too, so "the apple" alone fits two; untouched(contents) is in the goal
        assert "apple from the table" in r["text"] and "the apple in it" not in r["text"]
        assert "leave what" in r["text"]
