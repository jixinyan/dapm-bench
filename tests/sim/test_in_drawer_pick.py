"""in_drawer_pick: two cabinets, one on each side, each with its middle drawer pulled out to the same stop; look-alike
batteries lie in both drawers and the described kind in one of them only, so nothing at the start points at the
answer. A battery other than the described one on the plate does not count. One open drawer holding items, or open
drawers pulled out unequally, is a clue."""

import pytest

from helpers import opened

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
@pytest.mark.parametrize("seed", [0, 1])
def test_two_drawers_open_alike(tier, seed):
    with opened("in_drawer_pick", seed, tier) as world:
        world.start("paused", 1.0)
        env = world.env
        world.wait_until(1.0)
        assert len(env.cabinets) == 2
        xs = sorted(float(cab.to_world([0, 0, 0])[0]) for cab in env.cabinets)
        assert xs[0] < 0 < xs[1]
        assert len(env.drawers) == 2 and env.drawer in env.drawers
        assert all(env.cabinets[c].revealed(d) for c, d in env.drawers)
        travels = [env.cabinets[c].travel(d) for c, d in env.drawers]
        assert max(travels) - min(travels) < 0.005
        assert env.drawers_clue() is None
        for place in env.drawers:
            here = [b for b, p in zip(env.batteries, env.battery_places) if p == place]
            assert len(here) == 3
            assert all(env.where(b) == place and env.cabinets[place[0]].fits(place[1], b) for b in here)
        # the described kind lies in the target's drawer only
        assert [p for k, p in zip(env.ids, env.battery_places) if k == env.target_id] == [env.drawer]
        assert "open" not in env.task_instruction().lower()
        # each drawer's middle battery lies across its middle, in front (the head camera sees deeper slots over
        # the front panel); the target is the middle one of its drawer
        middles = {}
        for b, k, (c, d) in zip(env.batteries, env.ids, env.battery_places):
            inside = env.cabinets[c].inside_box(d)
            centre = env.box(b)["center"]
            if abs(centre[0] - inside["center"][0]) < 0.012:
                middles[(c, d)] = k
                assert (centre[1] - inside["min"][1]) / (inside["max"][1] - inside["min"][1]) < 0.35
        assert set(middles) == set(env.drawers) and middles[env.drawer] == env.target_id
        other = next(p for p in env.drawers if p != env.drawer)
        if tier == "hard":       # the other drawer's middle battery is the target's look-alike
            assert {middles[env.drawer], middles[other]} == {0, 3}


def test_the_target_drawer_is_on_either_side():
    sides = set()
    for seed in range(6):
        with opened("in_drawer_pick", seed, "easy") as world:
            env = world.env
            sides.add(float(env.cabinets[env.drawer[0]].to_world([0, 0, 0])[0]) > 0)
    assert sides == {True, False}


def test_one_open_drawer_holding_items_is_a_clue():
    with opened("in_drawer_pick", 0, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        c, d = next(p for p in env.drawers if p != env.drawer)
        env.cabinets[c].set_travel(d, 0.0)
        world.wait_until(world.status()["sim_time"] + 0.5)
        assert env.drawers_clue() == "clue:lone_open"


def test_open_drawers_pulled_out_unequally_are_a_clue():
    with opened("in_drawer_pick", 0, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        c, d = next(p for p in env.drawers if p != env.drawer)
        cab = env.cabinets[c]
        cab.set_travel(d, 0.6 * cab.max_travel())
        world.wait_until(world.status()["sim_time"] + 0.5)
        assert env.drawers_clue() == "clue:open_unlike"


def test_wrong_battery_on_the_plate_does_not_count():
    from dapm_bench.tasks._cabinet import settle_on

    with opened("in_drawer_pick", 1, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        wrong = [b for b in env.batteries if b is not env.target][0]
        p = env.xyz(env.plate)
        settle_on(env, wrong, p[:2], env.box(env.plate)["min"][2] + 0.012)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is False


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_instruction_says_the_other_batteries_stay_in_their_drawers(tier):
    # inside(others, their drawers) is in the goal
    with opened("in_drawer_pick", 0, tier) as world:
        assert world.env.task_instruction().endswith("Leave the other batteries in their drawers.")
