"""drawer_fetch (and the cabinet hider of tasks/_cabinet.py): a pull carries the drawer's contents out, a drawer
left ajar is a clue, and the item beside the plate does not count."""

import pytest

from helpers import opened

pytestmark = pytest.mark.sim


def pull(world, cab, drawer, speed=0.15, seconds=1.2):
    """Drive the drawer out through its slide's damper (a stand-in for an arm on the handle), then let it be."""
    cab.drive(drawer, speed)
    world.wait_until(world.status()["sim_time"] + seconds)
    cab.drive(drawer, 0.0)
    world.wait_until(world.status()["sim_time"] + 0.5)


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_cabinet_slots_and_pull_carries_the_item(tier):
    with opened("drawer_fetch", 0, tier) as world:
        world.start("paused", 1.0)
        env = world.env
        c, d = env.target
        cab = env.cabinets[c]
        assert len(cab.slots()) == 3 and all(cab.hidden(k) for k in range(3))
        assert env.where(env.item) == (c, d)
        y0 = env.xyz(env.item)[1]
        pull(world, cab, d)
        assert cab.revealed(d) and not cab.hidden(d)
        assert env.where(env.item) == (c, d)                 # still in its drawer, which came out with it
        assert env.xyz(env.item)[1] < y0 - 0.05
        assert cab.fits(d, env.item)


def test_drawer_ajar_is_a_clue():
    with opened("drawer_fetch", 1, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        assert env.passive_ok({}, {}) == (True, "ok")
        cab = env.cabinets[0]
        cab.set_travel(2, 0.01)
        assert env.passive_ok({}, {}) == (False, "clue:drawer_open")


def test_item_beside_the_plate_does_not_count():
    from dapm_bench.tasks._cabinet import settle_on

    with opened("drawer_fetch", 2, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        p = env.xyz(env.plate)
        settle_on(env, env.item, (p[0] + 0.13, p[1]), env.box(env.plate)["min"][2] + 0.002)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is False
