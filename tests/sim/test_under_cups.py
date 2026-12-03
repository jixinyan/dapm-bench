"""under_cups (and the cup hider of tasks/_hide.py): lifting a cup reveals what it hid, a cup not resting flat is
a clue, and an item beside the plate or a distractor on it does not count."""

import numpy as np
import pytest

from helpers import opened, teleport

pytestmark = pytest.mark.sim


def lift(world, cups, k, dz=0.12):
    """Hold cup ``k`` up ``dz`` (kinematic, a stand-in for an arm holding it)."""
    from dapm_bench.tasks._hide import set_kinematic

    p = cups.cups[k].get_pose().p
    set_kinematic(cups.cups[k], True)
    teleport(cups.cups[k], [float(p[0]), float(p[1]), float(p[2] + dz)])
    world.wait_until(world.status()["sim_time"] + 0.3)


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_cups_hide_and_lifting_reveals(tier):
    with opened("under_cups", 0, tier) as world:
        world.start("paused", 1.0)
        env = world.env
        cups, k = env.cups, env.target_cup
        assert len(cups.slots()) == len(cups.cups) == (3 if tier == "easy" else 5)
        assert all(cups.hidden(j) and not cups.revealed(j) for j in range(cups.n))
        assert cups.cover_of(env.item) == k
        assert len(env.distractors) == (0 if tier == "easy" else 2)
        lift(world, cups, k)
        assert cups.revealed(k) and not cups.hidden(k) and cups.cover_of(env.item) is None
        assert all(cups.hidden(j) for j in range(cups.n) if j != k)
        info = cups.reveal_info(k)
        assert info["lift"] > 0 and info["grasp"][2] < info["top"][2]


def test_raised_cup_is_a_clue():
    with opened("under_cups", 1, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        assert env.passive_ok({}, {}) == (True, "ok")
        p = env.cups.cups[0].get_pose().p
        teleport(env.cups.cups[0], [float(p[0]), float(p[1]), float(p[2] + 0.01)])
        assert env.passive_ok({}, {})[1] == "clue:cup_0_not_flat"


def test_item_beside_plate_or_distractor_on_plate_does_not_count():
    from dapm_bench.tasks._hide import settle_at

    with opened("under_cups", 2, "hard") as world:
        world.start("paused", 1.0)
        env = world.env
        p = env.xyz(env.plate)
        z = env.box(env.plate)["min"][2] + 0.012
        settle_at(env, env.distractors[0], p[:2], z)
        settle_at(env, env.item, (p[0] + 0.16, p[1]), env.cups.base_z + 0.001)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is False
        settle_at(env, env.item, (p[0] + 0.03, p[1] + 0.03), z)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is True
