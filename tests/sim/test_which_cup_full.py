"""which_cup_full: the items rest at the cups' bottoms, hidden; the success rule wants the right cup, with its item."""

import numpy as np
import pytest

from helpers import teleport
from test_tasks import built_seeds

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_items_rest_inside_their_cups(tier):
    for _, world in built_seeds("which_cup_full", tier, want=2):
        env = world.env
        world.wait_until(1.0)
        assert len(env.items) == 1 + env.OTHERS_FILLED[tier]
        for cup in env.cups:                                # none thrown off the table by an item jammed inside
            assert env.box(cup)["min"][2] > 0.7 and env.tilt_deg(cup) < 5.0
        for item, k in zip(env.items, env.item_cup):
            c, p = np.asarray(env.cups[k].get_pose().p), np.asarray(item.get_pose().p)
            assert np.hypot(*(p[:2] - c[:2])) < env.cup_spec.width_m / 2
            assert p[2] < c[2] + 0.05                       # at the bottom, far below the rim
        assert env.item_inside()


def test_wrong_cup_or_emptied_cup_is_not_success():
    import solve.which_cup_full as sol

    for _, world in built_seeds("which_cup_full", "easy", want=1):
        env = world.env
        wrong = next(k for k in range(len(env.cups)) if k != env.full)
        c = env.coaster.get_pose().p
        teleport(env.cups[wrong], [float(c[0]), float(c[1]), float(c[2]) + 0.012])
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is False
        teleport(env.cups[wrong], [0.0, 0.25, float(env.cups[wrong].get_pose().p[2]) + 0.01])
        sol.solve(world)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is True
        teleport(env.item, [0.3, -0.2, 0.8])               # the item taken out: not the cup "with the item"
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is False


def test_item_seen_from_above_the_mouth_only():
    """The passive check sees no item pixels; a camera straight above the full cup does."""
    from dapm_bench.validate.seeds import check_episode
    from dapm_bench.validate.visibility import visible_pixels

    for _, world in built_seeds("which_cup_full", "easy", want=1):
        env = world.env
        assert check_episode(world) == (True, "ok")
        px = visible_pixels(world, ["head", "left_wrist", "right_wrist"], env.key_entity_ids())
        assert max(px.values()) < 20, px


def test_instruction_says_the_item_stays_in_the_cup():
    # inside(item, cup) is in the goal: a cup emptied on the way does not count
    for _, world in built_seeds("which_cup_full", "easy", want=1):
        env = world.env
        assert f"Put that cup, with the {env.item_name} still in it, on the coaster, upright." in env.task_instruction()
