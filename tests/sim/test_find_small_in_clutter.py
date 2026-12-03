"""find_small_in_clutter: the item hides behind an occluder (moving that occluder away shows it), the table is
cluttered, and in hard the look-alike does not count."""

import pytest

from helpers import teleport
from test_tasks import built_seeds

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_cluttered_and_item_behind_an_occluder(tier):
    for _, world in built_seeds("find_small_in_clutter", tier, want=2):
        env = world.env
        assert len(env.occluders) == env.N_OCCLUDERS[tier]
        assert len(env.dressing_actors) >= 6
        assert len(env.items) == (2 if tier == "hard" else 1)
        if tier == "hard":
            assert env.item_ids[0] != env.item_ids[1]
            assert env.kind.descriptions[env.target_id] in world.instruction


def test_moving_the_occluder_shows_the_item():
    from dapm_bench.validate.seeds import check_episode

    for _, world in built_seeds("find_small_in_clutter", "easy", want=1):
        env = world.env
        if check_episode(world)[0] is not True:
            continue
        teleport(env.occluders[env.hidden_at], [0.0, 0.6, 0.5])
        assert check_episode(world)[0] is False


def test_look_alike_on_the_plate_is_not_success():
    for _, world in built_seeds("find_small_in_clutter", "hard", want=1):
        env = world.env
        p = env.plate.get_pose().p
        teleport(env.items[1], [float(p[0]), float(p[1]), float(p[2]) + 0.03])
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is False
