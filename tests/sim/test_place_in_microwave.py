"""place_in_microwave: the microwave is hollow, its door stays open, and a cup off the coaster does not count."""

import numpy as np
import pytest

from helpers import opened
from test_lidded_pots import dev_seed

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_cup_rests_inside_the_hollow_microwave(tier):
    """A cup stood on the cavity's floor stays there (the body is not a solid block) and the held door stays open."""
    from dapm_bench.tasks._doors import settle_on

    with opened("place_in_microwave", dev_seed("place_in_microwave", tier, 0), tier) as world:
        world.start("paused", 1.0)
        env, mw = world.env, world.env.microwave
        door = mw.door()
        b = mw.inside_box(margin=0.05)
        settle_on(env, env.cup, (b["min"][0], b["min"][1]), mw.floor_z() + 0.002)
        world.wait_until(world.status()["sim_time"] + 1.0)
        low = float(env.world_vertices(env.cup)[:, 2].min())
        assert abs(low - mw.floor_z()) < 0.01, (low, mw.floor_z())
        assert mw.contains(env.cup.get_pose().p, margin=0.01)
        assert abs(mw.door() - door) < np.radians(3.0)


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_cup_beside_the_coaster_is_not_success(tier):
    """Inside the microwave on the floor next to the coaster, or on it but a little off its middle: no success."""
    from dapm_bench.tasks._doors import settle_on
    from dapm_bench.tasks.place_in_microwave import TOL

    with opened("place_in_microwave", dev_seed("place_in_microwave", tier, 1), tier) as world:
        world.start("paused", 1.0)
        env = world.env
        k = env.world_vertices(env.coaster)
        c = (k.min(axis=0) + k.max(axis=0)) / 2
        off = TOL[tier] + 0.008
        settle_on(env, env.cup, (float(c[0]) + off, float(c[1])), float(k[:, 2].max()) + 0.001)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.cup_offset() > TOL[tier]
        assert env.check_success() is False
        settle_on(env, env.cup, (float(c[0]), float(c[1])), float(k[:, 2].max()) + 0.001)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is True
