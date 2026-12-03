"""buried_in_basket (and the box pile of tasks/_pots.py): the target lies at the bottom of the box, covered; taking
the objects over it out reveals it; the target left in the box does not count."""

import numpy as np
import pytest

from helpers import opened, teleport
from test_lidded_pots import dev_seed

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_target_buried_and_unburying_reveals(tier):
    with opened("buried_in_basket", dev_seed("buried_in_basket", tier, 0), tier) as world:
        world.start("paused", 1.0)
        world.wait_until(1.0)
        env = world.env
        box = env.box
        assert len(env.pile) == (3 if tier == "easy" else 5)
        assert box.inside(env.target) and box.hidden(0) and not box.revealed(0)
        assert abs(env.world_vertices(env.target)[:, 2].min() - box.floor_z) < 0.015
        over = box.reveal_info(0)["over"]
        assert over and over[0]["top"] >= over[-1]["top"]
        for i, a in enumerate(box.over(env.target)):
            teleport(a, [-0.4 * float(np.sign(box.xy[0])) + 0.1 * i, 0.25, 0.85])
        assert box.revealed(0) and not box.hidden(0)


def test_target_in_box_does_not_count():
    from dapm_bench.tasks._hide import settle_at

    with opened("buried_in_basket", dev_seed("buried_in_basket", "easy", 1), "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        assert env.check_success() is False
        p = env.xyz(env.plate)
        settle_at(env, env.target, (p[0] + 0.02, p[1]), env.box(env.plate)["min"][2] + 0.012)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is True
