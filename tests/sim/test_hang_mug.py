"""hang_mug: a mug resting under or against the rack is not hung; one with its handle round the hook is."""

import pytest

from helpers import opened

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_mug_on_the_rack_base_is_not_hung(tier):
    """The mug stood on the rack's base right under the hook (handle near it, but resting) does not count."""
    import numpy as np
    import sapien

    with opened("hang_mug", 0, tier) as world:
        world.start("paused", 1.0)
        env = world.env
        root, tip = env.hook()
        target = root + (tip - root) * 0.5
        entity = env.mug.actor
        p = np.asarray(entity.get_pose().p, float) + (target - env.handle_point())
        low = float(env.world_vertices(env.mug)[:, 2].min()) - float(entity.get_pose().p[2])
        base_top = float(env.world_vertices(env.rack)[:, 2].min()) + 0.013
        entity.set_pose(sapien.Pose([float(p[0]), float(p[1]), base_top - low + 0.002], list(entity.get_pose().q)))
        world.wait_until(world.status()["sim_time"] + 1.0)
        assert env.hanging() is False and env.check_success() is False


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_mug_hangs_on_the_hook(tier):
    """Put round the hook's middle, the mug stays hung (the hook goes through the handle's opening)."""
    import importlib

    solve = importlib.import_module("solve.hang_mug")
    with opened("hang_mug", 1, tier) as world:
        world.start("paused", 1.0)
        env = world.env
        solve.solve(world)
        world.wait_until(world.status()["sim_time"] + 3.0)
        assert env.hanging(), (env.handle_to_hook(), env.mug_body())
