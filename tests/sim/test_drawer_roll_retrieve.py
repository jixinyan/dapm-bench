"""drawer_roll_retrieve: pulling the named drawer moves the round item inside it (and the task notes the change);
the look-alike on the plate does not count."""

import pytest

from helpers import opened

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_pull_moves_the_item_in_the_drawer(tier):
    with opened("drawer_roll_retrieve", 0, tier) as world:
        world.start("paused", 1.0)
        env = world.env
        cab, d = env.cabinets[0], env.target[1]
        p0 = env.xyz(env.item)
        start = cab.to_world([0, 0, 0], d)
        cab.drive(d, 0.25)
        world.wait_until(world.status()["sim_time"] + 0.8)
        cab.drive(d, 0.0)
        world.wait_until(world.status()["sim_time"] + 2.0)
        moved = cab.to_world([0, 0, 0], d) - start           # where the drawer went
        p1 = env.xyz(env.item)
        assert cab.revealed(d) and env.where(env.item) == env.target
        # the item did not simply ride along: it ended elsewhere in the drawer
        rel = [p1[k] - p0[k] - moved[k] for k in (0, 1)]
        assert max(abs(v) for v in rel) > 0.01, rel
        assert env._rolled                                  # the change was declared (the world's trace takes it)


def test_look_alike_on_the_plate_does_not_count():
    from dapm_bench.tasks._cabinet import settle_on

    with opened("drawer_roll_retrieve", 1, "hard") as world:
        world.start("paused", 1.0)
        env = world.env
        p = env.xyz(env.plate)
        settle_on(env, env.others[0], p[:2], env.box(env.plate)["min"][2] + 0.012)
        world.wait_until(world.status()["sim_time"] + 1.0)
        assert env.check_success() is False


def test_hard_puts_the_look_alike_in_the_other_drawer():
    with opened("drawer_roll_retrieve", 0, "hard") as world:
        world.start("paused", 1.0)
        env = world.env
        world.wait_until(1.0)
        mate = env.where(env.others[0])
        assert env.where(env.item) == env.target and mate is not None and mate != env.target
        assert "drawer" not in env.task_instruction()
