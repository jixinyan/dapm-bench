"""fewest_in_drawers: the counts have one fewest; the block in another drawer, or a block taken out of its
drawer, does not count."""

import pytest

from helpers import opened

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_counts(tier):
    with opened("fewest_in_drawers", 0, tier) as world:
        world.start("paused", 1.0)
        env = world.env
        counts = env.start_counts
        low = min(counts)
        assert counts.count(low) == 1 and all(1 <= c <= 4 for c in counts)
        assert len(counts) == (6 if tier == "hard" else 3)
        gap = sorted(counts)[1] - low
        assert gap == 1 if tier == "hard" else gap >= 2
        world.wait_until(1.0)
        assert env.counts_now() == dict(zip(env.places(), counts))


def test_block_in_the_wrong_drawer_does_not_count():
    from dapm_bench.tasks._cabinet import settle_on

    with opened("fewest_in_drawers", 1, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        other = [p for p in env.places() if p != env.fewest][0]
        x, y, floor = env.free_spot(other)
        settle_on(env, env.loose, (x, y), floor + 0.002)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is False


def test_moving_another_block_does_not_count():
    import importlib

    from dapm_bench.tasks._cabinet import settle_on

    solve = importlib.import_module("solve.fewest_in_drawers")
    with opened("fewest_in_drawers", 2, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        solve.solve(world)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is True
        victim = env.blocks[[p for p in env.places() if p != env.fewest][0]][0]
        settle_on(env, victim, (0.0, -0.28), 0.75)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is False


def test_drawer_left_open_does_not_count():
    import importlib

    solve = importlib.import_module("solve.fewest_in_drawers")
    with opened("fewest_in_drawers", 3, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        solve.solve(world)
        other = [p for p in env.places() if p != env.fewest][0]
        cab = env.cabinets[other[0]]
        cab.drive(other[1], 0.15)
        world.wait_until(world.status()["sim_time"] + 0.5)
        cab.drive(other[1], 0.0)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert not cab.is_closed(other[1]) and env.check_success() is False
