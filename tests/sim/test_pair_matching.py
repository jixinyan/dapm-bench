"""pair_matching: two different items do not make a pair, and more than one item uncovered at a time breaks the
rule for good."""

import pytest

from helpers import opened, teleport

pytestmark = pytest.mark.sim


def test_pairs_under_every_cup():
    for tier, n in (("easy", 4), ("hard", 6)):
        with opened("pair_matching", 0, tier) as world:
            world.start("paused", 1.0)
            env = world.env
            assert env.cups.n == n and sorted(env.cup_of) == list(range(n))
            kinds = [k for k in env.kind_of]
            assert all(kinds.count(k) == 2 for k in kinds)
            assert all(env.cups.cover_of(a) == c for a, c in zip(env.items, env.cup_of))
            assert env.exposed() == []


def test_mismatched_items_do_not_count():
    from dapm_bench.tasks._hide import settle_at

    with opened("pair_matching", 1, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        a = 0
        b = next(i for i, k in enumerate(env.kind_of) if k != env.kind_of[0])
        p = env.xyz(env.plate)
        z = env.box(env.plate)["min"][2] + 0.012
        for i, dx in ((a, -0.035), (b, 0.035)):
            settle_at(env, env.items[i], (p[0] + dx, p[1]), z)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is False


def test_two_uncovered_at_once_breaks_the_rule():
    from dapm_bench.tasks._hide import set_kinematic

    with opened("pair_matching", 2, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        for k in (0, 1):
            p = env.cups.cups[k].get_pose().p
            set_kinematic(env.cups.cups[k], True)
            teleport(env.cups.cups[k], [float(p[0]), float(p[1]), float(p[2] + 0.12)])
        world.wait_until(world.status()["sim_time"] + 0.5)
        assert len(env.exposed()) == 2 and env.broken_at is None       # within the grace time
        world.wait_until(world.status()["sim_time"] + 1.2)
        assert env.broken_at is not None
        import solve.pair_matching as sol

        sol.solve(world)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is False
