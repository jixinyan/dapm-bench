"""shell_game: the item shows only until the raised cup comes down, the swaps never let two cups meet and carry
the item along, and lifting a wrong cup ends the game."""

import numpy as np
import pytest

from helpers import opened, teleport

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_paths_keep_cups_apart(tier):
    with opened("shell_game", 0, tier) as world:
        world.start("paused", 1.0)
        env = world.env
        sh = env.shuffle
        n_swaps = 2 if tier == "easy" else 4
        assert len(sh.swaps) == n_swaps
        gap = min(np.linalg.norm(a - b) for t in np.arange(sh.swaps[0].t0, sh.end, 0.02)
                  for i, a in sh.xy_at(t).items() for j, b in sh.xy_at(t).items() if i < j)
        assert gap > 2 * env.cups.rim_r + 0.005
        assert sh.final.index(env.target_cup) != env.target_cup      # the item's cup ends at another place


def test_item_shows_then_is_carried_under_its_cup():
    from dapm_bench.validate.visibility import visible_pixels

    with opened("shell_game", 1, "hard") as world:
        world.start("paused", 1.0)
        env = world.env
        k = env.target_cup
        ids = env.key_entity_ids()
        assert visible_pixels(world, ["head"], ids)["head"] > 200          # the raised cup shows it
        assert env.cups.rim_lift(k) > 0.1
        world.wait_until(env.shuffle_end + 1.0)
        assert env.freed
        assert visible_pixels(world, ["head"], ids)["head"] == 0
        assert env.cups.cover_of(env.item) == k
        place = env.shuffle.final.index(k)
        assert np.linalg.norm(env.cups.axis_xy(k) - np.asarray(env.shuffle.places[place])) < 0.01
        assert all(env.cups.resting(j) for j in range(3))


def test_wrong_guess_fails():
    from dapm_bench.tasks._hide import set_kinematic

    with opened("shell_game", 2, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        world.wait_until(env.shuffle_end + 1.0)
        wrong = (env.target_cup + 1) % 3
        p = env.cups.cups[wrong].get_pose().p
        set_kinematic(env.cups.cups[wrong], True)
        teleport(env.cups.cups[wrong], [float(p[0]), float(p[1]), float(p[2] + 0.08)])
        world.wait_until(world.status()["sim_time"] + 0.3)
        assert env.guessed == [wrong]
        import solve.shell_game as sol

        sol.solve(world)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is False
