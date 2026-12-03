"""lidded_pots (and the pot hider of tasks/_pots.py): the pots are hollow and their lids sit on, a lid lifted or
moved off reveals the pot, a lid not fully on is a clue, and a distractor on the plate does not count."""

import numpy as np
import pytest

from helpers import opened, teleport

pytestmark = pytest.mark.sim


def dev_seed(task: str, tier: str, k: int = 0) -> int:
    """The ``k``-th dev seed recorded for ``task`` in ``tier`` (its scene builds and hides what it must), else
    ``k``."""
    import json
    from pathlib import Path

    f = Path(__file__).resolve().parents[2] / "dapm_bench" / "seeds" / f"{task}.json"
    try:
        return int(json.loads(f.read_text())[tier]["dev"][k])
    except (OSError, KeyError, IndexError, ValueError):
        return k


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_pots_hold_food_under_lids(tier):
    with opened("lidded_pots", dev_seed("lidded_pots", tier), tier) as world:
        world.start("paused", 1.0)
        world.wait_until(1.0)
        env = world.env
        pots = env.pots
        assert len(pots.slots()) == (3 if tier == "easy" else 4)
        assert all(pots.hidden(k) and not pots.revealed(k) for k in range(len(pots.pots)))
        assert pots.slot_of(env.food) == env.target_pot
        assert len(env.distractors) == (0 if tier == "easy" else 2)
        pot = pots.pots[env.target_pot]
        v = env.world_vertices(env.food)
        # the food rests on the pot's floor, under the closed lid
        assert abs(v[:, 2].min() - pot.floor_z()) < 0.01
        assert v[:, 2].max() < pot.floor_z() + pot.free_height()
        info = pots.reveal_info(env.target_pot)
        assert info["grasp"][2] < info["knob_top"] and info["lift"] > 0.1


def test_lifting_the_lid_reveals_and_lid_ajar_is_a_clue():
    with opened("lidded_pots", dev_seed("lidded_pots", "easy", 1), "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        pots, k = env.pots, env.target_pot
        assert env.passive_ok({}, {}) == (True, "ok")
        lid = pots.pots[k].lid
        p = np.asarray(lid.get_pose().p, float)
        teleport(lid, [p[0] + 0.02, p[1], p[2] + 0.004])
        assert env.passive_ok({}, {})[1] == f"clue:lid_{k}_not_on"
        teleport(lid, [p[0], p[1], p[2] + 0.13])
        assert pots.revealed(k) and not pots.hidden(k)
        assert pots.pots[k].lid_lift() > 0.12
        teleport(lid, [p[0] + 0.25, p[1] - 0.2, p[2]])
        assert pots.revealed(k)


def test_distractor_on_plate_or_food_in_pot_does_not_count():
    from dapm_bench.tasks._hide import settle_at

    with opened("lidded_pots", dev_seed("lidded_pots", "hard", 2), "hard") as world:
        world.start("paused", 1.0)
        env = world.env
        p = env.xyz(env.plate)
        z = env.box(env.plate)["min"][2] + 0.012
        settle_at(env, env.distractors[0], p[:2], z)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is False
        teleport(env.distractors[0], [p[0], p[1] - 0.25, p[2] + 0.3])      # away (off the table)
        settle_at(env, env.food, (p[0] + 0.02, p[1]), z)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is True
