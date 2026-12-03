"""Task-specific checks beyond the common ones of test_tasks.py."""

import numpy as np
import pytest

from helpers import opened

pytestmark = pytest.mark.sim


def test_turntable_carries_objects():
    """easy: 3 deg/s, so 10 s turn every object about 30 deg round the centre (in the turn's direction)."""
    with opened("turntable_pick", 0, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        before = [env.azimuth_deg(k) for k in range(3)]
        world.wait_until(10.0)
        after = [env.azimuth_deg(k) for k in range(3)]
        turned = [((a - b + 180) % 360 - 180) * env.turn_dir for a, b in zip(after, before)]
        assert all(abs(t - 30.0) <= 5.0 for t in turned), turned


@pytest.mark.parametrize("tier,spread", [("easy", 70.0), ("hard", 30.0)])
def test_mug_handle_starts_turned_away(tier, spread):
    """The handle starts pointing away from the robot (+y), within the tier's spread."""
    for seed in (0, 1, 2):
        with opened("mug_handle", seed, tier) as world:
            env = world.env
            d = env.handle_point()[:2] - np.asarray(env.mug.get_pose().p[:2], float)
            off = abs(np.degrees(np.arctan2(d[1], d[0])) - 90.0)
            assert off <= spread + 5.0, (seed, off)
            assert env.handle_deg() > 30.0


def test_lift_needs_both_hands():
    """The basket lifted level with the target in it is not enough: no gripper holds it."""
    from teleports import SOLVE

    with opened("find_then_lift", 3, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        SOLVE["find_then_lift"](world)
        assert env.check_success() is True
        del env.hands_on                       # back to the real contact check
        assert env.hands_on(env.baskets[env.target_basket]) == set()
        assert env.check_success() is False


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_tray_and_object_stay_on_the_table(tier):
    """The table's far edge is at y = 0.35: the tray must lie wholly on it, the object within it."""
    from test_tasks import built_seeds

    for _, world in built_seeds("pull_tray_retrieve", tier, want=3):
        env = world.env
        assert env.world_vertices(env.tray)[:, 1].max() < 0.35
        assert env.object.get_pose().p[1] < 0.33


def test_holding_the_object_over_the_plate_is_not_success():
    from teleports import SOLVE

    with opened("turntable_pick", 0, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        SOLVE["turntable_pick"](world)
        world.wait_until(0.6)
        assert env.check_success() is True
        env.grippers_open = lambda: False
        assert env.check_success() is False
