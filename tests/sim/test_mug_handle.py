"""mug_handle: the handle starts towards the robot behind the book; its own pixels are the clue check; the handle must
end pointing right."""

import numpy as np
import pytest

from helpers import opened, teleport
from test_tasks import built_seeds

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_handle_starts_towards_the_robot_and_hidden(tier):
    from dapm_bench.tasks.mug_handle import mug_handle

    for _, world in built_seeds("mug_handle", tier, want=2):
        env = world.env
        off = abs((env.handle_dir_deg() + 90.0 + 180.0) % 360.0 - 180.0)      # from -y
        assert off <= mug_handle.SPREAD_DEG[tier] + 5.0
        assert env.handle_deg() > mug_handle.MAX_HANDLE_DEG[tier]
        b, a = env.box(env.book), env.axis_point()
        assert b["max"][1] < env.box(env.mug)["min"][1] and b["min"][0] < a[0] < b["max"][0]


def test_turned_handle_is_a_clue():
    """Turned to the side, past the book, the handle shows to the head camera and the passive check fails."""
    from dapm_bench.tasks.base import quat_mul, quat_z
    from dapm_bench.validate.seeds import check_episode

    for _, world in built_seeds("mug_handle", "easy", want=1):
        env = world.env
        assert check_episode(world)[0] is True
        p, q = env.mug.get_pose().p, list(env.mug.get_pose().q)
        teleport(env.mug, [float(p[0]), float(p[1]) + 0.04, float(p[2])],
                 quat_mul(quat_z(np.radians(90.0 - env.handle_dir_deg())), q))      # handle to +y, over the body
        ok, why = check_episode(world)
        assert ok is False and ("handle" in why or "point" in why), why


def test_handle_must_point_right():
    from teleports import mug_handle as solve
    from dapm_bench.tasks.base import quat_mul, quat_z

    with opened("mug_handle", 0, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        solve(world)
        world.wait_until(0.6)
        assert env.check_success() is True
        p, q = env.mug.get_pose().p, list(env.mug.get_pose().q)
        teleport(env.mug, p, quat_mul(quat_z(np.radians(90.0)), q))           # handle to +y: on the coaster, wrong way
        world.wait_until(1.2)
        assert env.check_success() is False
