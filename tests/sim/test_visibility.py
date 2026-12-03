import numpy as np
import pytest

from helpers import opened

pytestmark = pytest.mark.sim


def test_robot_visible_and_point_behind_table():
    from dapm_bench.validate.visibility import point_visible, visible_pixels

    with opened() as world:
        world.start("paused", 1.0)
        px = visible_pixels(world, ["head"], world.robot_ids.tolist())
        assert px["head"] > 0
        assert point_visible(world, "head", np.array([0.0, 0.0, 0.69])) is False  # 5 cm under the table top
        assert point_visible(world, "head", np.array([0.0, 0.1, 0.9])) is True    # in the air above the table
        assert point_visible(world, "head", np.array([0.0, -2.0, 1.0])) is False  # behind the camera


def test_visibility_does_not_move_time():
    from dapm_bench.validate.visibility import visible_pixels

    with opened() as world:
        world.start("paused", 1.0)
        visible_pixels(world, ["head", "left_wrist", "right_wrist"], [1, 2, 3])
        assert world.status()["sim_time"] == 0.0
