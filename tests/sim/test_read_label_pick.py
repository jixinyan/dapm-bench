"""read_label_pick: the labels face away from the head camera, a can turned round is a clue, and only the described
can counts."""

import numpy as np
import pytest

from helpers import teleport
from test_tasks import built_seeds

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_labels_face_away_and_target_unique(tier):
    from dapm_bench.tasks._detail import HEAD_EYE

    for _, world in built_seeds("read_label_pick", tier, want=2):
        env = world.env
        world.wait_until(0.5)
        assert len(env.cans) == env.N[tier]
        assert env.ids.count(env.target_id) == 1 and env.ids[env.target] == env.target_id
        for k, can in enumerate(env.cans):
            p = np.asarray(can.get_pose().p)
            away = np.degrees(np.arctan2(p[1] - HEAD_EYE[1], p[0] - HEAD_EYE[0]))
            off = abs((env.face_dir_deg(k) - away + 180.0) % 360.0 - 180.0)
            assert off <= env.JITTER_DEG + 3.0, (k, off)


def test_turned_can_is_a_clue():
    from dapm_bench.tasks.base import quat_mul, quat_z
    from dapm_bench.validate.seeds import check_episode

    for _, world in built_seeds("read_label_pick", "easy", want=1):
        env = world.env
        assert check_episode(world) == (True, "ok")
        can = env.cans[env.target]
        teleport(can, can.get_pose().p, quat_mul(quat_z(np.pi), list(can.get_pose().q)))    # label to the robot
        assert check_episode(world)[0] is False


def test_other_can_on_the_plate_is_not_success():
    for _, world in built_seeds("read_label_pick", "hard", want=1):
        env = world.env
        p = env.plate.get_pose().p
        wrong = next(k for k in range(len(env.cans)) if k != env.target)
        teleport(env.cans[wrong], [float(p[0]), float(p[1]), float(p[2]) + 0.02])
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is False
