"""tallest_bottle: the height gaps per tier, every top above the head camera's picture, only the tallest counts."""

import numpy as np
import pytest

from helpers import teleport
from test_tasks import built_seeds

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier,gap", [("easy", (0.03, 0.04)), ("hard", (0.008, 0.015))])
def test_heights_and_hidden_tops(tier, gap):
    from dapm_bench.tasks._detail import in_start_view

    for _, world in built_seeds("tallest_bottle", tier, want=2):
        env = world.env
        world.wait_until(0.5)
        h = sorted((float(env.box(b)["max"][2] - env.box(b)["min"][2]) for b in env.bottles), reverse=True)
        assert gap[0] - 0.003 <= h[0] - h[1] <= gap[1] + 0.003, h
        assert int(np.argmax([env.box(b)["max"][2] for b in env.bottles])) == env.target
        for k in range(len(env.bottles)):
            for p in env.top_points(k):
                assert not in_start_view(p), (k, p)


def test_second_tallest_on_the_plate_is_not_success():
    for _, world in built_seeds("tallest_bottle", "hard", want=1):
        env = world.env
        second = int(np.argsort(env.heights)[-2])
        b = env.bottles[second]
        p = env.plate.get_pose().p
        teleport(b, [float(p[0]), float(p[1]), float(b.get_pose().p[2]) - env.box(b)["min"][2] + float(p[2]) + 0.015])
        world.wait_until(world.status()["sim_time"] + 1.0)
        assert env.check_success() is False


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_head_depth_shows_no_top(tier):
    """What the head camera's depth shows of each bottle ends below its neck: the highest visible point of every
    bottle is under its true top by more than the hidden neck, so depth gives only a lower bound."""
    for _, world in built_seeds("tallest_bottle", tier, want=2):
        env = world.env
        cam = world.cams["head"]
        with world.scene_lock, world.clock.freeze():
            env._update_render()
            cam.take_picture()
            seg = np.asarray(cam.get_picture("Segmentation")[..., 1]).astype(np.int64)
            pos = np.asarray(cam.get_picture("Position"))[..., :3]
        model = np.asarray(cam.get_model_matrix(), float)
        for b in env.bottles:
            mask = np.isin(seg, env.entity_ids(b))
            top = env.box(b)["max"][2]
            if not mask.any():
                continue
            z = (pos[mask] @ model[:3, :3].T + model[:3, 3])[:, 2]
            assert z.max() < top - 0.03, (z.max(), top)
