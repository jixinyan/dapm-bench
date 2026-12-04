"""replay_video's arm tint: an arm turns its holder's colour in the render (needs a logged episode's state)."""

import colorsys
import json
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.sim

EPISODE = Path(__file__).resolve().parents[2] / "experiments/results/showcase/main/which_cup_full_easy_s3_coact"


def _hue(rgb: np.ndarray) -> float:
    r, g, b = (rgb / 255.0).tolist()
    return colorsys.rgb_to_hsv(r, g, b)[0] * 360.0


def test_a_tinted_arm_renders_in_its_holders_colour():
    if not (EPISODE / "server" / "state.npz").exists():
        pytest.skip("no logged episode here")
    import sapien

    from dapm_bench.sim.replay import load_state, restore
    from dapm_bench.sim.world import RealtimeTwin, prepare
    from dapm_bench.tools.replay_video import ArmTint, _scene_camera, camera_eye, look_at_quat

    meta = json.loads((EPISODE / "server" / "result.json").read_text())
    data = load_state(EPISODE / "server" / "state.npz")
    prepare()
    world = RealtimeTwin()
    world.open_task(meta["task"], int(meta["seed"]), meta.get("tier", "easy"))
    world.start("paused")
    try:
        scene = world.env.scene
        cam = _scene_camera(scene, "tint_test", (640, 360))
        eye, at = camera_eye("close", 0.0)
        cam.entity.set_pose(sapien.Pose(eye, look_at_quat(eye, at)))
        tint = ArmTint(scene)

        def shot(holders):
            with world.scene_lock:
                restore(scene, data, 900)
                tint.apply(holders)
                world.env._update_render()
                scene.update_render()
                cam.take_picture()
                return (np.asarray(cam.get_picture("Color"))[..., :3] * 255).clip(0, 255).astype(np.uint8)

        plain = shot({"left": None, "right": None})
        for who, (lo, hi) in (("manipulator", (20, 50)), ("perception", (200, 225))):
            tinted = shot({"left": who, "right": None})
            changed = np.abs(tinted.astype(int) - plain.astype(int)).sum(axis=2) > 40
            assert changed.sum() > 500, who                        # the arm shows the tint
            assert lo <= _hue(tinted[changed].mean(axis=0)) <= hi, who
        assert np.array_equal(shot({"left": None, "right": None}), plain)   # and an arm let go loses it
    finally:
        world.close()
