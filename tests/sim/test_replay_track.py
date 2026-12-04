"""replay_video's gaps and screen tracking on a logged episode (needs its state log)."""

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.sim

EPISODE = Path(__file__).resolve().parents[2] / "experiments/results/showcase/main/which_cup_full_easy_s3_coact"


@pytest.fixture
def server():
    if not (EPISODE / "server" / "state.npz").exists():
        pytest.skip("no logged episode here")
    return EPISODE / "server"


def test_gaps_cover_the_episode_and_start_with_the_arms_apart(server, tmp_path):
    from dapm_bench.tools.replay_video import gaps

    out = json.loads(gaps(server, tmp_path / "gaps.json", hz=1.0).read_text())
    assert len(out["t"]) == len(out["gap"]) > 30
    assert out["t"] == sorted(out["t"])
    assert out["gap"][0] > 0.3                        # at the start pose the arms are half a metre apart
    assert all(0.0 <= g < 2.0 for g in out["gap"])


def test_a_tracked_clip_knows_where_the_grippers_are(server, tmp_path):
    from dapm_bench.tools.replay_video import render

    out = render(server, tmp_path / "clip.mp4", ("close",), (640, 360), 1.0, t_from=0.0, t_to=1.0,
                 move="arc:10", track=True)
    side = json.loads(Path(f"{out}.json").read_text())
    assert len(side["gap"]) == side["frames"] == len(side["track"]["left_grip"]) > 10
    lu, lv, lvis = side["track"]["left_grip"][0]
    ru, rv, rvis = side["track"]["right_grip"][0]
    assert lvis and rvis and abs(lu - ru) > 80        # both grippers in frame, apart on screen
    assert side["track"]["left_camera"][0][2] == 1
    assert side["move"] == "arc:10"


def test_look_at_matrices_project_as_the_sapien_camera_does(server):
    """The teaser redraws overlays from a view's eye, aim and field of view: these must project world points onto
    the same pixels as the scene camera that rendered the frame."""
    import numpy as np
    import sapien

    from dapm_bench.tools.replay_video import (FOVY_DEG, _open, _scene_camera, camera_eye, camera_move,
                                                look_at_matrices, look_at_quat, project)

    meta, data, world = _open(server)
    try:
        cam = _scene_camera(world.env.scene, "proj_test", (640, 360))
        eye, at = camera_move(*camera_eye("eye:0.75,0.45,1.05@0,-0.15,0.85", 0.0), "arc:20", 0.2)
        cam.entity.set_pose(sapien.Pose(eye, look_at_quat(eye, at)))
        world.env.scene.update_render()
        pts = np.array([[0.0, -0.1, 0.76], [0.25, 0.1, 0.9], [-0.3, -0.2, 0.8]])
        theirs = project(pts, cam.get_intrinsic_matrix(), cam.get_extrinsic_matrix(), (640, 360))
        K, ext = look_at_matrices(eye, at, FOVY_DEG, (640, 360))
        ours = project(pts, K, ext, (640, 360))
        assert np.allclose(theirs[:, :2], ours[:, :2], atol=0.5)
    finally:
        world.close()
