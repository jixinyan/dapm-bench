"""dapm_bench.sim.replay: an episode's full state log (articulations and moving bodies) and its replay, with fakes
standing in for SAPIEN's scene (no simulator)."""

import numpy as np
import pytest

from dapm_bench.sim.replay import StateLog, load_state, restore


class Pose:
    def __init__(self, p, q=(1.0, 0.0, 0.0, 0.0)):
        self.p, self.q = np.asarray(p, float), np.asarray(q, float)


class Body:
    def __init__(self, name, p, dynamic=True):
        self.name, self.pose, self.dynamic = name, Pose(p), dynamic

    def set_pose(self, pose):
        self.pose = Pose(pose.p, pose.q)


class Art:
    def __init__(self, name, dof):
        self.name, self.root_pose, self.qpos = name, Pose([0, 0, 0]), np.zeros(dof)

    def set_root_pose(self, pose):
        self.root_pose = Pose(pose.p, pose.q)

    def set_qpos(self, q):
        self.qpos = np.asarray(q, float)


class Scene:
    def __init__(self):
        self.arts = [Art("robot", 3), Art("cabinet", 1)]
        self.bodies = [Body("cup", [0.1, 0, 0.75]), Body("cup", [0.2, 0, 0.75]), Body("table", [0, 0, 0.7], False)]

    def get_all_articulations(self):
        return self.arts

    def get_all_actors(self):
        return self.bodies


def _moving(body):
    return body.dynamic


def test_a_log_keeps_every_frame_and_saves_with_names(tmp_path):
    scene = Scene()
    log = StateLog(scene, hz=10, is_moving=_moving)
    for k in range(5):
        scene.arts[0].qpos = np.full(3, k * 0.1)
        scene.bodies[0].pose = Pose([0.1, 0, 0.75 + k * 0.01])
        log.maybe_add(k * 0.05)            # 20 Hz of physics ticks, 10 Hz of log
    path = log.save(tmp_path / "state.npz")
    data = load_state(path)
    assert list(data["t"]) == pytest.approx([0.0, 0.1, 0.2])
    assert data["body_names"] == ["cup", "cup"]           # the table never moves: not logged
    assert data["art_names"] == ["robot", "cabinet"]
    assert data["qpos"][0].shape == (3, 3) and data["qpos"][1].shape == (3, 1)
    assert data["body_pose"].shape == (3, 2, 7)
    assert data["body_pose"][2, 0, 2] == pytest.approx(0.79)


def test_restore_puts_a_frame_back_on_a_rebuilt_scene(tmp_path):
    scene = Scene()
    log = StateLog(scene, hz=10, is_moving=_moving)
    scene.arts[1].qpos = np.array([0.25])
    scene.bodies[1].pose = Pose([0.3, 0.1, 0.8], [0.0, 1.0, 0.0, 0.0])
    log.maybe_add(0.0)
    data = load_state(log.save(tmp_path / "s.npz"))
    fresh = Scene()
    restore(fresh, data, 0, is_moving=_moving)
    assert fresh.arts[1].qpos == pytest.approx([0.25])
    assert fresh.bodies[1].pose.p == pytest.approx([0.3, 0.1, 0.8])
    assert fresh.bodies[1].pose.q == pytest.approx([0.0, 1.0, 0.0, 0.0])


def test_restore_refuses_a_scene_built_differently(tmp_path):
    scene = Scene()
    log = StateLog(scene, hz=10, is_moving=_moving)
    log.maybe_add(0.0)
    data = load_state(log.save(tmp_path / "s.npz"))
    other = Scene()
    other.bodies[0].name = "mug"
    with pytest.raises(ValueError, match="not the scene"):
        restore(other, data, 0, is_moving=_moving)


def test_camera_views_look_at_the_table_and_speed_keeps_every_kth_frame():
    from dapm_bench.tools.replay_video import TABLE_AT, camera_eye, frame_indices, look_at_quat

    for view in ("front", "top", "orbit"):
        for u in (0.0, 0.5, 1.0):
            eye, at = camera_eye(view, u)
            assert eye[2] > TABLE_AT[2] + 0.4                       # above the table
            q = np.asarray(look_at_quat(eye, at))
            assert np.linalg.norm(q) == pytest.approx(1.0)
            w, x, y, z = q                                          # the camera's x axis points at the target
            fwd = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
            assert fwd == pytest.approx((at - eye) / np.linalg.norm(at - eye), abs=1e-6)
    assert frame_indices(10, 1.0) == list(range(10))
    assert frame_indices(10, 2.0) == [0, 2, 4, 6, 8]
    assert camera_eye("orbit", 0.0)[0] != pytest.approx(camera_eye("orbit", 1.0)[0])
    assert all(camera_eye("orbit", u)[0][1] > 0.4 for u in (0.0, 0.5, 1.0))     # always across the table


def test_save_while_the_physics_thread_is_mid_frame_keeps_only_whole_frames(tmp_path):
    # the server saves the log when the episode ends while physics may still be adding a frame: t got one more
    # entry than the poses (seen live: "cannot reshape array of size 241388 into shape (17243,2,7)")
    scene = Scene()
    log = StateLog(scene, hz=10, is_moving=_moving)
    for k in range(3):
        log.maybe_add(k * 0.1)
    log.t.append(0.3)                       # a frame begun, its poses not yet appended
    data = load_state(log.save(tmp_path / "state.npz"))
    assert len(data["t"]) == 3
    assert data["body_pose"].shape == (3, 2, 7) and data["art_root"].shape == (3, 2, 7)
