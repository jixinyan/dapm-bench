"""The scene export's pure parts: the pose track's packing and which bodies it keeps."""

import numpy as np
import pytest

from dapm_bench.tools import export_scene as X


def _poses(frames: int, bodies: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = rng.uniform(-1.5, 1.5, size=(frames, bodies, 3))
    q = rng.normal(size=(frames, bodies, 4))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return np.concatenate([p, q], axis=-1)


def test_pack_round_trip_is_within_a_tenth_of_a_millimetre():
    poses = _poses(5, 4)
    back = X.unpack_track(X.pack_track(poses), 5, 4)
    assert np.abs(back[..., :3] - poses[..., :3]).max() <= X.POS_UNIT_M / 2 + 1e-9
    assert np.abs(back[..., 3:] - poses[..., 3:]).max() <= 1.0 / X.QUAT_SCALE


def test_pack_is_int16_little_endian_frame_major():
    poses = _poses(2, 3)
    raw = X.pack_track(poses)
    assert len(raw) == 2 * 3 * 7 * 2
    first = np.frombuffer(raw, dtype="<i2")[:7]
    assert first[0] == int(round(poses[0, 0, 0] / X.POS_UNIT_M))


def test_pack_refuses_positions_out_of_range():
    poses = _poses(1, 1)
    poses[0, 0, 0] = 4.0
    with pytest.raises(ValueError, match="out of range"):
        X.pack_track(poses)


def test_quaternion_sign_is_kept_continuous_for_interpolation():
    poses = _poses(3, 1)
    poses[1, 0, 3:] *= -1                      # the same rotation, the other sign
    fixed = X.continuous_quats(poses)
    for f in range(2):
        assert np.dot(fixed[f, 0, 3:], fixed[f + 1, 0, 3:]) >= 0
    assert np.allclose(np.abs(fixed[..., 3:]), np.abs(poses[..., 3:]))      # the same rotations


def test_moving_mask_keeps_only_bodies_that_move():
    poses = np.repeat(_poses(1, 3), 4, axis=0)
    poses[2, 1, 0] += 0.01                       # body 1 moves a centimetre
    assert X.moving_mask(poses).tolist() == [False, True, False]


def test_frame_steps_keep_the_last_frame():
    assert X.frame_steps(10, 3) == [0, 3, 6, 9]
    assert X.frame_steps(11, 3) == [0, 3, 6, 9, 10]


def test_simplify_welds_and_decimates_when_open3d_is_there():
    pytest.importorskip("open3d")
    import trimesh

    sphere = trimesh.creation.icosphere(subdivisions=4)
    v = sphere.vertices[sphere.faces].reshape(-1, 3)          # unwelded, as the robot's meshes come
    f = np.arange(len(v)).reshape(-1, 3)
    v2, f2, c2 = X.simplify(v, f, 0.1, colors=np.full((len(v), 3), 0.5))
    assert len(f2) <= 0.12 * len(f)
    assert len(v2) < len(f2)                                   # shared vertices
    assert c2.shape == (len(v2), 3) and np.allclose(c2, 0.5)


def test_flat_color_folds_only_textures_of_one_colour():
    from PIL import Image

    flat = Image.new("RGB", (8, 8), (51, 102, 204))
    assert np.allclose(X.flat_color(flat), [0.2, 0.4, 0.8])
    noisy = Image.fromarray(np.random.default_rng(0).integers(0, 255, (8, 8, 3), dtype=np.uint8))
    assert X.flat_color(noisy) is None
    assert X.flat_color(None) is None


def test_simplify_caps_the_triangles():
    pytest.importorskip("open3d")
    import trimesh

    sphere = trimesh.creation.icosphere(subdivisions=5)
    _, f2, _ = X.simplify(sphere.vertices, sphere.faces, 0.5, max_faces=1000)
    assert len(f2) <= 1000


def test_simplify_falls_back_to_clustering_where_quadric_decimation_stalls():
    pytest.importorskip("open3d")
    import trimesh

    sphere = trimesh.creation.icosphere(subdivisions=5)
    f = np.concatenate([sphere.faces] * 4)                    # every triangle four times: quadric gets stuck
    _, f2, _ = X.simplify(sphere.vertices, f, 0.05, max_faces=2000)
    assert len(f2) <= 3000


def test_srgb_to_linear():
    assert np.allclose(X.srgb_to_linear([0.0, 1.0]), [0.0, 1.0])
    assert np.isclose(X.srgb_to_linear(0.5), 0.214, atol=1e-3)


def test_bodies_that_leave_the_scene_are_marked_gone_with_a_zero_pose():
    poses = _poses(4, 2)
    poses[2:, 1, 2] = -5.0                  # body 1 falls away after frame 1
    out, gone = X.mark_gone(poses, limit_m=3.0)
    assert gone == 2
    assert np.all(out[2:, 1] == 0)          # an all-zero pose (no valid quaternion) means: not there
    assert np.array_equal(out[:2], poses[:2]) and np.array_equal(out[:, 0], poses[:, 0])
    X.pack_track(out)                       # now packs


def test_mark_gone_leaves_poses_in_range_alone():
    poses = _poses(3, 2)
    out, gone = X.mark_gone(poses)
    assert gone == 0 and np.array_equal(out, poses)
