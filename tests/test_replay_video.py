"""dapm_bench/tools/replay_video.py's pure parts: who holds each arm when, which log frames a clip keeps, the views."""

import numpy as np

from dapm_bench.tools.replay_video import TABLE_AT, camera_eye, clip_frames, owners_at

START = {"left": "manipulator", "right": "perception"}
CHANGES = [{"t": 69.3, "left": "manipulator", "right": "manipulator"},
           {"t": 101.3, "left": "manipulator", "right": "perception"}]


def test_owners_follow_the_handovers():
    assert owners_at(START, CHANGES, 0.0) == START
    assert owners_at(START, CHANGES, 69.29)["right"] == "perception"
    assert owners_at(START, CHANGES, 69.3)["right"] == "manipulator"      # a change at exactly t counts
    assert owners_at(START, CHANGES, 101.3)["right"] == "perception"
    assert owners_at(START, [], 500.0) == START


def test_clip_frames_cover_the_range():
    times = np.arange(301) / 30.0                                         # 0..10 s at 30 Hz
    keep = clip_frames(times, 2.0, 4.0, 2.0)
    assert len(keep) == 30 and keep[0] >= 60 and keep[-1] <= 120
    assert keep == sorted(keep)
    assert clip_frames(times, None, None, 1.0) == list(range(301))


def test_close_views_sit_nearer_the_table():
    front, at_f = camera_eye("front", 0.0)
    close, at_c = camera_eye("close", 0.0)
    assert np.allclose(at_c, at_f + [0.0, 0.0, 0.05])          # aimed a little higher, to keep the arms in frame
    assert np.isclose(np.linalg.norm(close - at_c), 0.75 * np.linalg.norm(front - at_f))
    assert np.allclose((close - at_c) / np.linalg.norm(close - at_c), (front - at_f) / np.linalg.norm(front - at_f))
    square, at_s = camera_eye("square", 0.0)                   # a square frame is narrower: step back
    assert np.allclose(at_s, at_c)
    assert np.isclose(np.linalg.norm(square - at_s), 0.95 * np.linalg.norm(front - at_f))
    assert TABLE_AT.shape == (3,)


def test_mirrored_views_look_from_the_other_side():
    for view in ("close", "square"):
        eye, at = camera_eye(view, 0.0)
        m_eye, m_at = camera_eye(f"{view}_mirror", 0.0)
        assert np.allclose(m_eye, eye * [-1, 1, 1]) and np.allclose(m_at, at * [-1, 1, 1])


def test_overhead_looks_down_from_a_metre():
    eye, at = camera_eye("overhead", 0.0)
    assert np.isclose(eye[2] - at[2], 1.0) and np.linalg.norm((eye - at)[:2]) < 0.02
    top, _ = camera_eye("top", 0.0)
    assert eye[2] < top[2]


def test_arm_gap_is_the_least_distance_between_the_two_chains():
    from dapm_bench.tools.replay_video import arm_gap

    left = {"base": [0, 0, 0], "tip": [0, 0, 1]}                      # a vertical segment at x = 0
    right = {"base": [0.3, 0, 0], "tip": [0.3, 0, 1]}                  # a parallel one 30 cm away
    assert np.isclose(arm_gap([left["base"], left["tip"]], [right["base"], right["tip"]]), 0.3)
    crossing = [[0.1, -1, 0.5], [0.1, 1, 0.5]]                           # passes 10 cm from the first segment
    assert np.isclose(arm_gap([left["base"], left["tip"]], crossing), 0.1)
    bent = [[1, 0, 0], [1, 0, 1], [0.05, 0, 1]]                           # its last segment ends 5 cm from the tip
    assert np.isclose(arm_gap([left["base"], left["tip"]], bent), 0.05)
    assert arm_gap([left["base"], left["tip"]], [[0, 0, 0.5], [0, 0, 0.6]]) == 0.0


def test_points_project_to_pixels_like_an_opencv_camera():
    from dapm_bench.tools.replay_video import project

    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    ext = np.hstack([np.eye(3), [[0.0], [0.0], [2.0]]])                  # world origin 2 m in front of the camera
    px = project(np.array([[0.0, 0.0, 0.0], [0.2, -0.1, 0.0], [0.0, 0.0, -3.0]]), K, ext, (640, 480))
    assert np.allclose(px[0][:2], [320, 240]) and px[0][2] == 1
    assert np.allclose(px[1][:2], [320 + 500 * 0.1, 240 - 500 * 0.05]) and px[1][2] == 1
    assert px[2][2] == 0                                                  # behind the camera: not visible


def test_camera_moves_keep_their_aim_and_centre_on_the_base_view():
    from dapm_bench.tools.replay_video import camera_move

    eye, at = camera_eye("close", 0.0)
    for move in ("arc:16", "push:0.12", "rise:0.1"):
        e0, a0 = camera_move(eye, at, move, 0.0)
        e1, a1 = camera_move(eye, at, move, 1.0)
        assert np.allclose(a0, at) and np.allclose(a1, at)
        assert not np.allclose(e0, e1)
    e0, _ = camera_move(eye, at, "arc:16", 0.0)
    e1, _ = camera_move(eye, at, "arc:16", 1.0)
    assert np.isclose(np.linalg.norm(e0 - at), np.linalg.norm(eye - at))            # an arc keeps its distance
    assert np.isclose(e0[2], eye[2]) and np.isclose(e1[2], eye[2])
    ang = np.degrees(np.arccos(np.dot((e0 - at)[:2], (e1 - at)[:2]) /
                                (np.linalg.norm((e0 - at)[:2]) * np.linalg.norm((e1 - at)[:2]))))
    assert np.isclose(ang, 16.0)
    em, _ = camera_move(eye, at, "arc:16", 0.5)
    assert np.allclose(em, eye)                                          # the middle of the clip is the base view
    p0, _ = camera_move(eye, at, "push:0.12", 0.0)
    p1, _ = camera_move(eye, at, "push:0.12", 1.0)
    assert np.isclose(np.linalg.norm(p1 - at) / np.linalg.norm(p0 - at), 0.88, atol=1e-6)
    assert np.allclose(camera_move(eye, at, None, 0.3)[0], eye)


def test_a_view_can_name_its_own_eye_and_aim():
    eye, at = camera_eye("eye:0.75,0.45,1.05@0,-0.15,0.85", 0.3)
    assert np.allclose(eye, [0.75, 0.45, 1.05]) and np.allclose(at, [0.0, -0.15, 0.85])
    m_eye, m_at = camera_eye("eye:0.75,0.45,1.05@0,-0.15,0.85_mirror", 0.0)
    assert np.allclose(m_eye, [-0.75, 0.45, 1.05]) and np.allclose(m_at, [0.0, -0.15, 0.85])


def test_look_at_projection_matches_the_opencv_form():
    """A scene camera's pixels follow from its eye, aim and vertical field of view alone (the teaser redraws
    overlays from these), the same as projecting through the camera's own matrices."""
    from dapm_bench.tools.replay_video import look_at_matrices, project

    eye, at = camera_eye("close", 0.0)
    K, ext = look_at_matrices(eye, at, 50.0, (1280, 720))
    assert np.allclose(project(np.array([at]), K, ext, (1280, 720))[0], [640, 360, 1])   # the aim is the centre
    above = project(np.array([at + [0.0, 0.0, 0.1]]), K, ext, (1280, 720))[0]
    assert above[1] < 360 and abs(above[0] - 640) < 1e-6                                  # up is up on screen
    right_of_robot = project(np.array([at + [0.2, 0.0, 0.0]]), K, ext, (1280, 720))[0]
    assert right_of_robot[0] < 640               # seen from across the table, the robot's right is screen left
