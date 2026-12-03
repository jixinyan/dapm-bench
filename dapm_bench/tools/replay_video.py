"""An episode rendered again from its state log (the server's ``--state-hz``: ``server/state.npz``), from cameras
the agents never had, at the log's frame rate: the showcase and teaser footage.

    python -m dapm_bench.tools.replay_video SERVER_DIR [--views front head left_wrist] [--size 1280x720]
        [--speed 1.0] [--out video.mp4] [--frames-dir DIR]

SERVER_DIR is a job's ``server`` folder (``result.json`` names the task, seed and tier). The scene is rebuilt from
them and every frame of the log is put back on it (sim/replay.py) before rendering. Views: ``front`` (a fixed
three-quarter view of the table), ``orbit`` (half a turn around the table over the episode), ``top``, and the
robot's own cameras (``head``, ``left_wrist``, ``right_wrist``). Several views are placed side by side, each at
``--size``. ``--speed`` 2 keeps every second frame. Runs in the RoboTwin venv; needs ffmpeg on PATH.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

ROBOT_CAMS = ("head", "left_wrist", "right_wrist")
#: where the table's working area is (world frame: x right, y away from the robot, z up)
TABLE_AT = np.array([0.0, 0.0, 0.76])


def look_at_quat(eye, at) -> list[float]:
    """w, x, y, z of a SAPIEN camera at ``eye`` looking at ``at`` (camera frame: x forward, y left, z up)."""
    eye, at = np.asarray(eye, float), np.asarray(at, float)
    fwd = (at - eye) / np.linalg.norm(at - eye)
    left = np.cross([0.0, 0.0, 1.0], fwd)
    left /= np.linalg.norm(left)
    up = np.cross(fwd, left)
    m = np.stack([fwd, left, up], axis=1)
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return [float(w), float(x), float(y), float(z)]


def camera_eye(view: str, u: float) -> tuple[np.ndarray, np.ndarray]:
    """Eye and look-at point of a scene view at episode fraction ``u`` (0..1)."""
    if view == "front":                       # across the table from the robot, a little to its right, above
        return np.array([0.55, 0.85, 1.35]), TABLE_AT + [0.0, -0.05, 0.0]
    if view == "top":
        return np.array([0.0, -0.05, 2.0]), TABLE_AT + [0.0, -0.04, 0.0]
    if view == "orbit":                       # a third of a turn on the far side of the table (the room's wall is
        a = np.deg2rad(30.0 + 120.0 * float(np.clip(u, 0.0, 1.0)))     # at the robot's left: keep clear of it)
        r, h = 1.05, 1.35
        return np.array([r * np.cos(a), r * np.sin(a), h]), TABLE_AT
    raise ValueError(f"unknown view {view!r}")


def frame_indices(n: int, speed: float) -> list[int]:
    """The log frames a video at ``speed`` times real time keeps (the log's own rate is the video's)."""
    if speed <= 0:
        raise ValueError("speed must be positive")
    return sorted({min(n - 1, int(round(k * speed))) for k in range(int(np.ceil(n / speed)))})


def _scene_camera(scene, name: str, size: tuple[int, int], fovy_deg: float = 50.0):
    return scene.add_camera(name, size[0], size[1], np.deg2rad(fovy_deg), 0.05, 10.0)


def _fit(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    import cv2

    if img.shape[1] == size[0] and img.shape[0] == size[1]:
        return img
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def render(server_dir: Path, out: Path, views=("front",), size=(1280, 720), speed: float = 1.0,
           frames_dir: Path | None = None) -> Path:
    import sapien

    from dapm_bench.sim.replay import load_state, restore
    from dapm_bench.sim.world import RealtimeTwin, prepare

    server_dir = Path(server_dir)
    meta = json.loads((server_dir / "result.json").read_text())
    data = load_state(server_dir / "state.npz")
    n = len(data["t"])
    keep = frame_indices(n, speed)
    prepare()
    world = RealtimeTwin()
    world.open_task(meta["task"], int(meta["seed"]), meta.get("tier", "easy"))
    world.start("paused")
    scene = world.env.scene
    cams = {v: _scene_camera(scene, f"replay_{v}", size) for v in views if v not in ROBOT_CAMS}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    width = size[0] * len(views)
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{width}x{size[1]}", "-r", f"{data['hz']:g}", "-i", "-", "-c:v", "libx264",
                             "-pix_fmt", "yuv420p", "-crf", "18", str(out)], stdin=subprocess.PIPE)
    try:
        for j, i in enumerate(keep):
            u = i / max(1, n - 1)
            with world.scene_lock:
                restore(scene, data, i)
                for v, cam in cams.items():
                    eye, at = camera_eye(v, u)
                    cam.entity.set_pose(sapien.Pose(eye, look_at_quat(eye, at)))
                world.env._update_render()       # the wrist cameras follow the arms
                scene.update_render()
                tiles = []
                robot = [v for v in views if v in ROBOT_CAMS]
                obs = world.observe(robot, robot_mask=False, depth=False, parts=False, charge=False) if robot else {}
                for v in views:
                    if v in ROBOT_CAMS:
                        tiles.append(_fit(np.asarray(obs["images"][v])[..., :3], size))
                    else:
                        cams[v].take_picture()
                        rgba = np.asarray(cams[v].get_picture("Color"))
                        tiles.append((rgba[..., :3] * 255).clip(0, 255).astype(np.uint8))
            frame = np.concatenate(tiles, axis=1)
            if frames_dir is not None and j % 30 == 0:
                from PIL import Image

                Path(frames_dir).mkdir(parents=True, exist_ok=True)
                Image.fromarray(frame).save(Path(frames_dir) / f"{data['t'][i]:08.2f}.jpg", quality=90)
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
        world.close()
    if proc.returncode:
        raise RuntimeError(f"ffmpeg failed writing {out}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("server_dir", type=Path)
    ap.add_argument("--views", nargs="+", default=["front"])
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--frames-dir", type=Path, help="also save one still per second of video here")
    args = ap.parse_args(argv)
    w, h = (int(x) for x in args.size.lower().split("x"))
    out = args.out or args.server_dir / f"replay_{'_'.join(args.views)}.mp4"
    print(render(args.server_dir, out, args.views, (w, h), args.speed, args.frames_dir))


if __name__ == "__main__":
    main()
