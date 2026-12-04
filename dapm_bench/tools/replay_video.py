"""An episode rendered again from its state log (the server's ``--state-hz``: ``server/state.npz``), from cameras
the agents never had, at the log's frame rate: the showcase and teaser footage.

    python -m dapm_bench.tools.replay_video SERVER_DIR [--views front head left_wrist] [--size 1280x720]
        [--speed 1.0] [--from SEC] [--to SEC] [--owners PAIR_JSON] [--out video.mp4] [--frames-dir DIR]

SERVER_DIR is a job's ``server`` folder (``result.json`` names the task, seed and tier). The scene is rebuilt from
them and every frame of the log is put back on it (sim/replay.py) before rendering. Views: ``front`` (a fixed
three-quarter view of the table), ``close`` (the same, at 75 % of its distance, aimed 5 cm higher), ``square`` (the
close view stepped back to 95 %, for a square frame), each of these two ``_mirror``ed (from the table's other side), ``orbit`` (half a turn around the table over the episode), ``top``, ``overhead`` (top, from a metre), and the robot's own cameras
(``head``, ``left_wrist``, ``right_wrist``). Several views are placed side by side, each at ``--size``. ``--speed`` 2
keeps every second frame; ``--from``/``--to`` keep the simulated seconds [from, to). ``--owners`` (a pair's
``pair.json``) tints each arm in the colour of the agent holding it, frame by frame, as the project page does.
``--move`` moves the scene cameras over the clip (``arc:16`` turns 16 degrees round the table, centred on the
view; ``push:0.12`` closes in by 12 %; ``rise:0.1`` lifts by 10 cm), eased in and out. Next to the video,
``<out>.json`` says which simulated second each frame shows, who held the arms when, how far apart the two arms'
centre lines were (``gap``, metres) and, with ``--track``, where the wrist cameras, the grippers and any
``--track-actors`` were in the first scene view's pixels. ``--gaps-only OUT`` writes just the gaps of the whole
episode (at ``--hz``), rendering nothing: the teaser keeps only footage where the arms stay apart.
Runs in the RoboTwin venv; needs ffmpeg on PATH.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

ROBOT_CAMS = ("head", "left_wrist", "right_wrist")
#: each arm's links (as the project page's 3D replay has them)
ARM_LINKS = {"left": tuple(f"fl_{n}" for n in ("base_link", *(f"link{i}" for i in range(1, 9)))) + ("left_camera",),
             "right": tuple(f"fr_{n}" for n in ("base_link", *(f"link{i}" for i in range(1, 9)))) + ("right_camera",)}
#: an arm's colour while an agent holds it (the page's: Manipulation agent amber, Perception agent blue)
HOLDER_RGB = {"manipulator": (0.831, 0.553, 0.165), "perception": (0.294, 0.604, 0.941)}
#: how strongly a held arm glows in its holder's colour: its textures are mostly black, which a base colour alone
#: cannot tint
TINT_EMISSION = 0.4
#: where the table's working area is (world frame: x right, y away from the robot, z up)
TABLE_AT = np.array([0.0, 0.0, 0.76])


#: an arm's centre line: base to wrist, then each finger and the wrist camera off the wrist
ARM_CHAIN = ("base_link", *(f"link{i}" for i in range(1, 7)))
ARM_TIPS = ("link7", "link8")


def _segment_distance(p, q, r, s) -> float:
    """Least distance between the segments pq and rs (Ericson, Real-Time Collision Detection, 5.1.9)."""
    p, q, r, s = (np.asarray(v, float) for v in (p, q, r, s))
    d1, d2, w = q - p, s - r, p - r
    a, e, f = d1 @ d1, d2 @ d2, d2 @ w
    if a <= 1e-12 and e <= 1e-12:
        return float(np.linalg.norm(w))
    if a <= 1e-12:
        u, t = 0.0, float(np.clip(f / e, 0.0, 1.0))
    else:
        c = d1 @ w
        if e <= 1e-12:
            u, t = float(np.clip(-c / a, 0.0, 1.0)), 0.0
        else:
            b = d1 @ d2
            den = a * e - b * b
            u = float(np.clip((b * f - c * e) / den, 0.0, 1.0)) if den > 1e-12 else 0.0
            t = (b * u + f) / e
            if t < 0.0:
                t, u = 0.0, float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t, u = 1.0, float(np.clip((b - c) / a, 0.0, 1.0))
    return float(np.linalg.norm((p + d1 * u) - (r + d2 * t)))


def arm_gap(a, b) -> float:
    """Least distance between two chains of points (each consecutive pair a segment): how close two arms come."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return min(_segment_distance(a[i], a[i + 1], b[j], b[j + 1])
               for i in range(len(a) - 1) for j in range(len(b) - 1))


def arm_chains(points: dict[str, np.ndarray], prefix: str) -> list[np.ndarray]:
    """An arm's centre lines from its links' positions (``points`` by entity name): base to wrist to each finger."""
    trunk = [points[f"{prefix}_{n}"] for n in ARM_CHAIN]
    return [np.array(trunk + [points[f"{prefix}_{tip}"]]) for tip in ARM_TIPS]


def project(points: np.ndarray, intrinsic: np.ndarray, extrinsic: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Pixels (u, v, visible) of world points in a camera with OpenCV ``intrinsic`` (3x3) and ``extrinsic`` (3x4,
    world to camera)."""
    pts = np.asarray(points, float).reshape(-1, 3)
    cam = pts @ np.asarray(extrinsic, float)[:, :3].T + np.asarray(extrinsic, float)[:, 3]
    out = np.zeros((len(pts), 3))
    for k, (x, y, z) in enumerate(cam):
        if z <= 1e-6:
            continue
        u, v, _ = np.asarray(intrinsic, float) @ np.array([x / z, y / z, 1.0])
        out[k] = (u, v, 1.0 if (0 <= u < size[0] and 0 <= v < size[1]) else 0.0)
    return out


def look_at_matrices(eye, at, fovy_deg: float, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV intrinsic (3x3) and extrinsic (3x4, world to camera) of a scene camera at ``eye`` aimed at ``at``
    with the vertical field of view ``fovy_deg`` (square pixels, the world's z up)."""
    eye, at = np.asarray(eye, float), np.asarray(at, float)
    fwd = (at - eye) / np.linalg.norm(at - eye)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    rot = np.stack([right, down, fwd])
    f = size[1] / 2.0 / np.tan(np.deg2rad(fovy_deg) / 2.0)
    K = np.array([[f, 0.0, size[0] / 2.0], [0.0, f, size[1] / 2.0], [0.0, 0.0, 1.0]])
    return K, np.hstack([rot, (-rot @ eye)[:, None]])


def camera_move(eye, at, move: str | None, s: float) -> tuple[np.ndarray, np.ndarray]:
    """Eye and aim of a scene view moved over its clip (``s`` from 0 to 1, eased): ``arc:<deg>`` round the table
    (the middle of the clip is the view itself), ``push:<fraction>`` closer from the view, ``rise:<m>`` upward."""
    eye, at = np.asarray(eye, float), np.asarray(at, float)
    if not move:
        return eye, at
    kind, amount = move.split(":")
    amount = float(amount)
    e = float(np.clip(s, 0.0, 1.0))
    e = e * e * (3.0 - 2.0 * e)
    if kind == "arc":
        ang = np.deg2rad(amount * (e - 0.5))
        c, sn = np.cos(ang), np.sin(ang)
        d = eye - at
        return at + np.array([c * d[0] - sn * d[1], sn * d[0] + c * d[1], d[2]]), at
    if kind == "push":
        return at + (eye - at) * (1.0 - amount * e), at
    if kind == "rise":
        return eye + np.array([0.0, 0.0, amount * (e - 0.5)]), at
    raise ValueError(f"unknown camera move {move!r}")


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
    if view.startswith("eye:") and not view.endswith("_mirror"):    # eye:x,y,z@x,y,z, an eye and its aim
        eye, at = view[4:].split("@")
        return np.array([float(v) for v in eye.split(",")]), np.array([float(v) for v in at.split(",")])
    if view == "front":                       # across the table from the robot, a little to its right, above
        return np.array([0.55, 0.85, 1.35]), TABLE_AT + [0.0, -0.05, 0.0]
    if view.endswith("_mirror"):               # the same view from the table's other side
        eye, at = camera_eye(view[: -len("_mirror")], u)
        return eye * np.array([-1.0, 1.0, 1.0]), at * np.array([-1.0, 1.0, 1.0])
    if view in ("close", "square"):            # the front view, nearer the table and aimed a little higher
        eye, at = camera_eye("front", u)
        at = at + np.array([0.0, 0.0, 0.05])
        return at + (0.75 if view == "close" else 0.95) * (eye - at + np.array([0.0, 0.0, 0.05])), at
    if view == "top":
        return np.array([0.0, -0.05, 2.0]), TABLE_AT + [0.0, -0.04, 0.0]
    if view == "overhead":                    # the top view lowered to a metre, centred nearer the robot's arms
        return TABLE_AT + [0.0, -0.13, 1.0], TABLE_AT + [0.0, -0.12, 0.0]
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


def clip_frames(times: np.ndarray, t_from: float | None, t_to: float | None, speed: float) -> list[int]:
    """The log frames of the simulated seconds [t_from, t_to) (open where None) at ``speed`` times real time."""
    times = np.asarray(times, float)
    inside = np.ones(len(times), bool)
    if t_from is not None:
        inside &= times >= t_from
    if t_to is not None:
        inside &= times < t_to
    sel = np.flatnonzero(inside)
    return [int(sel[j]) for j in frame_indices(len(sel), speed)] if len(sel) else []


def owners_at(owners_start: dict, owner_changes: list[dict], t: float) -> dict:
    """Who holds each arm at simulated time ``t``: the start, then every change up to and including ``t``."""
    holders = {arm: owners_start.get(arm) for arm in ARM_LINKS}
    for change in sorted(owner_changes, key=lambda c: c["t"]):
        if change["t"] > t:
            break
        holders = {arm: change.get(arm) for arm in ARM_LINKS}
    return holders


class ArmTint:
    """Each arm's render materials, tinted to its holder's colour on demand (and back to their own when let go)."""

    def __init__(self, scene):
        import sapien

        self.mats: dict[str, list] = {arm: [] for arm in ARM_LINKS}
        self.own: dict[int, tuple] = {}
        for entity in scene.get_entities():
            arm = next((a for a, names in ARM_LINKS.items() if entity.name in names), None)
            body = entity.find_component_by_type(sapien.render.RenderBodyComponent) if arm else None
            for shape in (body.render_shapes if body is not None else []):
                for part in (shape.parts if hasattr(shape, "parts") else [shape]):
                    m = part.material
                    if id(m) not in self.own:
                        self.own[id(m)] = (list(m.base_color), list(m.emission))
                        self.mats[arm].append(m)
        self.now: dict[str, str | None] = {}

    def apply(self, holders: dict) -> None:
        for arm, mats in self.mats.items():
            who = holders.get(arm)
            if self.now.get(arm, "unset") == who:
                continue
            self.now[arm] = who
            for m in mats:
                if who in HOLDER_RGB:
                    r, g, b = HOLDER_RGB[who]
                    m.set_base_color([r, g, b, 1.0])
                    m.set_emission([r * TINT_EMISSION, g * TINT_EMISSION, b * TINT_EMISSION, 1.0])
                else:
                    base, emission = self.own[id(m)]
                    m.set_base_color(base)
                    m.set_emission(emission)


FOVY_DEG = 50.0


def _scene_camera(scene, name: str, size: tuple[int, int], fovy_deg: float = FOVY_DEG):
    return scene.add_camera(name, size[0], size[1], np.deg2rad(fovy_deg), 0.05, 10.0)


def _fit(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    import cv2

    if img.shape[1] == size[0] and img.shape[0] == size[1]:
        return img
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _open(server_dir: Path):
    from dapm_bench.sim.replay import load_state
    from dapm_bench.sim.world import RealtimeTwin, prepare

    meta = json.loads((server_dir / "result.json").read_text())
    data = load_state(server_dir / "state.npz")
    prepare()
    world = RealtimeTwin()
    world.open_task(meta["task"], int(meta["seed"]), meta.get("tier", "easy"))
    world.start("paused")
    return meta, data, world


def _positions(entities: dict, names) -> dict[str, np.ndarray]:
    return {name: np.asarray(entities[name].pose.p, float) for name in names}


def _gap(points: dict[str, np.ndarray]) -> float:
    return min(arm_gap(a, b) for a in arm_chains(points, "fl") for b in arm_chains(points, "fr"))


GAP_LINKS = tuple(f"{side}_{n}" for side in ("fl", "fr") for n in (*ARM_CHAIN, *ARM_TIPS))


def gaps(server_dir: Path, out: Path, hz: float = 5.0) -> Path:
    """The two arms' gap over the whole episode, ``hz`` times a simulated second, rendering nothing."""
    from dapm_bench.sim.replay import restore

    server_dir = Path(server_dir)
    meta, data, world = _open(server_dir)
    scene = world.env.scene
    entities = {e.name: e for e in scene.get_entities()}
    keep = clip_frames(data["t"], None, None, max(1.0, float(data["hz"]) / hz))
    shown, gap = [], []
    try:
        for i in keep:
            with world.scene_lock:
                restore(scene, data, i)
                gap.append(round(_gap(_positions(entities, GAP_LINKS)), 4))
            shown.append(round(float(data["t"][i]), 3))
    finally:
        world.close()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"episode": server_dir.parent.name, "task": meta["task"], "seed": meta["seed"],
                               "t": shown, "gap": gap}))
    return out


def render(server_dir: Path, out: Path, views=("front",), size=(1280, 720), speed: float = 1.0,
           frames_dir: Path | None = None, t_from: float | None = None, t_to: float | None = None,
           owners: Path | None = None, move: str | None = None, track: bool = False,
           track_actors=()) -> Path:
    import sapien

    from dapm_bench.sim.replay import restore

    server_dir = Path(server_dir)
    meta, data, world = _open(server_dir)
    n = len(data["t"])
    keep = clip_frames(data["t"], t_from, t_to, speed)
    if not keep:
        world.close()
        raise ValueError(f"no logged frame in [{t_from}, {t_to}) s")
    pair = json.loads(Path(owners).read_text()) if owners else None
    scene = world.env.scene
    entities = {e.name: e for e in scene.get_entities()}
    missing = [a for a in track_actors if a not in entities]
    if missing:
        world.close()
        raise ValueError(f"no entity named {missing}; some there are: {sorted(entities)[:60]}")
    marks = {"left_camera": ("left_camera",), "right_camera": ("right_camera",),
             "left_grip": ("fl_link7", "fl_link8"), "right_grip": ("fr_link7", "fr_link8"),
             **{a: (a,) for a in track_actors}} if track else {}
    tracked: dict[str, list] = {name: [] for name in marks}
    gap_at: list[float] = []
    aims: list[list[float]] = []          # the first scene view's eye and aim, frame by frame
    cams = {v: _scene_camera(scene, f"replay_{v}", size) for v in views if v not in ROBOT_CAMS}
    tint = ArmTint(scene) if pair else None
    shown: list[float] = []
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    width = size[0] * len(views)
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{width}x{size[1]}", "-r", f"{data['hz']:g}", "-i", "-", "-c:v", "libx264",
                             "-pix_fmt", "yuv420p", "-crf", "18", str(out)], stdin=subprocess.PIPE)
    try:
        for j, i in enumerate(keep):
            u = i / max(1, n - 1)
            shown.append(round(float(data["t"][i]), 3))
            with world.scene_lock:
                restore(scene, data, i)
                if tint is not None:
                    tint.apply(owners_at(pair["owners_start"], pair.get("owner_changes", []), float(data["t"][i])))
                for v, cam in cams.items():
                    eye, at = camera_move(*camera_eye(v, u), move, j / max(1, len(keep) - 1))
                    cam.entity.set_pose(sapien.Pose(eye, look_at_quat(eye, at)))
                    if len(aims) == j:
                        aims.append([round(float(x), 5) for x in (*eye, *at)])
                world.env._update_render()       # the wrist cameras follow the arms
                scene.update_render()
                gap_at.append(round(_gap(_positions(entities, GAP_LINKS)), 4))
                if marks and cams:      # after the update: the wrist cameras' entities move only then
                    first = next(iter(cams.values()))
                    pts = np.array([np.mean([np.asarray(entities[e].pose.p, float) for e in names], axis=0)
                                    for names in marks.values()])
                    px = project(pts, first.get_intrinsic_matrix(), first.get_extrinsic_matrix(), size)
                    for name, (pu, pv, vis) in zip(marks, px):
                        tracked[name].append([round(float(pu), 1), round(float(pv), 1), int(vis)])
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
    held = []
    if pair:
        for t in shown:
            h = owners_at(pair["owners_start"], pair.get("owner_changes", []), t)
            if not held or held[-1][1] != h:
                held.append([t, h])
    Path(f"{out}.json").write_text(json.dumps({
        "episode": server_dir.parent.name, "task": meta["task"], "seed": meta["seed"], "tier": meta.get("tier"),
        "views": list(views), "size": list(size), "t_from": t_from, "t_to": t_to, "speed": speed,
        "fps": float(data["hz"]), "frames": len(shown), "t": shown, "owners": held, "move": move,
        "gap": gap_at, "track": tracked, "fovy": FOVY_DEG, "camera": aims}))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("server_dir", type=Path)
    ap.add_argument("--views", nargs="+", default=["front"])
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--frames-dir", type=Path, help="also save one still per second of video here")
    ap.add_argument("--from", dest="t_from", type=float, help="first simulated second to show")
    ap.add_argument("--to", dest="t_to", type=float, help="simulated second to stop before")
    ap.add_argument("--owners", type=Path, help="the pair's pair.json: tint each arm in its holder's colour")
    ap.add_argument("--move", help="move the scene cameras over the clip: arc:<deg>, push:<fraction>, rise:<m>")
    ap.add_argument("--track", action="store_true", help="record where the wrist cameras and grippers are on screen")
    ap.add_argument("--track-actors", nargs="*", default=[], help="also these scene entities (with --track)")
    ap.add_argument("--gaps-only", type=Path, metavar="OUT", help="write the arms' gap over the episode, render nothing")
    ap.add_argument("--hz", type=float, default=5.0, help="samples per simulated second for --gaps-only")
    args = ap.parse_args(argv)
    if args.gaps_only:
        print(gaps(args.server_dir, args.gaps_only, args.hz))
        return
    w, h = (int(x) for x in args.size.lower().split("x"))
    out = args.out or args.server_dir / f"replay_{'_'.join(args.views)}.mp4"
    print(render(args.server_dir, out, args.views, (w, h), args.speed, args.frames_dir, args.t_from, args.t_to,
                 args.owners, args.move, args.track, args.track_actors))


if __name__ == "__main__":
    main()
