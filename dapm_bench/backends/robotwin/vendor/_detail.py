"""Reusable pieces of the fine-detail and geometry tasks (read_label_pick, which_cup_full, find_small_in_clutter,
mug_handle, tallest_bottle, stack_by_size, pen_into_cup): small items made from RoboTwin models, look-alike sets
whose distinguishing face can be turned away, tall opaque cups, where the head and wrist cameras cannot see, and
a grasp that slips (where a held object sits in the hand).

Everything here is a RoboTwin model, at most scaled. Placement is pure numpy (it draws from numpy's global
generator, which RoboTwin seeds per episode); the builders need SAPIEN.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dapm_bench.tasks.base import TABLE_Z, UPRIGHT, quat_mul, quat_z

# -- the cameras at the start ------------------------------------------------------------------------------
#: RoboTwin's head camera in these episodes (fixed): position, viewing direction, vertical field of view (deg)
HEAD_EYE = np.array([-0.032, -0.45, 1.35])
HEAD_FWD = np.array([0.0, 0.6, -0.8])
HEAD_FOVY_DEG = 37.0
HEAD_WH = (640, 480)
#: the wrist cameras at the arms' home pose: position, viewing direction (they look ahead, 23 deg down)
WRIST_HOME = {"left": (np.array([-0.331, -0.244, 1.007]), np.array([-0.018, 0.921, -0.389])),
              "right": (np.array([0.274, -0.243, 1.006]), np.array([-0.009, 0.921, -0.389]))}


def _in_frame(eye, fwd, p, fovy_deg=HEAD_FOVY_DEG, wh=HEAD_WH, margin_px: float = 0.0) -> bool:
    """Whether world point ``p`` projects inside a pinhole camera's picture (no occlusion test)."""
    f = np.asarray(fwd, float) / np.linalg.norm(fwd)
    right = np.cross(f, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    v = np.asarray(p, float) - np.asarray(eye, float)
    depth = float(v @ f)
    if depth <= 1e-6:
        return False
    fy = 0.5 * wh[1] / np.tan(np.radians(fovy_deg) / 2)
    u = float(v @ right) / depth * fy
    w = float(v @ up) / depth * fy
    return abs(u) <= 0.5 * wh[0] - margin_px and abs(w) <= 0.5 * wh[1] - margin_px


def in_start_view(p, margin_px: float = 0.0) -> list[str]:
    """The start cameras (head, wrists at home) whose picture the world point ``p`` falls in."""
    out = ["head"] if _in_frame(HEAD_EYE, HEAD_FWD, p, margin_px=margin_px) else []
    out += [f"{arm}_wrist" for arm, (eye, fwd) in WRIST_HOME.items() if _in_frame(eye, fwd, p, margin_px=margin_px)]
    return out


def head_top_edge_z(x: float, y: float) -> float:
    """The height above which a point at table position (x, y) is above the head camera's picture."""
    lo, hi = TABLE_Z, TABLE_Z + 1.0
    if not _in_frame(HEAD_EYE, HEAD_FWD, (x, y, lo)):
        return lo
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _in_frame(HEAD_EYE, HEAD_FWD, (x, y, mid)) else (lo, mid)
    return hi


def start_cameras(env) -> dict:
    """The episode's head and wrist cameras (SAPIEN camera components), by the bench's names."""
    cams = env.cameras
    static = dict(zip(cams.static_camera_name, cams.static_camera_list))
    return {"head": static["head_camera"], "left_wrist": cams.left_camera, "right_wrist": cams.right_camera}


def part_pixels(env, actor, inside_local, names=("head", "left_wrist", "right_wrist")) -> dict[str, int]:
    """Per camera, the pixels showing the part of ``actor`` selected by ``inside_local`` (a function of the actor's
    own-frame points, an (N, 3) array, returning a bool mask): e.g. a mug's handle, which segmentation cannot tell
    from its body. Renders now; time does not move."""
    from dapm_bench.tasks.base import BenchTask

    entity = getattr(actor, "actor", actor)
    ids = np.asarray(BenchTask.entity_ids(actor), np.int64)
    m = BenchTask.pose_of(entity)
    env._update_render()
    out = {}
    cams = start_cameras(env)
    for name in names:
        cam = cams[name]
        cam.take_picture()
        seg = np.asarray(cam.get_picture("Segmentation")[..., 1]).astype(np.int64)
        mask = np.isin(seg, ids)
        if not mask.any():
            out[name] = 0
            continue
        pos = np.asarray(cam.get_picture("Position"))[..., :3][mask]
        model = np.asarray(cam.get_model_matrix(), float)
        world = pos @ model[:3, :3].T + model[:3, 3]
        local = (world - m[:3, 3]) @ m[:3, :3]
        out[name] = int(np.count_nonzero(inside_local(local)))
    return out


def keep_clear(task, x0: float, y0: float, x1: float, y1: float) -> None:
    """Keep the scene dressing off a table rectangle (an arm's approach corridor, a camera's line of sight)."""
    task.prohibited_area.append([float(min(x0, x1)), float(min(y0, y1)), float(max(x0, x1)), float(max(y0, y1))])


# -- models at a size of our choosing ----------------------------------------------------------------------------
def raw_extents(model: str, mid: int) -> tuple[np.ndarray, np.ndarray]:
    """A model's mesh extents and centre (model axes x, y up, z) before any scale."""
    import json
    import os

    from dapm_bench.tasks._scene import objects_dir

    with open(os.path.join(objects_dir(model), f"model_data{mid}.json"), encoding="utf-8") as f:
        data = json.load(f)
    return np.asarray(data["extents"], float), np.asarray(data["center"], float)


def scale_for(model: str, mid: int, longest_m: float) -> float:
    """The uniform scale that makes a model's longest side ``longest_m``."""
    return float(longest_m / raw_extents(model, mid)[0].max())


def bottom_at(model: str, mid: int, scale) -> float:
    """Height of a model's lowest point above its origin, standing upright (model y up), at ``scale``."""
    e, c = raw_extents(model, mid)
    s = np.broadcast_to(np.asarray(scale, float), (3,))
    return float((c[1] - e[1] / 2) * s[1])


def make_scaled(task, model: str, mid: int, scale, xy, floor_z: float = TABLE_Z, yaw: float = 0.0,
                body: str = "dynamic", lift: float = 0.002):
    """A model at ``scale`` standing upright (``UPRIGHT`` turned by ``yaw`` about the vertical) with its lowest point
    ``lift`` above ``floor_z``."""
    import sapien

    from dapm_bench.tasks._scene import create_scaled

    z = floor_z + lift - bottom_at(model, mid, scale)
    pose = sapien.Pose([float(xy[0]), float(xy[1]), float(z)], quat_mul(quat_z(yaw), UPRIGHT))
    return create_scaled(task, pose, model, mid, scale, body=body)



def make_hull(task, model: str, mid: int, scale, xy, floor_z: float = TABLE_Z, yaw: float = 0.0,
              density: float = 300.0, lift: float = 0.002):
    """As :func:`make_scaled` (dynamic), but with one convex hull of the model's collision mesh as its collision
    shape, ``density`` kg/m3 inside. For a box: RoboTwin's decomposition of the tea and coffee boxes is thin wall
    plates (a 7 cm box weighed 10 g), and a box let go a few mm above another went through them and flew off."""
    import json
    from pathlib import Path

    import sapien
    from robotwin.envs.utils.actor_utils import Actor
    from robotwin.envs.utils.create_actor import get_glb_or_obj_file, preprocess

    from dapm_bench.tasks._scene import objects_dir

    z = floor_z + lift - bottom_at(model, mid, scale)
    scene, pose = preprocess(task, sapien.Pose([float(xy[0]), float(xy[1]), float(z)],
                                               quat_mul(quat_z(yaw), UPRIGHT)))
    modeldir = Path(objects_dir(model))
    files = {}
    for kind in ("collision", "visual"):
        f = get_glb_or_obj_file(modeldir / kind, mid) if (modeldir / kind).exists() else ""
        files[kind] = f if f != "" and f.exists() else get_glb_or_obj_file(modeldir, mid)
    scale = [float(v) for v in (scale if np.ndim(scale) else (scale, scale, scale))]
    data_file = modeldir / f"model_data{mid}.json"
    data = json.loads(data_file.read_text()) if data_file.exists() else None
    if data is not None:
        data["scale"] = scale
    builder = scene.create_actor_builder()
    builder.set_physx_body_type("dynamic")
    builder.add_convex_collision_from_file(filename=str(files["collision"]), scale=scale, density=float(density))
    builder.add_visual_from_file(filename=str(files["visual"]), scale=scale)
    entity = builder.build(name=model)
    entity.set_pose(pose)
    return Actor(entity, data)

# -- small items ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Small:
    """A small graspable item: a RoboTwin model made ``longest_m`` long. ``descriptions``: per model id, how an
    instruction tells it from the others of its kind (RoboTwin's object descriptions)."""
    name: str                      # how an instruction calls it
    model: str
    ids: tuple[int, ...]           # ids that lie or stand steadily (checked in renders)
    longest_m: float
    descriptions: dict[int, str] = field(default_factory=dict)

    def scale(self, mid: int) -> float:
        return scale_for(self.model, mid, self.longest_m)

    def size(self, mid: int) -> np.ndarray:
        """World x, y and height (m) standing upright (UPRIGHT maps model z, x, y to world x, y, z)."""
        e = raw_extents(self.model, mid)[0] * self.scale(mid)
        return np.array([e[2], e[0], e[1]])

    def make(self, task, xy, floor_z: float = TABLE_Z, yaw: float = 0.0, mid: int | None = None):
        mid = int(np.random.choice(self.ids)) if mid is None else int(mid)
        return make_scaled(task, self.model, mid, self.scale(mid), xy, floor_z, yaw), mid

    def along_y(self, mid: int) -> float:
        """The yaw that turns the item's longer side along world y."""
        wx, wy, _ = self.size(mid)
        return float(np.pi / 2) if wx > wy else 0.0


def flat_shape(task, actor) -> dict:
    """An actor's footprint for a grasp from above: ``long_deg``, the direction of its longer side on the table
    (deg from +x, in (-90, 90]), and its ``length`` and ``width`` along and across that side (m)."""
    v = task.world_vertices(actor)[:, :2]
    d = v - v.mean(axis=0)
    w, vecs = np.linalg.eigh(d.T @ d)
    axis = vecs[:, int(np.argmax(w))]
    across = np.array([-axis[1], axis[0]])
    deg = float(np.degrees(np.arctan2(axis[1], axis[0])))
    deg = deg - 180.0 if deg > 90.0 else deg + 180.0 if deg <= -90.0 else deg
    return {"long_deg": deg, "length": float(np.ptp(d @ axis)), "width": float(np.ptp(d @ across))}


#: battery 0, 2, 5: a cell lying along its axis; block 1, 2, 5, 6: a striped toy cylinder; toy car 1 and 3: a flat
#: sports car; playing cards: a pack lying flat; eraser: a whiteboard eraser
SMALL = {
    "battery": Small("battery", "061_battery", (0, 2, 5), 0.045,
                     {0: "battery with a black body and a yellow top", 2: "green battery",
                      5: "plain yellow battery"}),
    "block": Small("toy block", "108_block", (1, 2, 5, 6), 0.026),
    "toy car": Small("toy car", "057_toycar", (1, 3), 0.045),
    "cards": Small("pack of playing cards", "081_playingcards", (0, 1, 2), 0.075,
                   {0: "blue pack of playing cards", 1: "red pack of playing cards", 2: "black pack of playing cards"}),
    "eraser": Small("whiteboard eraser", "117_whiteboard-eraser", (0,), 0.07),
}


# -- look-alike sets: same kind, told apart only by one face ---------------------------------------------------
@dataclass(frozen=True)
class LookAlikes:
    """Models of one kind whose sides look alike except on one face, and what that face shows.

    ``face_deg``: where the distinguishing face points, about the vertical, with the model standing ``UPRIGHT``
    (0 = world +x). ``descriptions``: per model id, what an instruction may call it (from RoboTwin's object
    descriptions, ``robotwin/description/objects_description/<model>/base<id>.json``), true of that id's face
    only. ``extra_ids``: look-alikes from behind that are never the target. All are built to the same size, so size
    tells nothing either: ``diameter_m`` and ``height_m`` of their model_data extents (the cans' meshes are 0.71 of
    their extents across, so 0.075 makes them 5.3 cm wide; :meth:`face_points` takes the measured radius)."""
    kind: str
    model: str
    descriptions: dict[int, str]
    face_deg: float = 0.0
    diameter_m: float = 0.075
    height_m: float = 0.097
    extra_ids: tuple[int, ...] = ()

    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(self.descriptions) + tuple(self.extra_ids)

    def scale(self, mid: int) -> tuple[float, float, float]:
        e = raw_extents(self.model, mid)[0]
        return (float(self.diameter_m / e[0]), float(self.height_m / e[1]), float(self.diameter_m / e[2]))

    def make(self, task, mid: int, xy, quat):
        """One of them standing at ``xy`` turned by ``quat`` (w, x, y, z; e.g. :func:`face_away`)."""
        import sapien

        from dapm_bench.tasks._scene import create_scaled

        z = TABLE_Z + 0.002 - bottom_at(self.model, mid, self.scale(mid))
        return create_scaled(task, sapien.Pose([float(xy[0]), float(xy[1]), float(z)], list(quat)), self.model, mid,
                             self.scale(mid))

    def face_points(self, pose_matrix: np.ndarray, radius: float, spread_deg: float = 70.0,
                    levels=(0.3, 0.65)) -> list[np.ndarray]:
        """World points on the distinguishing face, for the passive check: its middle and ``spread_deg`` either side,
        at ``levels`` of the height. ``pose_matrix``: the model's 4x4 world pose; ``radius``: its measured radius."""
        r = float(radius)
        pts = []
        # UPRIGHT maps model z -> world x and model x -> world y: world direction (cos a, sin a) is model (sin a, ., cos a)
        for d in (-spread_deg, -spread_deg / 2, 0.0, spread_deg / 2, spread_deg):
            a = np.radians(self.face_deg + d)
            for lv in levels:
                pts.append((pose_matrix @ np.array([np.sin(a) * r, lv * self.height_m, np.cos(a) * r, 1.0]))[:3])
        return pts


#: red soda cans (071, faces at model +z, world +x when UPRIGHT): from behind, red with a text panel; their fronts
#: differ: base3 the Coca-Cola logo, base6 a cream oval label with a bunch of grapes (RoboTwin calls it "red shiny
#: can with green label", but its label is cream; the leaves are the only green). Both are red, so the descriptions
#: name the front only. Can 1 is left out: its front ("Can Beer" in white script on red, framed in gold) reads as a
#: Coca-Cola logo at a glance, so "the can with the Coca-Cola logo" would fit two cans.
RED_CANS = LookAlikes("can", "071_can", {3: "Coca-Cola can", 6: "can with grapes on its label"})


def face_away(face_deg: float, xy, eye_xy=HEAD_EYE[:2], jitter_deg: float = 0.0) -> list[float]:
    """The orientation (w, x, y, z) that stands a model upright with its face pointing straight away from
    ``eye_xy`` (seen from there, the face is on the far side), turned by up to ``jitter_deg`` either way."""
    away = np.degrees(np.arctan2(xy[1] - eye_xy[1], xy[0] - eye_xy[0]))
    yaw = np.radians(away - face_deg + np.random.uniform(-jitter_deg, jitter_deg))
    return quat_mul(quat_z(float(yaw)), UPRIGHT)


# -- rows and depth staggering -----------------------------------------------------------------------------------
def row_xs(n: int, span: float, jitter: float = 0.0, center: float = 0.0) -> np.ndarray:
    """``n`` x positions evenly over ``span`` (centred), each moved by up to ``jitter``."""
    xs = np.linspace(-span / 2, span / 2, n) + center if n > 1 else np.array([center])
    return xs + np.random.uniform(-jitter, jitter, n)


def staggered_tops_hidden(heights, x_span: float, x_center: float, ys: tuple[float, float], min_dy: float,
                          hidden_top_m: float, tries: int = 100):
    """Places for objects of the given ``heights``: across ``x_span`` (evenly, in a row), at different depths
    (``ys`` in ``n`` levels at least ``min_dy`` apart, in random order), each standing far enough back that its top ``hidden_top_m`` is above the
    head camera's picture (taller ones may stand nearer). Returns (places, heights in the order of the places)."""
    import itertools

    n = len(heights)
    levels = np.linspace(ys[0], ys[1], n) if n > 1 else np.array([0.5 * (ys[0] + ys[1])])
    jitter = max(0.0, 0.5 * ((ys[1] - ys[0]) / max(n - 1, 1) - min_dy))
    for _ in range(tries):
        xs = row_xs(n, x_span, jitter=0.01, center=x_center)
        y = levels[np.random.permutation(n)] + np.random.uniform(-jitter, jitter, n)
        need = [head_top_edge_z(a, b) - TABLE_Z + hidden_top_m for a, b in zip(xs, y)]
        perms = list(itertools.permutations(range(n)))
        for i in np.random.permutation(len(perms)):
            h = [heights[j] for j in perms[i]]
            if all(hi >= ni for hi, ni in zip(h, need)):
                return [(float(a), float(b)) for a, b in zip(xs, y)], h
    raise RuntimeError("no placement hides every top above the head camera's picture")


# -- tall opaque cups -------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TallCup:
    """RoboTwin's 021 cup made ``width_m`` wide and ``height_m`` tall: graspable round its body, and deep enough
    that only a camera above its mouth sees its bottom."""
    model: str = "021_cup"
    mid: int = 0
    width_m: float = 0.075
    height_m: float = 0.13
    #: the model's floor thickness and inner bottom width at its own size (8.6 cm wide, 9 cm tall)
    floor_m: float = 0.01
    inner_bottom_m: float = 0.06

    def scale(self) -> tuple[float, float, float]:
        e = raw_extents(self.model, self.mid)[0]
        return (float(self.width_m / e[0]), float(self.height_m / e[1]), float(self.width_m / e[2]))

    def floor_z(self) -> float:
        """Height of the inside bottom above the table (the model is 9 cm tall at its own scale)."""
        return self.floor_m * self.height_m / 0.09

    def inner_radius(self) -> float:
        return 0.5 * self.inner_bottom_m * self.width_m / 0.086

    def make(self, task, xy, yaw: float = 0.0):
        return make_scaled(task, self.model, self.mid, self.scale(), xy, TABLE_Z, yaw, lift=0.0)


# -- P3 offsets: where a grasped object sits in the hand -----------------------------------------------------------
def _axis_angle_quat(axis, angle: float) -> list[float]:
    """w, x, y, z of a rotation by ``angle`` (rad) about the unit ``axis``."""
    s = float(np.sin(angle / 2))
    return [float(np.cos(angle / 2)), float(axis[0] * s), float(axis[1] * s), float(axis[2] * s)]


def _rotate(v, axis, angle: float) -> np.ndarray:
    """``v`` rotated by ``angle`` (rad) about the unit ``axis`` (Rodrigues)."""
    v, k = np.asarray(v, float), np.asarray(axis, float)
    c, s = np.cos(angle), np.sin(angle)
    return v * c + np.cross(k, v) * s + k * float(k @ v) * (1 - c)


class GraspSlip:
    """Offsets plugin (design §5.1), grasp slip: a loose grasp gives way. The first time one gripper's two fingers
    hold the object clear of the table, it pivots between the finger pads, about their closing axis, by
    ``angle_deg`` (drawn per episode, either way round) over ``duration_s``; then the grip holds it there. Two
    pads pinching a long object resist sliding far better than this turn, so it is the plausible slip; it happens
    to whatever grasp lifts the object, and only a look at the object in the hand shows how it now sits.

    Call :meth:`step` from the task's ``on_step``. ``slipped_deg`` says how far it has turned so far."""

    #: how often (physics steps) the contacts are read while waiting for the grasp
    EVERY = 5

    def __init__(self, task, actor, angle_deg: float, duration_s: float = 0.4, lift_m: float = 0.02,
                 clearance_m: float = 0.01):
        self.task, self.actor, self.angle = task, actor, float(np.radians(angle_deg))
        self.duration_s, self.lift_m, self.clearance_m = float(duration_s), float(lift_m), float(clearance_m)
        self.slipped_deg = 0.0
        self.started_at: float | None = None
        self._steps = 0
        self._anchor = None            # (finger link, pivot and axis in that link's frame)
        self._fingers = None

    def _finger_links(self) -> dict:
        if self._fingers is None:
            robot = self.task.robot
            self._fingers = {arm: [j[0].get_child_link() for j in g]
                             for arm, g in (("left", robot.left_gripper), ("right", robot.right_gripper))}
        return self._fingers

    def _pinch(self):
        """(finger link, pivot, closing axis) when two fingers of one gripper touch the object, else None."""
        import sapien

        body = self.actor.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        touch: dict = {}
        for c in self.task.scene.get_contacts():
            a, b = c.bodies
            other = b if a is body else a if b is body else None
            if other is None:
                continue
            pts = [np.asarray(p.position, float) for p in c.points]
            if pts:
                touch.setdefault(id(other), (other, []))[1].extend(pts)
        for links in self._finger_links().values():
            held = [(link, np.mean(touch[id(link)][1], axis=0)) for link in links if id(link) in touch]
            if len(held) >= 2:
                (la, pa), (_, pb) = held[0], held[1]
                d = pb - pa
                if np.linalg.norm(d) > 1e-3:
                    return la, (pa + pb) / 2, d / np.linalg.norm(d)
        return None

    def _clear_after(self, pivot, axis, angle: float) -> bool:
        """The object, turned by ``angle`` about the pivot, stays above the table."""
        v = self.task.world_vertices(self.actor)
        moved = np.array([pivot + _rotate(p - pivot, axis, angle) for p in v])
        floor = TABLE_Z + float(getattr(self.task, "table_z_bias", 0.0))
        return bool(moved[:, 2].min() > floor + self.clearance_m and v[:, 2].min() > floor + self.lift_m)

    def step(self, sim_time: float, dt: float) -> None:
        import sapien

        if abs(self.slipped_deg) >= abs(np.degrees(self.angle)) - 1e-6:
            return
        if self.started_at is None:
            self._steps += 1
            if self._steps % self.EVERY:
                return
            pinch = self._pinch()
            if pinch is None:
                return
            link, pivot, axis = pinch
            if not self._clear_after(pivot, axis, self.angle):
                return
            m = self.task.pose_of(link)
            r, t = m[:3, :3], m[:3, 3]
            self._anchor = (link, r.T @ (pivot - t), r.T @ axis)
            self.started_at = sim_time
        link, pivot_l, axis_l = self._anchor
        m = self.task.pose_of(link)
        pivot, axis = m[:3, :3] @ pivot_l + m[:3, 3], m[:3, :3] @ axis_l
        d = self.angle * min(1.0, dt / self.duration_s)
        left = self.angle - np.radians(self.slipped_deg)
        d = left if abs(d) > abs(left) else d
        pose = self.actor.actor.get_pose()
        p = pivot + _rotate(np.asarray(pose.p, float) - pivot, axis, d)
        q = quat_mul(_axis_angle_quat(axis, d), [float(v) for v in pose.q])
        self.actor.actor.set_pose(sapien.Pose([float(v) for v in p], q))
        self.slipped_deg += float(np.degrees(d))
