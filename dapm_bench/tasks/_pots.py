"""Pots with lids, stacked cups and piles in a box (SAPIEN side): reusable hiders (``_components.Hider``):
:class:`LiddedPots`, :class:`CupStack`, :class:`BoxPile`.

**Lidded pots.** RoboTwin's ``060_kitchenpot`` (7 PartNet-Mobility models; RoboTwin's ``lift_pot`` and
``move_can_pot`` load them with ``rand_create_sapien_urdf_obj``). As RoboTwin builds them, each is an articulation
whose body link collides as the convex hulls of its mesh files, and its main shell is one file: the body is a
solid block and nothing can lie inside it. The lid's prismatic joint, scaled with the model, travels only 1-8 mm.
So the pots are built here from the same URDF and mesh files, as two bodies:

- the **body** (``pot_body`` link, and any other non-lid links) as a *static* body whose collision is the
  meshes themselves (triangle meshes, as RoboTwin's ``create_actor(convex=False)`` makes static ones): hollow;
- the **lid** (``lid`` link) as a free *dynamic* body (convex hulls of its mesh files), seated where the URDF
  puts it. It is lifted by its knob and can be set down anywhere (a real pot lid is not on a slide).

Nothing is modelled anew. Geometry constants below are per model, in the pot's frame (z up, origin on the table
under the pot's axis, the handles along +-y), at RoboTwin's scale (0.12), measured from the meshes.
"""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import sapien

from ._components import Slot
from .base import TABLE_Z, quat_z

POT = "060_kitchenpot"
#: RoboTwin's model scale of every pot (its model_data.json)
POT_SCALE = 0.12


@dataclass(frozen=True)
class PotModel:
    folder: str
    rim: float            # top of the body's wall (where the lid sits)
    floor: float          # top of the inside floor
    inner_r: float        # smallest radius of the inside wall between floor and rim
    lid_bottom: float     # lowest point of the seated lid (its rim or inner flange)
    lid_top: float
    lid_r: float          # the lid's radius
    knob_xy: tuple        # centre of the knob or handle bar
    knob_z: float         # grasp height on it: the finger pads' centre 1 mm under its top (the fingertips reach
                          # 1.3 cm below the pads' centre: lower, they would stand on the lid round a short knob)
    knob_top: float
    knob_size: tuple      # its extent along x and y
    half_xy: tuple        # half extents of the body, handles included (handles along y)


#: index = RoboTwin's model id (sorted folders, as rand_create_sapien_urdf_obj numbers them)
MODELS = (
    # 0: shallow saucepan, arch handle (a bar along y) on its lid; 6.4 cm free inside
    PotModel("100015", 0.0758, 0.0057, 0.0649, 0.0701, 0.1001, 0.0735, (-0.003, 0.0), 0.0995, 0.1001,
             (0.006, 0.062), (0.0761, 0.109)),
    # 1: wide pot, round knob 3.5 cm
    PotModel("100023", 0.0928, 0.0, 0.0707, 0.0928, 0.1149, 0.0919, (-0.0035, 0.003), 0.1139, 0.1149,
             (0.035, 0.036), (0.0904, 0.12)),
    # 2: pot with a thick bottom, round knob 4.4 cm on a raised centre
    PotModel("100038", 0.0886, 0.0211, 0.0681, 0.0879, 0.1285, 0.0776, (-0.001, 0.002), 0.1275, 0.1285,
             (0.044, 0.044), (0.0852, 0.1168)),
    # 3: tall pot, arch handle (a bar along y) on its lid
    PotModel("100051", 0.0999, 0.0014, 0.074, 0.0989, 0.157, 0.0948, (0.001, -0.002), 0.156, 0.157,
             (0.013, 0.067), (0.0926, 0.1253)),
    # 4: stock pot, round knob 4.1 cm
    PotModel("100057", 0.102, 0.0062, 0.0781, 0.0952, 0.1352, 0.0844, (0.0005, -0.0025), 0.1342, 0.1352,
             (0.041, 0.041), (0.0868, 0.1219)),
    # 5: rice-cooker-like pot (a button and a slider on its side), flat knob 3.9 cm, 7 mm thick
    PotModel("100058", 0.1185, 0.0071, 0.0751, 0.1185, 0.1374, 0.078, (-0.0015, -0.002), 0.1364, 0.1374,
             (0.039, 0.039), (0.0924, 0.114)),
    # 6: tallest pot, bar handle along y on its lid
    PotModel("100060", 0.1445, 0.0044, 0.0748, 0.141, 0.175, 0.0869, (-0.0025, -0.003), 0.174, 0.175,
             (0.007, 0.054), (0.0826, 0.1196)),
)
#: the models whose inside holds an apple or a bread roll under the closed lid (free height >= 6.5 cm) and whose
#: knob a gripper lifts the lid by: 0 is too shallow, 5's knob too flat; 3 and 6 have a handle bar on the lid
#: (1.2 cm and 7 mm wide) the lid swung on and slipped out of the fingers as it was lifted (every try on model 3)
GOOD_MODELS = (1, 2, 4)
#: deep enough, lid with a handle bar: they hide things as well, for tasks that do not lift the lid by hand
BAR_MODELS = (3, 6)
#: the lid's mass (kg; RoboTwin gives its small objects 0.01 kg) and friction (a knob held at 0.08 kg and the
#: default friction slipped out of the gripper when lifted)
LID_MASS = 0.02
LID_FRICTION = 1.5
#: lid "fully on": within this (m) of its seat height, centred within LID_ON_XY_M, tilted less than LID_ON_DEG
#: (as the lids settle on their pots, 0-2 mm, 0-7 mm and 0-2 deg off the URDF's pose)
LID_ON_Z_M = 0.004
LID_ON_XY_M = 0.01
LID_ON_DEG = 4.0
#: lid lifted enough for a camera above to see in and an arm to reach in: this far above its seat, or moved off
#: sideways so that it covers less than half the opening
REVEAL_LIFT_M = 0.10


@dataclass(frozen=True)
class Kind:
    """A kind of object that fits in the pots: what instructions call it, its variants ((model, id, scale), scale
    None: the model_data's), and its height standing as built (m, the tallest variant)."""
    name: str
    a_name: str
    variants: tuple
    height: float

    def choose(self, exclude=()) -> tuple:
        """A random variant (numpy's global generator), if possible not one of ``exclude``."""
        pool = [v for v in self.variants if v not in exclude] or list(self.variants)
        return pool[int(np.random.randint(len(pool)))]


#: kinds of food. 103_fruit is made about 2.5 m big (no scale in its model_data): its ids are 0 green apple,
#: 1 pear, 2 orange, 3 lemon, 4 pineapple, 5 peach, 6 strawberry; the scales give real sizes. Bread ids 0 (7.7 cm
#: round bun), 5 and 6 are left out (too wide for the gripper or too flat to tell apart)
FOODS: dict[str, Kind] = {
    "apple": Kind("apple", "an apple", (("035_apple", 0, None), ("035_apple", 1, None), ("103_fruit", 0, 0.029)),
                  0.056),
    "bread": Kind("bread", "some bread", tuple(("075_bread", i, None) for i in (1, 2, 3, 4)), 0.055),
    "orange": Kind("orange", "an orange", (("103_fruit", 2, 0.032),), 0.062),
    "lemon": Kind("lemon", "a lemon", (("103_fruit", 3, 0.034),), 0.054),
    "peach": Kind("peach", "a peach", (("103_fruit", 5, 0.032),), 0.055),
    "pear": Kind("pear", "a pear", (("103_fruit", 1, 0.032),), 0.061),
}
#: models with a round bottom: they keep rolling on a pot's curved floor or the table (RoboTwin's stability check
#: rejects a scene where anything still turns after 8 s), so :func:`steady` damps their turning
ROUND_MODELS = ("035_apple", "103_fruit")
ROUND_ANGULAR_DAMPING = 2.0


def steady(actor, modelname: str) -> None:
    """Damp a round object's rolling (angular damping; a held or pushed one still moves)."""
    if modelname not in ROUND_MODELS:
        return
    entity = getattr(actor, "actor", actor)
    body = entity.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    if body is not None:
        body.set_angular_damping(ROUND_ANGULAR_DAMPING)


#: other kinds of things that fit in the pots (at their model_data scale)
THINGS: dict[str, Kind] = {
    "toy car": Kind("toy car", "a toy car", tuple(("057_toycar", i, None) for i in (0, 2, 4)), 0.053),
    "Rubik's cube": Kind("Rubik's cube", "a Rubik's cube", tuple(("073_rubikscube", i, None) for i in (1, 2)), 0.058),
    "pack of playing cards": Kind("pack of playing cards", "a pack of playing cards",
                                  tuple(("081_playingcards", i, None) for i in (0, 1, 2)), 0.022),
}


def _rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _origin(el, scale: float) -> np.ndarray:
    m = np.eye(4)
    if el is None:
        return m
    xyz = [float(v) for v in (el.get("xyz") or "0 0 0").split()]
    rpy = [float(v) for v in (el.get("rpy") or "0 0 0").split()]
    m[:3, :3] = _rpy_matrix(*rpy)
    m[:3, 3] = np.asarray(xyz) * scale
    return m


def _pose(m: np.ndarray) -> sapien.Pose:
    import transforms3d as t3d

    return sapien.Pose([float(v) for v in m[:3, 3]], [float(v) for v in t3d.quaternions.mat2quat(m[:3, :3])])


def urdf_parts(folder: Path, scale: float) -> dict:
    """The URDF's links grouped by their semantics ("lid" or the rest, "body"): for each, a list of
    (kind, mesh file, 4x4 pose of the mesh in the base frame) with kind "visual" or "collision"."""
    root = ET.parse(folder / "mobility.urdf").getroot()
    sem = {}
    for line in (folder / "semantics.txt").read_text().splitlines():
        if line.strip():
            name, _, label = line.split()
            sem[name] = label
    parent = {}
    for j in root.findall("joint"):
        parent[j.find("child").get("link")] = (j.find("parent").get("link"), _origin(j.find("origin"), scale))

    def to_base(link: str) -> np.ndarray:
        m = np.eye(4)
        while link in parent:
            link, t = parent[link]
            m = t @ m
        return m

    parts = {"lid": [], "body": []}
    for link in root.findall("link"):
        name = link.get("name")
        group = "lid" if sem.get(name) == "lid" else "body"
        t = to_base(name)
        for kind in ("visual", "collision"):
            for el in link.findall(kind):
                mesh = el.find("geometry/mesh")
                if mesh is None:
                    continue
                parts[group].append((kind, folder / mesh.get("filename"), t @ _origin(el.find("origin"), scale)))
    return parts


@dataclass
class Pot:
    """A built pot: ``body`` (static) and ``lid`` (dynamic) are RoboTwin Actors; geometry in metres, world frame."""

    body: object
    lid: object
    model_id: int
    size: float
    yaw: float
    contents: list = field(default_factory=list)

    @property
    def m(self) -> PotModel:
        return MODELS[self.model_id]

    # -- frames --------------------------------------------------------------------------------------------
    def frame(self) -> np.ndarray:
        """World pose of the pot's frame (z up, origin on the table under its axis)."""
        return np.asarray(self.body.actor.get_pose().to_transformation_matrix(), float)

    def lid_frame(self) -> np.ndarray:
        """World pose of the lid's frame (equal to the pot's frame when the lid sits as built)."""
        return np.asarray(self.lid.actor.get_pose().to_transformation_matrix(), float)

    def to_world(self, p, on_lid: bool = False) -> np.ndarray:
        """A point given in the model's frame at RoboTwin's scale, on the body (or carried by the lid)."""
        m = self.lid_frame() if on_lid else self.frame()
        return m[:3, :3] @ (np.asarray(p, float) * self.size) + m[:3, 3]

    def center(self) -> np.ndarray:
        return self.frame()[:3, 3]

    # -- geometry --------------------------------------------------------------------------------------------
    def rim_z(self) -> float:
        return float(self.to_world([0, 0, self.m.rim])[2])

    def floor_z(self) -> float:
        return float(self.to_world([0, 0, self.m.floor])[2])

    def inner_r(self) -> float:
        return self.m.inner_r * self.size

    def free_height(self) -> float:
        """Free height inside, from the floor to the closed lid's lowest point."""
        return (self.m.lid_bottom - self.m.floor) * self.size

    def inside_box(self, margin: float = 0.0) -> dict:
        """World box of the inside: the square inscribed in the inner wall, from the floor to the lid's
        bottom; ``margin`` shrinks it on every side."""
        c = self.center()
        h = self.inner_r() / np.sqrt(2) - margin
        lo = [c[0] - h, c[1] - h, self.floor_z() + margin]
        hi = [c[0] + h, c[1] + h, self.floor_z() + self.free_height() - margin]
        return {"min": [float(v) for v in lo], "max": [float(v) for v in hi],
                "center": [float((a + b) / 2) for a, b in zip(lo, hi)]}

    def footprint(self, pad: float = 0.0) -> list[float]:
        """[x_min, y_min, x_max, y_max] of the body (handles included) on the table."""
        hx, hy = (np.asarray(self.m.half_xy) * self.size) + pad
        corners = [self.to_world([sx * hx / self.size, sy * hy / self.size, 0]) for sx in (-1, 1) for sy in (-1, 1)]
        lo, hi = np.min(corners, axis=0), np.max(corners, axis=0)
        return [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])]

    # -- the lid -----------------------------------------------------------------------------------------------
    def knob_point(self) -> np.ndarray:
        """World point to grasp the lid at: the middle of its knob or handle bar, at its grasp height (follows
        the lid wherever it is)."""
        return self.to_world([self.m.knob_xy[0], self.m.knob_xy[1], self.m.knob_z], on_lid=True)

    def knob_top(self) -> float:
        return float(self.to_world([self.m.knob_xy[0], self.m.knob_xy[1], self.m.knob_top], on_lid=True)[2])

    def knob_yaw_deg(self) -> float:
        """Gripper yaw (deg, the robot API's: at pitch 90, yaw 0 closes the fingers along world x) that closes the
        fingers across the knob's narrow side."""
        lid = self.lid_frame()
        along = lid[:3, 0] if self.m.knob_size[0] <= self.m.knob_size[1] else lid[:3, 1]
        yaw = float(np.degrees(np.arctan2(along[1], along[0])))
        return float((yaw + 90.0) % 180.0 - 90.0)

    def lid_rel(self) -> np.ndarray:
        """The lid's pose in the pot's frame."""
        return np.linalg.inv(self.frame()) @ self.lid_frame()

    def lid_lift(self) -> float:
        """How high (m) the lid is above its seat (negative: lower, e.g. tipped into the pot)."""
        return float(self.lid_rel()[2, 3])

    def lid_shift(self) -> float:
        """How far (m) the lid's centre is from the pot's axis, sideways."""
        r = self.lid_rel()
        return float(np.hypot(r[0, 3], r[1, 3]))

    def lid_tilt_deg(self) -> float:
        return float(np.degrees(np.arccos(np.clip(self.lid_rel()[2, 2], -1.0, 1.0))))

    def lid_on(self) -> bool:
        """The lid is fully on: at its seat (where the model puts it) within a few mm, centred, level."""
        r = self.lid_rel()
        return bool(abs(r[2, 3]) < LID_ON_Z_M and np.hypot(r[0, 3], r[1, 3]) < LID_ON_XY_M
                    and self.lid_tilt_deg() < LID_ON_DEG)

    def lid_off(self) -> bool:
        """The lid is out of the way: lifted at least REVEAL_LIFT_M, or moved off the rim sideways."""
        return bool(self.lid_lift() > REVEAL_LIFT_M or
                    self.lid_shift() > self.m.lid_r * self.size + 0.5 * self.inner_r())

    # -- contents ---------------------------------------------------------------------------------------------
    def holds(self, actor, z_tol: float = 0.01) -> bool:
        """The actor's centre is inside the pot: within the inner wall, between the floor and the rim."""
        p = np.asarray(getattr(actor, "actor", actor).get_pose().p, float)
        c = self.center()
        return bool(np.hypot(p[0] - c[0], p[1] - c[1]) < self.inner_r() and
                    self.floor_z() - z_tol < p[2] < self.rim_z() + z_tol)

    def put_inside(self, task, make, at=(0.0, 0.0), yaw: float = 0.0, gap: float = 0.003):
        """Put an object on the pot's floor: ``make(pose)`` builds it (the pose's position is a first guess),
        then it is moved so its lowest collision point is ``gap`` above the floor and its footprint centre at
        ``at`` (m from the axis, in world x and y; kept so the footprint stays 5 mm off the wall). Returns it."""
        from ._cabinet import settle_on

        c = self.center()
        actor = make(sapien.Pose([float(c[0]), float(c[1]), self.floor_z() + 0.05], quat_z(yaw)))
        v = task.world_vertices(actor)
        half = float(np.hypot(*(v.max(axis=0)[:2] - v.min(axis=0)[:2])) / 2)
        room = max(self.inner_r() - half - 0.005, 0.0)
        d = np.asarray(at, float)
        if np.linalg.norm(d) > room:
            d = d / (np.linalg.norm(d) + 1e-9) * room
        settle_on(task, actor, [float(c[0] + d[0]), float(c[1] + d[1])], self.floor_z() + gap)
        self.contents.append(actor)
        return actor

    def entity_ids(self) -> list[int]:
        return [int(self.body.actor.per_scene_id), int(self.lid.actor.per_scene_id)]

    def oracle_info(self) -> dict:
        return {"model_id": self.model_id, "center": [float(v) for v in self.center()], "rim_z": self.rim_z(),
                "floor_z": self.floor_z(), "inner_r": self.inner_r(), "knob": [float(v) for v in self.knob_point()],
                "knob_top": self.knob_top(), "knob_yaw": self.knob_yaw_deg(), "lid_r": self.m.lid_r * self.size,
                "knob_over_lid_bottom": (self.m.knob_z - self.m.lid_bottom) * self.size,
                "lid_lift": self.lid_lift(), "lid_on": self.lid_on(), "lid_off": self.lid_off()}


def build_pot(task, xy, model_id: int, yaw: float = 0.0, size: float = 1.0, lid_mass: float = LID_MASS) -> Pot:
    """A pot standing on the table at world ``xy`` with its lid on, its handles along y turned by ``yaw`` (rad)
    about the vertical, ``size`` times RoboTwin's scale."""
    from robotwin.envs.utils.actor_utils import Actor
    from robotwin.envs.utils.create_actor import preprocess

    from ._scene import objects_dir, set_friction

    m = MODELS[model_id]
    folder = Path(objects_dir(POT)) / m.folder
    data = json.loads((folder / "model_data.json").read_text())
    scale = POT_SCALE * float(size)
    tz = float(data["transform_matrix"][2][3]) * float(size)
    parts = urdf_parts(folder, scale)
    lift = np.eye(4)
    lift[2, 3] = tz                      # the model's bottom on the table
    pose = sapien.Pose([float(xy[0]), float(xy[1]), TABLE_Z], quat_z(float(yaw)))
    scene, pose = preprocess(task, pose)
    actors = {}
    for group, body_type in (("body", "static"), ("lid", "dynamic")):
        b = scene.create_actor_builder()
        b.set_physx_body_type(body_type)
        for kind, f, t in parts[group]:
            p = _pose(lift @ t)
            if kind == "visual":
                b.add_visual_from_file(filename=str(f), pose=p, scale=[scale] * 3)
            elif body_type == "static":
                b.add_nonconvex_collision_from_file(filename=str(f), pose=p, scale=[scale] * 3)
            else:
                b.add_multiple_convex_collisions_from_file(filename=str(f), pose=p, scale=[scale] * 3)
        entity = b.build(name=f"{POT}_{group}")
        entity.set_pose(pose)
        hx, hy = np.asarray(m.half_xy) * size
        actors[group] = Actor(entity, {"scale": 1.0, "extents": [2 * hx, 2 * hy, m.lid_top * size]},
                              mass=float(lid_mass))
    set_friction(actors["lid"], LID_FRICTION)
    return Pot(actors["body"], actors["lid"], int(model_id), float(size), float(yaw))


class LiddedPots:
    """Hider: pots with their lids on, in a row; slot k is pot k's inside. ``kind`` "lid"."""

    kind = "lid"

    def __init__(self, task, spots, model_ids, yaws=None, size: float = 1.0, pad: float = 0.02):
        """``spots``: world (x, y) of each pot; ``model_ids``: one per pot (or one for all); ``yaws`` (rad)."""
        n = len(spots)
        ids = list(model_ids) if np.ndim(model_ids) else [int(model_ids)] * n
        yaws = list(yaws) if yaws is not None else [0.0] * n
        self.task = task
        self.pots = [build_pot(task, xy, mid, yaw, size) for xy, mid, yaw in zip(spots, ids, yaws)]
        for pot in self.pots:
            task.prohibited_area.append(pot.footprint(pad))
        self.items: dict[int, list] = {}

    # -- Hider ---------------------------------------------------------------------------------------------
    def slots(self) -> list[Slot]:
        out = []
        for k, pot in enumerate(self.pots):
            d = 2 * pot.inner_r() / np.sqrt(2)
            out.append(Slot(name=f"pot {k}", region=pot.inside_box(), reveal="lift",
                            capacity_m=(float(d), float(d), float(pot.free_height() - 0.005)),
                            meta={"model_id": pot.model_id, "inner_r": pot.inner_r()}))
        return out

    def put(self, slot: int, modelname: str, model_id: int, scale=None, at=(0.0, 0.0), yaw: float = 0.0):
        """The object resting on pot ``slot``'s floor (at its own scale, or ``scale``), upright as RoboTwin's
        models stand (model y up)."""
        from robotwin.envs.utils import create_actor

        from ._scene import create_scaled
        from .base import UPRIGHT, quat_mul

        def make(pose):
            q = quat_mul(list(pose.q), UPRIGHT)
            p = sapien.Pose(pose.p, q)
            if scale is None:
                return create_actor(self.task, pose=p, modelname=modelname, convex=True, model_id=model_id)
            return create_scaled(self.task, p, modelname, model_id, scale)

        actor = self.pots[slot].put_inside(self.task, make, at=at, yaw=yaw)
        steady(actor, modelname)
        self.items.setdefault(slot, []).append(actor)
        return actor

    def hidden(self, slot: int) -> bool:
        return self.pots[slot].lid_on()

    def revealed(self, slot: int) -> bool:
        return self.pots[slot].lid_off()

    def reveal_info(self, slot: int) -> dict:
        pot = self.pots[slot]
        return {"grasp": [float(v) for v in pot.knob_point()], "pitch": 90, "yaw": pot.knob_yaw_deg(),
                "lift": REVEAL_LIFT_M + 0.03, "knob_top": pot.knob_top(), "lid_r": pot.m.lid_r * pot.size,
                "rim_z": pot.rim_z(), "center": [float(v) for v in pot.center()]}

    def entity_ids(self) -> list[int]:
        return [i for pot in self.pots for i in pot.entity_ids()]

    def slot_of(self, actor) -> int | None:
        """Which pot holds the actor now (None: none)."""
        for k, pot in enumerate(self.pots):
            if pot.holds(actor):
                return k
        return None

    def all_lids_on(self) -> bool:
        return all(pot.lid_on() for pot in self.pots)

    def oracle_info(self) -> list[dict]:
        return [pot.oracle_info() for pot in self.pots]


#: a row of pots across the near half of the table: the x of its places (a task may leave some out); every knob is
#: reachable straight down by the arm on its side. A lid taken off the pot at a place's x can be put down in front
#: of the row at ROW_ASIDE[x] (beside the middle, where a plate or an object may stand)
ROW_X = (-0.33, -0.11, 0.11, 0.33)
ROW_Y = (-0.035, -0.015)
ROW_ASIDE = {-0.33: (-0.42, -0.255), -0.11: (-0.19, -0.255), 0.11: (0.19, -0.255), 0.33: (0.42, -0.255)}


def pot_row(task, n: int, models=GOOD_MODELS, jitter: float = 0.01, max_yaw_deg: float = 12.0):
    """``n`` identical lidded pots (a random one of ``models``) on ``n`` of the places of :data:`ROW_X` (random
    ones when fewer), the row's depth and each pot's place jittered, each turned a little. Returns (LiddedPots, the
    places' x, the lids' put-down spots). Everything random comes from numpy's global generator."""
    places = sorted(np.random.choice(len(ROW_X), size=n, replace=False).tolist())
    xs = [ROW_X[i] for i in places]
    y0 = float(np.random.uniform(*ROW_Y))
    spots = [(x + float(np.random.uniform(-jitter, jitter)), y0 + float(np.random.uniform(-jitter, jitter)))
             for x in xs]
    mid = int(np.random.choice(list(models)))
    yaws = np.radians(np.random.uniform(-max_yaw_deg, max_yaw_deg, n))
    return LiddedPots(task, spots, mid, yaws), xs, [list(ROW_ASIDE[x]) for x in xs]


def kinds_that_fit(kinds: dict, model_id: int, room: float = 0.008) -> list[str]:
    """The kinds whose tallest variant fits under the closed lid of pot model ``model_id`` (``room`` to spare)."""
    m = MODELS[model_id]
    return [k for k, kind in kinds.items() if kind.height <= (m.lid_bottom - m.floor) - room]


# ================================================================================================================
# Stacked cups: a column of identical upside-down cups, each set over the upturned bottom of the one below
# ================================================================================================================

#: a cup set over the upturned bottom of an identical one slides down until its inside meets that bottom's edge
#: (cups taper): its rim rests this far (m, at the model's scale) below the lower cup's top, leaving room above that
#: top, inside the upper cup, for a small item. Measured in the simulator (stacks settle 4.3 cm deep). Only
#: 021_cup 0 nests deep enough to stand steady: 1 and 2 overlap 1.6-1.8 cm, 3 only 2 mm (the stack falls over)
NEST_DEPTH = {("021_cup", 0): 0.043}
#: a stacked cup is grasped this far below its (upturned) top, on its straight tapered wall (higher, on the
#: rounded edge of its bottom, the squeezed cup slid down out of the fingers as it was lifted); its friction (at
#: the default and at 1.0, cups slipped out of the fingers)
STACK_GRIP_DEPTH = 0.026
#: mass (kg) of an item hidden in the stack (a real battery or toy car weighs 20-50 g; at RoboTwin's 10 g a cup
#: dropped on it flung it off the table)
STACK_ITEM_MASS = 0.03
CUP_FRICTION = 2.0
#: height of the inside's ceiling above the rim of an upside-down cup (its floor's top), per model
CUP_FLOOR = {("021_cup", 0): 0.0036}


class CupStack:
    """Hider: ``n`` identical upside-down cups (a ``_hide.COVERS`` model) in one column on the table at ``xy``:
    cup 0 stands on the table, cup k+1 is set over cup k's upturned bottom. Slot k is the space under cup k (on the
    table for k = 0, on cup k-1's upturned bottom otherwise). Only the top cup's bottom can be grasped; lifting a
    cup lower down drags or tips the ones above. ``kind`` "cover"."""

    kind = "cover"

    def __init__(self, task, xy, n: int, cover=("021_cup", 0), size: float = 1.0, yaw: float | None = None,
                 prohibit_padding: float = 0.03):
        from ._hide import COVERS, FLIP, settle_at, table_top
        from ._scene import create_scaled, model_size, model_size_raw, set_friction
        from .base import quat_mul

        self.task = task
        self.cover = COVERS[tuple(cover)] if not hasattr(cover, "model") else cover
        self.size = float(size)
        s0 = model_size(self.cover.model, self.cover.mid) / model_size_raw(self.cover.model, self.cover.mid)
        scale = [float(v) * self.size for v in s0]
        self.xy = (float(xy[0]), float(xy[1]))
        self.cups, self.contents = [], {}
        yaw = float(np.random.uniform(-np.pi, np.pi)) if yaw is None else float(yaw)
        q = quat_mul(quat_z(yaw), FLIP)
        z = table_top(task) + 0.0005
        for k in range(int(n)):
            cup = create_scaled(task, sapien.Pose([self.xy[0], self.xy[1], TABLE_Z + 0.3 + 0.12 * k], q),
                                self.cover.model, self.cover.mid, scale)
            settle_at(task, cup, self.xy, z if k == 0 else self._seat_z(k))
            set_friction(cup, CUP_FRICTION)
            self.cups.append(cup)
        self.home_tops: list[float] | None = None
        v = task.local_vertices(self.cups[0])
        lo, hi = v.min(axis=0), v.max(axis=0)
        self._axis_local = (lo + hi) / 2
        self._down_local = np.array([0.0, 1.0, 0.0])          # model y points down when upturned
        self._top_local = np.array([self._axis_local[0], lo[1], self._axis_local[2]])
        self._rim_local = np.array([self._axis_local[0], hi[1], self._axis_local[2]])
        task.prohibit(self.cups[0], padding=prohibit_padding)

    def remember_home(self) -> None:
        """Call once the column has settled (after RoboTwin's stability check): where each cup stands is home."""
        self.home_tops = [float(self.top(k)[2]) for k in range(self.n)]

    # -- geometry ------------------------------------------------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.cups)

    @property
    def height(self) -> float:
        return self.cover.height * self.size

    @property
    def top_r(self) -> float:
        return self.cover.top_r * self.size

    @property
    def rim_r(self) -> float:
        return self.cover.rim_r * self.size

    def _cavity_r(self, depth: float) -> float:
        """Free radius inside a cup ``depth`` (m) above its rim (interpolated from the model's cavity table)."""
        hs = [0.0] + [h * self.size for h, _ in self.cover.cavity]
        rs = [self.cover.cavity[0][1] * self.size] + [r * self.size for _, r in self.cover.cavity]
        return float(np.interp(depth, hs, rs))

    def nest_depth(self) -> float:
        """How far (m) a cup set over another slides down over its upturned bottom (:data:`NEST_DEPTH`)."""
        return NEST_DEPTH[(self.cover.model, self.cover.mid)] * self.size

    def _seat_z(self, k: int) -> float:
        """Where cup ``k`` (k >= 1) is built: its rim this high (it settles from there)."""
        below = self.task.world_vertices(self.cups[k - 1])[:, 2].max()
        return float(below - self.nest_depth() + 0.002)

    def top(self, k: int) -> np.ndarray:
        m = np.asarray(self.cups[k].actor.get_pose().to_transformation_matrix(), float)
        return m[:3, :3] @ self._top_local + m[:3, 3]

    def rim_center(self, k: int) -> np.ndarray:
        m = np.asarray(self.cups[k].actor.get_pose().to_transformation_matrix(), float)
        return m[:3, :3] @ self._rim_local + m[:3, 3]

    def axis_xy(self, k: int) -> np.ndarray:
        return self.rim_center(k)[:2]

    def tilt_deg(self, k: int) -> float:
        m = np.asarray(self.cups[k].actor.get_pose().to_transformation_matrix(), float)
        down = m[:3, :3] @ self._down_local
        return float(np.degrees(np.arccos(np.clip(-down[2], -1.0, 1.0))))

    def floor_z(self, slot: int) -> float:
        """World z of what slot ``slot`` stands on: the table, or the upturned bottom of the cup below."""
        from ._hide import table_top

        return table_top(self.task) if slot == 0 else float(self.top(slot - 1)[2])

    def room(self, slot: int) -> tuple[float, float]:
        """(height, radius) of the free space of a slot: from its floor up inside cup ``slot``; the radius is the
        cavity's narrowest (at its ceiling) and also keeps the item on the upturned bottom below (slot >= 1)."""
        floor = CUP_FLOOR[(self.cover.model, self.cover.mid)] * self.size
        h = self.height - floor - (0.0 if slot == 0 else self.nest_depth()) - 0.004
        depth0 = 0.0 if slot == 0 else self.nest_depth()
        r = min(self._cavity_r(depth0 + h), self._cavity_r(depth0)) - 0.003
        if slot > 0:
            r = min(r, self.top_r - 0.004)
        return float(h), float(r)

    def in_place(self, k: int, tol_m: float = 0.006, tilt_deg: float = 4.0) -> bool:
        """Cup ``k`` stands where it was set (its top within ``tol_m`` of its first height, on the column's axis),
        upside down and level."""
        home = self.home_tops[k] if self.home_tops is not None else float(self.top(k)[2])
        return bool(abs(self.top(k)[2] - home) < tol_m and self.tilt_deg(k) < tilt_deg and
                    np.hypot(*(self.axis_xy(k) - np.asarray(self.xy))) < tol_m + 0.004)

    def covers(self, k: int, actor, margin: float = 0.002) -> bool:
        """Cup ``k`` stands over the whole of ``actor`` (inside its rim, below its top)."""
        if self.tilt_deg(k) > 6.0:
            return False
        v = self.task.world_vertices(actor)
        c = self.axis_xy(k)
        r = np.hypot(v[:, 0] - c[0], v[:, 1] - c[1])
        rim_z = self.rim_center(k)[2]
        return bool(r.max() < self.rim_r - margin and v[:, 2].max() < self.top(k)[2] and v[:, 2].min() > rim_z - 0.01)

    def cover_of(self, actor) -> int | None:
        for k in range(self.n):
            if self.covers(k, actor):
                return k
        return None

    # -- Hider ---------------------------------------------------------------------------------------------
    def entity_ids(self) -> list[int]:
        return [int(c.actor.per_scene_id) for c in self.cups]

    def slots(self) -> list[Slot]:
        out = []
        for k in range(self.n):
            h, r = self.room(k)
            z0 = self.floor_z(k)
            x, y = self.xy
            out.append(Slot(name=f"under cup {k}", region={"min": [x - r, y - r, z0], "max": [x + r, y + r, z0 + h]},
                            reveal="lift", capacity_m=(float(r * np.sqrt(2)), float(r * np.sqrt(2)), float(h)),
                            meta={"level": k, "radius": r}))
        return out

    def fits(self, slot: int, reach: float, h: float) -> bool:
        """Whether an item ``h`` tall whose footprint reaches ``reach`` from the column's axis fits in the slot:
        within the narrowest part of the cavity above it, so that the cup lifted off does not catch it (the cups
        taper: an item touching the wall was wedged, carried off with the cup and flung)."""
        room_h, room_r = self.room(slot)
        return bool(h <= room_h and reach <= room_r)

    def put(self, slot: int, modelname: str, model_id: int, *, scale=None, yaw: float | None = None):
        """Create the model standing (as RoboTwin stands it) in slot ``slot``, on the column's axis. Raises
        ValueError if it does not fit."""
        from ._hide import make_item, settle_at

        yaw = float(np.random.uniform(-np.pi, np.pi)) if yaw is None else float(yaw)
        actor = make_item(self.task, modelname, model_id, scale=scale, yaw=yaw, xy=self.xy, lift=0.3)
        settle_at(self.task, actor, self.xy, self.floor_z(slot) + 0.001)
        v = self.task.world_vertices(actor)
        reach = float(np.hypot(v[:, 0] - self.xy[0], v[:, 1] - self.xy[1]).max())
        if not self.fits(slot, reach, float(np.ptp(v[:, 2]))):
            raise ValueError(f"{modelname} {model_id} does not fit under cup {slot} of the stack")
        body = getattr(actor, "actor", actor).find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        if body is not None:
            body.set_mass(STACK_ITEM_MASS)
        self.contents.setdefault(slot, []).append(actor)
        return actor

    def hidden(self, slot: int) -> bool:
        """Cup ``slot`` and every cup above it stand in place (an item in the slot cannot be seen)."""
        return all(self.in_place(k) for k in range(slot, self.n))

    def revealed(self, slot: int) -> bool:
        """Cup ``slot`` no longer covers what the slot held (lifted off, moved, or knocked over)."""
        items = self.contents.get(slot, [])
        if items:
            return not any(self.covers(slot, a) for a in items)
        return not self.in_place(slot)

    def reveal_info(self, slot: int) -> dict:
        """The cups to take off, top first, down to cup ``slot``: each a straight-down grasp of its upturned
        bottom and a lift clear of the column."""
        order = []
        for k in range(self.n - 1, slot - 1, -1):
            t = self.top(k)
            order.append({"cup": k, "grasp": [float(t[0]), float(t[1]), float(t[2] - STACK_GRIP_DEPTH)], "pitch": 90.0,
                          "yaw": 90.0, "grip_depth": STACK_GRIP_DEPTH,
                          "lift": float(self.height - self.nest_depth() + 0.02)})
        return {"cups": order, "top_r": self.top_r, "rim_r": self.rim_r, "height": self.height}

    def oracle_info(self) -> list[dict]:
        return [{"cup": k, "axis": [float(v) for v in self.axis_xy(k)], "top": [float(v) for v in self.top(k)],
                 "tilt": self.tilt_deg(k), "in_place": self.in_place(k)} for k in range(self.n)]


# ================================================================================================================
# A pile in a box: the target at the bottom, covered by other objects
# ================================================================================================================

#: an opaque box to hold a pile: RoboTwin's 062_plasticbox model 2 (19.4 x 19.4 cm, 11.2 cm tall at its own scale;
#: its floor's top is 1.84 cm up, its inside 16.6 cm square). The baskets (110) and the other boxes have slotted,
#: see-through or low walls. A target laid along its front wall is hidden by that wall from the head camera; the
#: 15 cm phones and keyboards ("sheets") laid centred on it cover it from above.
BOX = ("062_plasticbox", 2)
BOX_FLOOR = 0.0184
BOX_INNER_HALF = 0.083
#: friction of the target and the pile (at the default, a phone laid on a pack of cards slid off it as it settled)
PILE_FRICTION = 1.5


@dataclass(frozen=True)
class PileItem:
    model: str
    ids: tuple
    name: str
    role: str             # "target": small and flat; "sheet": long and flat, covers a target; "bulk": the rest


#: everyday objects for piles, at their model_data scale, each graspable straight down across one side (the
#: packs of playing cards, 8 cm across lying flat, are not: the fingers land on their edge)
PILE_ITEMS: dict[str, PileItem] = {
    "107_soap": PileItem("107_soap", (0, 1), "bar of soap", "target"),
    "047_mouse": PileItem("047_mouse", (0, 1), "computer mouse", "target"),
    "077_phone": PileItem("077_phone", (2, 3, 4), "phone", "sheet"),
    "116_keyboard": PileItem("116_keyboard", (0, 1, 2, 3), "keyboard", "sheet"),
    "006_hamburg": PileItem("006_hamburg", (0, 4), "hamburger", "bulk"),
    "113_coffee-box": PileItem("113_coffee-box", (1, 2, 5), "box of coffee", "bulk"),
    "112_tea-box": PileItem("112_tea-box", (1, 3), "tea box", "bulk"),
    "073_rubikscube": PileItem("073_rubikscube", (1, 2), "Rubik's cube", "bulk"),
    "075_bread": PileItem("075_bread", (2, 3, 4), "bread", "bulk"),
}


class BoxPile:
    """Hider: an open box on the table (static) with a pile in it; slot 0 is the bottom of the box. ``put`` lays
    the target on the floor, ``bury`` piles other objects over and around it. ``kind`` "cover": what covers the
    target is the objects above it, which the robot takes out."""

    kind = "cover"

    def __init__(self, task, xy, size: float = 1.2, yaw: float = 0.0, prohibit_padding: float = 0.03):
        from ._hide import table_top
        from ._scene import create_scaled, model_size, model_size_raw
        from .base import UPRIGHT, quat_mul

        self.task = task
        self.size = float(size)
        s0 = model_size(*BOX) / model_size_raw(*BOX)
        self.box = create_scaled(task, sapien.Pose([float(xy[0]), float(xy[1]), TABLE_Z],
                                                   quat_mul(quat_z(float(yaw)), UPRIGHT)),
                                 BOX[0], BOX[1], [float(v) * self.size for v in s0], body="static")
        self.xy = (float(xy[0]), float(xy[1]))
        self.yaw = float(yaw)
        self.floor_z = table_top(task) + BOX_FLOOR * self.size
        self.half = BOX_INNER_HALF * self.size
        v = task.world_vertices(self.box)
        self.rim_z = float(v[:, 2].max())
        task.prohibit(self.box, padding=prohibit_padding)
        self.target = None
        self.pile: list = []

    # -- geometry ------------------------------------------------------------------------------------------
    def inside(self, actor, margin: float = 0.0) -> bool:
        """The actor's centre is inside the box (within its walls, below its rim)."""
        p = np.asarray(actor.actor.get_pose().p if hasattr(actor, "actor") else actor.get_pose().p, float)
        d = self._local(p)
        return bool(abs(d[0]) < self.half - margin and abs(d[1]) < self.half - margin and
                    self.floor_z - 0.01 < p[2] < self.rim_z + 0.02)

    def _local(self, p) -> np.ndarray:
        c, s = np.cos(-self.yaw), np.sin(-self.yaw)
        dx, dy = p[0] - self.xy[0], p[1] - self.xy[1]
        return np.array([c * dx - s * dy, s * dx + c * dy])

    def _world_xy(self, u, v) -> tuple[float, float]:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return (float(self.xy[0] + c * u - s * v), float(self.xy[1] + s * u + c * v))

    def over(self, actor, margin: float = 0.004) -> list:
        """The pile objects lying over ``actor`` (their footprint overlaps its own and their bottom is above its
        middle), highest first."""
        v = self.task.world_vertices(actor)
        lo, hi = v.min(axis=0), v.max(axis=0)
        out = []
        for a in self.pile:
            w = self.task.world_vertices(a)
            alo, ahi = w.min(axis=0), w.max(axis=0)
            if (alo[0] < hi[0] - margin and ahi[0] > lo[0] + margin and alo[1] < hi[1] - margin and
                    ahi[1] > lo[1] + margin and alo[2] > (lo[2] + hi[2]) / 2):
                out.append((float(ahi[2]), a))
        return [a for _, a in sorted(out, key=lambda t: -t[0])]

    def _top_under(self, lo_xy, hi_xy) -> float:
        """Highest point of what already lies in the box under a footprint (the floor if nothing)."""
        z = self.floor_z
        for a in ([self.target] if self.target is not None else []) + self.pile:
            w = self.task.world_vertices(a)
            alo, ahi = w.min(axis=0), w.max(axis=0)
            if alo[0] < hi_xy[0] and ahi[0] > lo_xy[0] and alo[1] < hi_xy[1] and ahi[1] > lo_xy[1]:
                z = max(z, float(ahi[2]))
        return z

    def _make(self, modelname: str, mid: int, yaw: float):
        from ._hide import make_item

        return make_item(self.task, modelname, mid, yaw=yaw, xy=(self.xy[0], self.xy[1]), lift=0.4)

    def _drop(self, actor, xy) -> None:
        """Move a just-made actor over ``xy`` (kept inside the walls), onto whatever lies there."""
        from ._hide import settle_at

        v = self.task.world_vertices(actor)
        half = (v.max(axis=0)[:2] - v.min(axis=0)[:2]) / 2
        lim = np.maximum(self.half - 0.004 - half, 0.0)
        d = np.clip(self._local(xy), -lim, lim)
        x, y = self._world_xy(*d)
        z = self._top_under((x - half[0], y - half[1]), (x + half[0], y + half[1]))
        settle_at(self.task, actor, (x, y), z + 0.003)

    # -- Hider ---------------------------------------------------------------------------------------------
    def entity_ids(self) -> list[int]:
        return [int(self.box.actor.per_scene_id)]

    def slots(self) -> list[Slot]:
        x, y = self.xy
        h = self.half
        return [Slot(name="bottom of the box", region={"min": [x - h, y - h, self.floor_z],
                                                         "max": [x + h, y + h, self.rim_z]},
                     reveal="move", capacity_m=(2 * h, 2 * h, self.rim_z - self.floor_z), meta={"box": list(BOX)})]

    def put(self, slot: int, modelname: str, model_id: int, *, at=(0.0, 0.0), turn: float = 0.0,
            against_front: bool = False):
        """Lay the target on the box's floor, ``at`` (m from the box's centre, box frame), its long side along the
        box's x turned by ``turn`` (rad). With ``against_front`` it lies along the wall nearest the robot (``at``'s
        second value ignored), where that wall hides it from the head camera."""
        from ._hide import footprint_of
        from ._scene import set_friction

        actor = self._make(modelname, model_id, 0.0)
        set_friction(actor, PILE_FRICTION)
        own = float(np.radians(footprint_of(self.task, actor)["long_deg"]))
        self._turn(actor, self.yaw - own + float(turn))
        u, v = float(at[0]), float(at[1])
        if against_front:
            local = np.array([self._local(p) for p in self.task.world_vertices(actor)[:, :2]])
            v = -(self.half - (local[:, 1].max() - local[:, 1].min()) / 2 - 0.003)
        self._drop(actor, self._world_xy(u, v))
        self.target = actor
        return actor

    def bury(self, items, n_over: int = 1, n_heap: int = 1, spread: float = 0.03) -> list:
        """Pile ``items`` ((model, id), ...) into the box over the target: the first ``n_over`` (long flat ones,
        wider than the target) laid one on another centred on it, their long sides along it; the next ``n_heap``
        on them, within ``spread`` (m) of the target's centre (they weigh the flat ones down); the rest anywhere
        in the box. Each goes onto what lies under it. Returns their actors."""
        from ._hide import footprint_of
        from ._scene import set_friction

        f = footprint_of(self.task, self.target)
        c = np.asarray(f["center"][:2], float)
        long = float(np.radians(f["long_deg"]))
        out = []
        for i, (model, mid) in enumerate(items):
            actor = self._make(model, int(mid), 0.0)
            set_friction(actor, PILE_FRICTION)
            if i < n_over:
                own = float(np.radians(footprint_of(self.task, actor)["long_deg"]))
                self._turn(actor, long - own + float(np.random.uniform(-0.05, 0.05)))
                xy = c + np.random.uniform(-0.004, 0.004, 2)
            elif i < n_over + n_heap:
                self._turn(actor, float(np.random.uniform(-np.pi, np.pi)))
                xy = c + np.random.uniform(-spread, spread, 2)
            else:
                self._turn(actor, float(np.random.uniform(-np.pi, np.pi)))
                xy = np.asarray(self._world_xy(*np.random.uniform(-self.half, self.half, 2)))
            self.pile.append(actor)
            self._drop(actor, (float(xy[0]), float(xy[1])))
            out.append(actor)
        return out

    @staticmethod
    def _turn(actor, angle: float) -> None:
        from .base import quat_mul

        e = actor.actor
        pose = e.get_pose()
        e.set_pose(sapien.Pose(pose.p, quat_mul(quat_z(float(angle)), list(pose.q))))

    def hidden(self, slot: int = 0) -> bool:
        return self.target is not None and bool(self.over(self.target))

    def revealed(self, slot: int = 0) -> bool:
        return self.target is not None and not self.over(self.target)

    def reveal_info(self, slot: int = 0) -> dict:
        """The objects lying over the target, highest first, each with its grasp facts."""
        from ._hide import footprint_of

        return {"over": [{"index": self.pile.index(a), **footprint_of(self.task, a)} for a in self.over(self.target)],
                "rim_z": self.rim_z, "floor_z": self.floor_z}

    def oracle_info(self) -> dict:
        from ._hide import footprint_of

        return {"center": list(self.xy), "half": self.half, "rim_z": self.rim_z, "floor_z": self.floor_z,
                "pile": [footprint_of(self.task, a) for a in self.pile]}
