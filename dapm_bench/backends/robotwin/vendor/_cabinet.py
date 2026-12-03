"""RoboTwin's chest of drawers ``036_cabinet`` (PartNet-Mobility 46653) as a reusable hider (``_components.Hider``,
one slot per drawer), for every task that uses drawers.

The model: a cabinet body (``link_0``) and three drawers on prismatic joints (``link_1`` bottom, ``link_2``
middle, ``link_3`` top), each with a bar handle along the top of its front. At RoboTwin's own scale (0.27) it is
23 cm wide, 24 cm deep and 43.5 cm tall; a drawer is 20 x 20 cm inside, its walls 10 cm high, and it slides out
up to 17.8 cm. :class:`Cabinet` builds it at a size of our choosing (``size`` 1.0 = RoboTwin's), its front towards
the robot (-y), the root fixed and the drawers closed; it reads and sets the drawers, gives handle points and
inside boxes in world coordinates, and puts objects into drawers so they rest there.

Drawers (slots) are numbered from the top: slot 0 is the top drawer. Geometry constants are in the cabinet's
*base frame* at RoboTwin's scale: x towards the back (the front faces -x), y across, z up, origin at the closed
cabinet's centre; they are the part bounds of the model's meshes (``mobility.urdf``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import sapien

from dapm_bench.tasks._components import Slot
from dapm_bench.tasks.base import TABLE_Z, quat_mul, quat_z

CABINET = "036_cabinet"
CABINET_ID = 46653
#: RoboTwin's scale of the model (its model_data.json); ``size`` multiplies it
MODEL_SCALE = 0.27
#: half height of the cabinet at MODEL_SCALE (its origin is at its centre)
HALF_HEIGHT = 0.2169
#: half depth (x) and half width (y) of the body; the drawer fronts' outer face is at x = FRONT_X
HALF_DEPTH, HALF_WIDTH = 0.117, 0.116
FRONT_X = -0.112
#: the links of the drawers, top first
DRAWER_LINKS = ("link_3", "link_2", "link_1")
NAMES = ("top drawer", "middle drawer", "bottom drawer")
#: per drawer (top first), closed: the handle bar's centre (x, z; it spans y -0.101 .. 0.101, is 5 mm high and
#: stands 14 mm out of the front) and the inside: floor top z and wall top z (it spans INSIDE_X, INSIDE_Y)
HANDLE_X = -0.119
HANDLE_Z = (0.2005, 0.055, -0.0905)
HANDLE_HALF_SPAN = 0.101
FLOOR_Z = (0.092, -0.053, -0.199)
WALL_TOP_Z = (0.193, 0.048, -0.098)
#: under the top panel / the drawer above, and the top of the drawer's front panel (base z)
CEILING_Z = (0.207, 0.086, -0.058)
FRONT_TOP_Z = (0.218, 0.073, -0.073)
INSIDE_X = (-0.099, 0.098)
INSIDE_Y = (-0.098, 0.099)
#: the drawers' travel: the model's own limit (0.66 unscaled) leaves the back 2 cm of a drawer's inside under the
#: cabinet; we let them come out 0.23 (base units), the inside wholly out and 2 cm clear of the cabinet's face,
#: so whatever lies anywhere in a drawer can be seen and taken from above (a full-extension slide)
MODEL_TRAVEL = 0.66 * MODEL_SCALE
TRAVEL = 0.23
#: a drawer counts as fully closed below this travel, and as revealing its inside from this open fraction
CLOSED_M = 0.003
#: open drawers pulled out to stops further apart than this (m) look different from the head camera
OPEN_ALIKE_M = 0.005
REVEALED_FRACTION = 0.6
#: the axis a drawer slides out along, in the base frame
OUT_AXIS = np.array([-1.0, 0.0, 0.0])
#: link_0 = base * R0 (the URDF's fixed joint, rpy (pi/2, 0, -pi/2))
R0 = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


class Cabinet:
    """The cabinet standing on the table at world ``xy``, drawers closed, root fixed, front towards the robot
    (-y; ``yaw`` turns it about the vertical from there), ``size`` times RoboTwin's scale. Each drawer weighs
    ``drawer_mass`` (kg) and its slide has viscous ``damping`` (N s/m), so a drawer let go stays where it is; its
    surfaces have ``friction``."""

    kind = "drawer"

    def __init__(self, task, xy, size: float = 1.0, yaw: float = 0.0, drawer_mass: float = 0.3,
                 damping: float = 20.0, friction: float = 0.8, travel: float = TRAVEL):
        from robotwin.envs.utils.actor_utils import ArticulationActor
        from robotwin.envs.utils.create_actor import preprocess

        self.task, self.size, self._travel = task, float(size), float(travel)
        modeldir = Path(os.environ["ASSETS_PATH"]) / "assets" / "objects" / CABINET / str(CABINET_ID)
        data = json.loads((modeldir / "model_data.json").read_text())
        scale = MODEL_SCALE * self.size
        data["scale"] = scale
        box = json.loads((modeldir / "bounding_box.json").read_text())
        data["extents"] = (np.array(box["max"]) - np.array(box["min"])).tolist()
        # as RoboTwin's put_object_cabinet: turned 90 deg about z to face -y; the origin is the cabinet's centre
        pose = sapien.Pose([float(xy[0]), float(xy[1]), TABLE_Z + HALF_HEIGHT * self.size],
                           quat_z(np.pi / 2 + float(yaw)))
        scene, pose = preprocess(task, pose)
        loader = scene.create_urdf_loader()
        loader.scale = scale
        loader.fix_root_link = True
        loader.load_multiple_collisions_from_file = True
        art = loader.load_multiple(str(modeldir / "mobility.urdf"))[0][0]
        art.set_pose(pose)
        art.set_name(CABINET)
        self.actor = ArticulationActor(art, data, mass=drawer_mass)
        for joint in art.get_active_joints():
            joint.set_limits([[0.0, self._travel * self.size]])
            joint.set_drive_properties(stiffness=0.0, damping=float(damping))
            joint.set_drive_target(0.0)
        art.set_qpos(np.zeros(art.dof))
        art.set_qvel(np.zeros(art.dof))
        names = [j.get_child_link().get_name() for j in art.get_active_joints()]
        self._qi = [names.index(link) for link in DRAWER_LINKS]
        # wood, not ice: what lies in a drawer rides along when it is pulled
        material = sapien.physx.PhysxMaterial(float(friction), float(friction), 0.0)
        for link in art.get_links():
            for shape in link.get_collision_shapes():
                shape.set_physical_material(material)
        self.contents: dict[int, list] = {}
        if hasattr(task, "prohibit"):
            task.prohibit(self.actor, padding=0.02)

    # -- the parts -----------------------------------------------------------------------------------
    @property
    def entity(self):
        return self.actor.actor

    @property
    def n(self) -> int:
        return len(DRAWER_LINKS)

    def link(self, name: str):
        return self.actor.link_dict[name]

    def entity_ids(self) -> list[int]:
        return [int(link.entity.per_scene_id) for link in self.entity.get_links()]

    def drawer_entity_ids(self, drawer: int) -> list[int]:
        return [int(self.link(DRAWER_LINKS[drawer]).entity.per_scene_id)]

    # -- frames ----------------------------------------------------------------------------------------
    def base_matrix(self) -> np.ndarray:
        """World pose of the base frame (x back, y across, z up, origin at the centre of the closed cabinet)."""
        m = np.asarray(self.link("link_0").entity.get_pose().to_transformation_matrix(), float)
        out = m.copy()
        out[:3, :3] = m[:3, :3] @ R0.T
        return out

    def to_world(self, p_base, drawer: int | None = None) -> np.ndarray:
        """A base-frame point (at RoboTwin's scale; on drawer ``drawer``, which carries it out as it opens) in
        world coordinates."""
        p = np.asarray(p_base, float) * self.size
        if drawer is not None:
            p = p + OUT_AXIS * self.travel(drawer)
        m = self.base_matrix()
        return m[:3, :3] @ p + m[:3, 3]

    def out_dir(self) -> np.ndarray:
        """World direction a drawer slides out along (-y when the front faces the robot)."""
        return self.base_matrix()[:3, :3] @ OUT_AXIS

    # -- the drawers' joints -----------------------------------------------------------------------------
    def max_travel(self) -> float:
        return self._travel * self.size

    def travel(self, drawer: int) -> float:
        """How far (m) the drawer is pulled out."""
        return float(self.entity.get_qpos()[self._qi[drawer]])

    def open_fraction(self, drawer: int) -> float:
        return self.travel(drawer) / self.max_travel()

    def set_travel(self, drawer: int, metres: float) -> None:
        """Put the drawer (and nothing in it) at ``metres`` of travel."""
        q = np.asarray(self.entity.get_qpos(), float).copy()
        q[self._qi[drawer]] = float(np.clip(metres, 0.0, self.max_travel()))
        self.entity.set_qpos(q)
        self.entity.set_qvel(np.zeros_like(q))

    def drive(self, drawer: int, speed: float) -> None:
        """Drive the drawer's slide at ``speed`` (m/s, + pulls it out) through its damper; 0 lets it be (a
        scripted pull for tests and scripted scenes; the robot pulls by the handle)."""
        joint = self.entity.get_active_joints()[self._qi[drawer]]
        joint.set_drive_velocity_target(float(speed))

    def is_closed(self, drawer: int, tol: float = CLOSED_M) -> bool:
        return self.travel(drawer) < tol * self.size

    def all_closed(self, tol: float = CLOSED_M) -> bool:
        return all(self.is_closed(d, tol) for d in range(self.n))

    # -- points and boxes -----------------------------------------------------------------------------------
    def handle_point(self, drawer: int, across: float = 0.0) -> np.ndarray:
        """World point on the drawer's handle bar; ``across`` in -1 .. 1 moves along the bar, to the cabinet's
        left (-1) or right (+1) as the robot sees it (base +y is world -x)."""
        y = -float(np.clip(across, -1.0, 1.0)) * HANDLE_HALF_SPAN * 0.8
        return self.to_world([HANDLE_X, y, HANDLE_Z[drawer]], drawer)

    def handle_half_span(self) -> float:
        return HANDLE_HALF_SPAN * self.size

    def inside_box(self, drawer: int, margin: float = 0.0, to: str = "wall") -> dict:
        """World box (axis-aligned; the cabinet stands square to the table) of the drawer's inside, from its
        floor top up to its wall top (``to="wall"``) or to what is above it (``to="ceiling"``): {"min", "max",
        "center"}, plain lists. ``margin`` shrinks it on every side but the floor."""
        top = (WALL_TOP_Z if to == "wall" else CEILING_Z)[drawer]
        corners = [self.to_world([x, y, z], drawer) for x in INSIDE_X for y in INSIDE_Y for z in (FLOOR_Z[drawer], top)]
        lo, hi = np.min(corners, axis=0), np.max(corners, axis=0)
        lo[:2] += margin
        hi -= margin
        return {"min": [float(v) for v in lo], "max": [float(v) for v in hi], "center": [float(v) for v in (lo + hi) / 2]}

    def floor_z(self, drawer: int) -> float:
        return float(self.to_world([0.0, 0.0, FLOOR_Z[drawer]], drawer)[2])

    def front_top_z(self, drawer: int) -> float:
        """World z of the top of the drawer's front panel (it stands a little above the side walls)."""
        return float(self.to_world([FRONT_X, 0.0, FRONT_TOP_Z[drawer]], drawer)[2])

    def front_y(self) -> float:
        """World y of the closed drawers' fronts (the cabinet facing -y)."""
        return float(self.to_world([FRONT_X, 0.0, 0.0])[1])

    def footprint(self, pulled: float = 0.0) -> list[float]:
        """[x_min, y_min, x_max, y_max] on the table of the cabinet with a drawer out by ``pulled`` (m), for
        prohibited areas."""
        out = (HALF_DEPTH + 0.014) + pulled / self.size
        c = [self.to_world([x, y, 0.0]) for x in (-out, HALF_DEPTH) for y in (-HALF_WIDTH, HALF_WIDTH)]
        lo, hi = np.min(c, axis=0), np.max(c, axis=0)
        return [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])]

    def drawer_of(self, xyz, z_tol: float = 0.02) -> int | None:
        """Which drawer's inside the world point is in (None: in none)."""
        p = np.asarray(xyz, float)
        for d in range(self.n):
            b = self.inside_box(d, to="ceiling")
            if all(b["min"][k] - 0.005 <= p[k] <= b["max"][k] + 0.005 for k in (0, 1)) and \
                    b["min"][2] - z_tol <= p[2] <= b["max"][2]:
                return d
        return None

    # -- the Hider interface -------------------------------------------------------------------------------
    def slots(self) -> list[Slot]:
        out = []
        for d in range(self.n):
            box = self.inside_box(d, to="ceiling")
            size = np.asarray(box["max"]) - np.asarray(box["min"])
            out.append(Slot(name=NAMES[d], region={"min": box["min"], "max": box["max"]}, reveal="pull",
                            capacity_m=(float(size[0]), float(size[1]), float(size[2])),
                            meta={"drawer": d, "wall_top_z": self.inside_box(d)["max"][2]}))
        return out

    def hidden(self, slot: int) -> bool:
        return self.is_closed(slot)

    def revealed(self, slot: int) -> bool:
        """Open far enough for a camera above to see the inside and an arm to reach in."""
        return self.open_fraction(slot) >= REVEALED_FRACTION

    def reveal_info(self, slot: int) -> dict:
        """A level pull: grasp the handle bar with the fingers pointing into the cabinet (pitch 0, yaw 0) and
        closing vertically (roll 90), then move by ``motion``."""
        out = self.out_dir() * (self.max_travel() - self.travel(slot))
        return {"grasp": [float(v) for v in self.handle_point(slot)], "pitch": 0.0, "yaw": 0.0, "roll": 90.0,
                "motion": [float(v) for v in out], "handle_half_span": self.handle_half_span(),
                "front_top_z": self.front_top_z(slot),
                "front_y": float(self.to_world([FRONT_X, 0.0, 0.0], slot)[1]),
                "travel": self.travel(slot), "max_travel": self.max_travel()}

    def put(self, slot: int, modelname: str, model_id: int, *, scale=None, at=(0.5, 0.5), long_along: str = "y",
            yaw: float = 0.0, gap: float = 0.003):
        """Create the model lying flat in drawer ``slot`` (shortest axis up, longest along world ``long_along``,
        then turned ``yaw`` about the vertical), its footprint centred at ``at`` (fractions of the inside's x
        and y extent; (0.5, 0.5) is the middle), ``gap`` above the floor. ``scale``: None for the model_data's,
        else a number (or the model's x, y, z). Returns the Actor."""
        make = make_flat(self.task, modelname, model_id, scale=scale, long_along=long_along, yaw=yaw)
        actor = self.put_made(slot, make, at=at, gap=gap)
        return actor

    def put_made(self, slot: int, make, at=(0.5, 0.5), gap: float = 0.003, wall_gap: float = 0.006):
        """As :meth:`put`, for an actor that ``make(pose)`` builds (in the orientation it chooses). The footprint
        is moved in from the walls where ``at`` would put it against or through them."""
        b = self.inside_box(slot)
        actor = make(sapien.Pose([b["center"][0], b["center"][1], b["min"][2] + 0.05], [1.0, 0.0, 0.0, 0.0]))
        half = footprint_size(self.task, actor)[:2] / 2 + wall_gap
        xy = []
        for k in (0, 1):
            lo, hi = b["min"][k] + half[k], b["max"][k] - half[k]
            want = b["min"][k] + at[k] * (b["max"][k] - b["min"][k])
            xy.append(float(np.clip(want, lo, hi)) if lo <= hi else (lo + hi) / 2)
        settle_on(self.task, actor, xy, b["min"][2] + gap)
        self.contents.setdefault(slot, []).append(actor)
        return actor

    def fits(self, slot: int, actor, margin: float = 0.005) -> bool:
        """The actor lies wholly inside the drawer, below its wall top (nothing sticks out)."""
        v = self.task.world_vertices(actor)
        b = self.inside_box(slot)
        return bool(np.all(v[:, 0] >= b["min"][0] - margin) and np.all(v[:, 0] <= b["max"][0] + margin)
                    and np.all(v[:, 1] >= b["min"][1] - margin) and np.all(v[:, 1] <= b["max"][1] + margin)
                    and np.all(v[:, 2] <= b["max"][2] + margin))

    def oracle_info(self) -> dict:
        """Plain facts of the cabinet for a solver: per drawer its handle, travel and inside."""
        return {"front_y": self.front_y(), "max_travel": self.max_travel(),
                "drawers": [{"name": NAMES[d], "handle": [float(v) for v in self.handle_point(d)], "face_y": self.front_y(),
                             "travel": self.travel(d), "open_fraction": self.open_fraction(d),
                             "inside": self.inside_box(d), "reveal": self.reveal_info(d)} for d in range(self.n)]}


# -- objects lying in drawers --------------------------------------------------------------------------------
def flat_quat(extents, long_along: str = "y") -> list[float]:
    """w, x, y, z of the orientation that lays a model flat: its shortest own axis up, its longest along world
    ``long_along`` ('x' or 'y'). ``extents`` are its own x, y, z sizes."""
    import transforms3d as t3d

    short, mid, long_ = (int(i) for i in np.argsort(np.asarray(extents, float)))
    rot = np.zeros((3, 3))
    rot[:, short] = [0.0, 0.0, 1.0]
    rot[:, long_] = [0.0, 1.0, 0.0] if long_along == "y" else [1.0, 0.0, 0.0]
    rot[:, mid] = [1.0, 0.0, 0.0] if long_along == "y" else [0.0, 1.0, 0.0]
    if np.linalg.det(rot) < 0:
        rot[:, mid] *= -1
    return [float(v) for v in t3d.quaternions.mat2quat(rot)]


def model_extents(modelname: str, mid: int, scale=None) -> np.ndarray:
    """A model's own x, y, z sizes (m) at its model_data scale, or at ``scale``."""
    from dapm_bench.tasks._scene import model_size, model_size_raw

    if scale is None:
        return model_size(modelname, mid)
    return model_size_raw(modelname, mid) * np.asarray(scale if np.ndim(scale) else (scale,) * 3, float)


def make_flat(task, modelname: str, mid: int, scale=None, long_along: str = "y", yaw: float = 0.0):
    """A ``make(pose)`` for :meth:`Cabinet.put_made`: the model laid flat (see :func:`flat_quat`), at its own
    scale or at ``scale``."""
    from robotwin.envs.utils import create_actor

    from dapm_bench.tasks._scene import create_scaled

    q = quat_mul(quat_z(float(yaw)), flat_quat(model_extents(modelname, mid, scale), long_along))

    def make(pose):
        pose = sapien.Pose(pose.p, q)
        if scale is None:
            return create_actor(task, pose=pose, modelname=modelname, convex=True, model_id=mid)
        return create_scaled(task, pose, modelname, mid, scale)

    return make


def rel_scale(modelname: str, mid: int, k: float) -> list[float]:
    """The absolute scale (x, y, z) that makes a model ``k`` times its model_data size."""
    from dapm_bench.tasks._scene import model_size, model_size_raw

    return [float(v) for v in k * model_size(modelname, mid) / model_size_raw(modelname, mid)]


def footprint_size(task, actor) -> np.ndarray:
    """World x, y, z extent of an actor's collision shapes as it stands now."""
    v = task.world_vertices(actor)
    return v.max(axis=0) - v.min(axis=0)


def settle_on(task, actor, xy, floor_z: float) -> None:
    """Move a just-built actor so its collision footprint is centred on ``xy`` and its lowest point is at
    ``floor_z`` (world)."""
    entity = getattr(actor, "actor", actor)
    v = task.world_vertices(actor)
    lo, hi = v.min(axis=0), v.max(axis=0)
    pose = entity.get_pose()
    p = np.asarray(pose.p, float) + [xy[0] - (lo[0] + hi[0]) / 2, xy[1] - (lo[1] + hi[1]) / 2, floor_z - lo[2]]
    entity.set_pose(sapien.Pose([float(c) for c in p], list(pose.q)))


def make_upright(task, modelname: str, mid: int, scale=None, yaw: float = 0.0):
    """A ``make(pose)`` for :meth:`Cabinet.put_made`: the model standing as RoboTwin stands it (model y up)."""
    from robotwin.envs.utils import create_actor

    from dapm_bench.tasks._scene import create_scaled
    from dapm_bench.tasks.base import UPRIGHT

    q = quat_mul(quat_z(float(yaw)), UPRIGHT)

    def make(pose):
        pose = sapien.Pose(pose.p, q)
        if scale is None:
            return create_actor(task, pose=pose, modelname=modelname, convex=True, model_id=mid)
        return create_scaled(task, pose, modelname, mid, scale)

    return make


def make_round(task, modelname: str, mid: int, scale, radius_k: float = 0.5):
    """A ``make(pose)`` for :meth:`Cabinet.put_made`: a round model (a ball, an apple) with a sphere for its
    collision shape (its convex hull rolls like a polyhedron), ``radius_k`` times its mean extent across, centred
    where its mesh is; the model's visual mesh as it is, standing as RoboTwin stands it."""
    from pathlib import Path

    from robotwin.envs.utils.actor_utils import Actor
    from robotwin.envs.utils.create_actor import get_glb_or_obj_file, preprocess

    from dapm_bench.tasks._scene import objects_dir
    from dapm_bench.tasks.base import UPRIGHT

    modeldir = Path(objects_dir(modelname))
    data = json.loads((modeldir / f"model_data{mid}.json").read_text())
    s3 = np.asarray(scale if np.ndim(scale) else (scale,) * 3, float)
    extents = np.asarray(data["extents"], float) * s3
    centre = np.asarray(data["center"], float) * s3
    radius = float(radius_k * np.mean(extents))
    visual = get_glb_or_obj_file(modeldir / "visual", mid) if (modeldir / "visual").exists() else \
        get_glb_or_obj_file(modeldir, mid)

    def make(pose):
        scene, p = preprocess(task, sapien.Pose(pose.p, UPRIGHT))
        builder = scene.create_actor_builder()
        builder.set_physx_body_type("dynamic")
        builder.add_sphere_collision(pose=sapien.Pose([float(c) for c in centre]), radius=radius)
        builder.add_visual_from_file(filename=str(visual), scale=[float(v) for v in s3])
        entity = builder.build(name=modelname)
        entity.set_pose(p)
        d = dict(data, scale=[float(v) for v in s3])
        return Actor(entity, d)

    return make


# -- the scene of a drawer task ------------------------------------------------------------------------------
class CabinetTask:
    """Mixin of the tasks built on cabinets: ``class t(CabinetTask, BenchTask, Base_Task)``. It places one or two
    cabinets beside the table's middle with their fronts towards the robot, puts things in drawers, adds the
    plate in front, and adds the drawers' clue checks to the passive check (every drawer fully closed unless the
    task opened it, nothing sticking out of a drawer)."""

    #: size relative to RoboTwin's (0.7: 30 cm tall, drawers 13.8 cm square inside, the top one reachable from
    #: above); |x| and y of a cabinet's centre (the camera arm reaches over its drawers from the table's middle,
    #: they come out to y ~ -0.14)
    CABINET_SIZE = 0.7
    CABINET_TRAVEL = TRAVEL
    CABINET_X = (0.12, 0.14)
    CABINET_Y = (0.06, 0.08)
    #: the plate: RoboTwin's 003_plate at 0.8 of its size (18 cm), in front of the drawers' pull-out lanes;
    #: PLATE_SIDE_X (|x| range), if set, puts it a little to the other side of a single cabinet instead
    PLATE_X, PLATE_Y, PLATE_SCALE = (-0.02, 0.02), -0.25, 0.02
    PLATE_SIDE_X: tuple | None = None
    #: friction of what lies in a drawer (so a pull carries it along)
    ITEM_FRICTION = 1.0

    @staticmethod
    def local_vertices(actor) -> np.ndarray:
        """As ``BenchTask.local_vertices``, also for sphere collision shapes (round items, :func:`make_round`):
        points on the sphere stand in for its vertices."""
        from hexashell.benches.robotwin.sim import pose_matrix

        entity = getattr(actor, "actor", actor)
        body = entity.find_component_by_type(sapien.physx.PhysxRigidBaseComponent)
        unit = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)],
                        float)
        unit /= np.linalg.norm(unit, axis=1, keepdims=True)
        points = []
        for shape in body.get_collision_shapes():
            m = pose_matrix(shape.get_local_pose())
            if isinstance(shape, sapien.physx.PhysxCollisionShapeSphere):
                v = unit * float(shape.get_radius())
            elif hasattr(shape, "get_vertices"):
                v = np.asarray(shape.get_vertices(), float) * np.asarray(shape.get_scale(), float)
            else:
                continue
            points.append(v @ m[:3, :3].T + m[:3, 3])
        if not points:
            raise ValueError(f"{entity.get_name()} has no convex or sphere collision shapes")
        return np.concatenate(points)

    def build_cabinets(self, sides) -> list:
        """One cabinet per side (-1 left, +1 right of the table's middle)."""
        self.cabinets = []
        for side in sides:
            xy = (float(side) * float(np.random.uniform(*self.CABINET_X)), float(np.random.uniform(*self.CABINET_Y)))
            cab = Cabinet(self, xy, size=self.CABINET_SIZE, travel=self.CABINET_TRAVEL)
            self.prohibited_area.append(cab.footprint(pulled=cab.max_travel() + 0.04))
            self.cabinets.append(cab)
        self.opened: set = set()
        return self.cabinets

    def places(self) -> list[tuple[int, int]]:
        """Every (cabinet, drawer) of the scene."""
        return [(c, d) for c, cab in enumerate(self.cabinets) for d in range(cab.n)]

    def place_name(self, place) -> str:
        name = NAMES[place[1]]
        if len(self.cabinets) > 1:
            name += " of the " + ("left" if self.cabinets[place[0]].to_world([0, 0, 0])[0] < 0 else "right") + " cabinet"
        return name

    def put_in(self, place, modelname: str, mid: int, k: float = 1.0, at=(0.5, 0.5), make=None, **kw):
        """Model ``mid`` of ``modelname`` at ``k`` times its model_data size lying in drawer ``place`` (or built
        by ``make``)."""
        from dapm_bench.tasks._scene import set_friction

        cab = self.cabinets[place[0]]
        if make is None:
            actor = cab.put(place[1], modelname, mid, scale=rel_scale(modelname, mid, k), at=at, **kw)
        else:
            actor = cab.put_made(place[1], make, at=at, **kw)
        set_friction(actor, self.ITEM_FRICTION)
        return actor

    def open_drawer(self, place, fraction: float = 1.0) -> None:
        """Start the episode with this drawer pulled out (contents put in afterwards ride along)."""
        cab = self.cabinets[place[0]]
        cab.set_travel(place[1], fraction * cab.max_travel())
        self.opened.add(tuple(place))

    def add_front_plate(self):
        from dapm_bench.tasks._scene import create_scaled
        from dapm_bench.tasks.base import UPRIGHT

        x = float(np.random.uniform(*self.PLATE_X))
        if self.PLATE_SIDE_X is not None and len(self.cabinets) == 1:
            side = 1.0 if self.cabinets[0].to_world([0, 0, 0])[0] > 0 else -1.0
            x = -side * float(np.random.uniform(*self.PLATE_SIDE_X))
        self.plate = create_scaled(self, sapien.Pose([x, self.PLATE_Y, TABLE_Z], UPRIGHT), "003_plate", 0,
                                   self.PLATE_SCALE, body="static")
        self.prohibit(self.plate, padding=0.04)
        return self.plate

    def drawers_clue(self) -> str | None:
        """Why the drawers give the answer away at the start, or None: a drawer open that the task did not open; a
        single open drawer holding items (it points at where they are); open drawers pulled out to different stops
        (one stands out); an item sticking out of its drawer."""
        for c, cab in enumerate(self.cabinets):
            for d in range(cab.n):
                if (c, d) not in self.opened and not cab.is_closed(d):
                    return "clue:drawer_open"
        open_places = [(c, d) for c, cab in enumerate(self.cabinets) for d in range(cab.n) if not cab.is_closed(d)]
        if len([p for p in open_places if self.cabinets[p[0]].contents.get(p[1])]) == 1:
            return "clue:lone_open"
        travels = [self.cabinets[c].travel(d) for c, d in open_places]
        if travels and max(travels) - min(travels) > OPEN_ALIKE_M:
            return "clue:open_unlike"
        for c, cab in enumerate(self.cabinets):
            for d, actors in cab.contents.items():
                if not all(cab.fits(d, a) for a in actors):
                    return "clue:sticks_out"
        return None

    def passive_ok(self, px, pts_visible):
        why = self.drawers_clue()
        if why:
            return False, why
        return super().passive_ok(px, pts_visible)

    def where(self, actor) -> tuple[int, int] | None:
        """The (cabinet, drawer) an actor's centre is in, or None."""
        p = self.box(actor)["center"]
        for c, cab in enumerate(self.cabinets):
            d = cab.drawer_of(p)
            if d is not None:
                return (c, d)
        return None

    def hider_states(self) -> dict[str, bool]:
        return {f"cabinet {c} {NAMES[d]}": cab.revealed(d) for c, cab in enumerate(self.cabinets) for d in range(cab.n)}

    def cabinets_info(self) -> dict:
        out = {"cabinets": [c.oracle_info() for c in self.cabinets]}
        if getattr(self, "plate", None) is not None:
            out.update(plate=self.xyz(self.plate), plate_top=self.box(self.plate)["max"][2])
        return out
