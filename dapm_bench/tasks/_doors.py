"""Doors (SAPIEN side): RoboTwin's microwave ``044_microwave`` as a reusable hider (``_components.Hider``, one slot:
the inside), built with its door closed or open at a size of our choosing, its door joint read and set,
self-closing (a joint drive towards closed), the handle grasp point, the swing of the handle, and the inside box.

The model (PartNet-Mobility 7167 and 7310, RoboTwin's ids 0 and 1): a body and a door on a revolute joint
hinged on the left (as the robot sees it), opening towards the robot through 0 .. 90 deg; 7167 also has two
knobs. Both have a vertical bar handle on the door's right edge. RoboTwin's own scale (0.15) makes a toy-sized
microwave (23 cm wide, 10 cm high inside); :class:`Microwave` builds it ``size`` times larger.

Collision. The body's collision mesh is the whole frame as *one* convex hull in RoboTwin's loading (a solid
block: nothing fits inside). Loaded as a triangle mesh instead, its floor lets objects fall through (the mesh's
faces point the wrong way for contacts). So the body's collision is five static boxes (floor, ceiling, side walls,
back wall) spanning its measured outside and cavity: collision proxies of the same model, the visuals stay
RoboTwin's. The articulation keeps the door (convex) and the visuals; door and body do not collide with each
other (the hinge keeps the door in place).

Geometry constants are in the microwave's *frame*: x to the right (as the robot sees it), y to the back, z up,
origin at the URDF root, in model units (scale 1); the front faces -y. ``yaw`` turns the whole microwave.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sapien

from ._components import Slot
from ._scene import objects_dir
from .base import TABLE_Z, UPRIGHT, quat_mul, quat_z

MICROWAVE = "044_microwave"
#: RoboTwin's own scale of both models (model_data.json); ``size`` multiplies it
MODEL_SCALE = 0.15
#: SAPIEN collision groups (g0 contact type, g1 affinity; everything else in the scene is [1, 1, 0, 0]): door and body
#: each touch everything else but not each other. (Its g2/g3 ignore pair, tried first, also stopped the body from
#: touching anything else.)
DOOR_GROUPS, BODY_GROUPS = [4, 1, 0, 0], [2, 1, 0, 0]
#: the door counts as closed below this angle, and as revealing the inside from this one (rad)
CLOSED_RAD = float(np.radians(2.0))
REVEALED_RAD = float(np.radians(60.0))


@dataclass(frozen=True)
class Model:
    folder: str
    body: str                      # the body link
    door: str                      # the door link
    bottom: float                  # the frame's origin above the model's lowest point
    outer: tuple                   # (x_min, x_max), (y_min (front of the body), y_max), (z_min, z_max) of the body
    door_y: float                  # the door's outer face (closed)
    handle: tuple                  # the handle bar's centre (x, y, z), closed
    handle_half: float             # half the free length of the bar between its stand-offs (z)
    inside: tuple                  # (x_min, x_max), (y_min, y_max), (z_min, z_max): the cavity, door closed


#: measured from the collision meshes (per-shape boxes; the inside by rays cast in the hollow body: 7167's cavity
#: is 0.97 x 0.93 x 0.68 model units, 7310's 0.88 x 0.68 x 0.69)
MODELS = (
    Model("7167", "link_3", "link_0", 0.495, ((-0.762, 0.796), (-0.438, 0.567), (-0.495, 0.435)), -0.516,
          (0.381, -0.607, 0.0), 0.2, ((-0.66, 0.305), (-0.438, 0.493), (-0.343, 0.334))),
    Model("7310", "link_1", "link_0", 0.426, ((-0.664, 0.654), (-0.532, 0.668), (-0.426, 0.464)), -0.584,
          (0.3225, -0.623, 0.02), 0.22, ((-0.564, 0.314), (-0.532, 0.15), (-0.326, 0.364))),
)


class Microwave:
    """A microwave standing on the table at world ``xy`` (the centre of its body's footprint), its front towards the
    robot (-y; ``yaw`` turns it), ``size`` times RoboTwin's scale, door at ``door`` rad (0 closed .. pi/2 open)."""

    kind = "door"

    def __init__(self, task, xy, model: int = 0, size: float = 1.5, yaw: float = 0.0, door: float = 0.0,
                 door_mass: float = 0.3, damping: float = 0.05):
        from robotwin.envs.utils.actor_utils import ArticulationActor
        from robotwin.envs.utils.create_actor import preprocess

        self.task, self.model, self.size, self.yaw = task, MODELS[model], float(size), float(yaw)
        self.model_id = int(model)
        self._closer: tuple[float, float] | None = None
        self._held = False
        self.scale = MODEL_SCALE * self.size
        d = Path(objects_dir(MICROWAVE)) / self.model.folder
        (x0, x1), (y0, y1), _ = self.model.outer
        # the root so that the body's footprint is centred on xy and its bottom on the table
        centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.0]) * self.scale
        rot = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
        origin = np.array([float(xy[0]), float(xy[1]), TABLE_Z + self.model.bottom * self.scale]) - rot @ centre
        # the URDF root is turned as RoboTwin turns it (quat_z(90 deg)) and by its fixed rpy; the frame's axes are
        # world axes turned by yaw
        root_q = quat_z(np.pi / 2 + self.yaw)
        scene, pose = preprocess(task, sapien.Pose([float(v) for v in origin], root_q))
        self._frame = np.eye(4)
        self._frame[:3, :3] = rot
        self._frame[:3, 3] = pose.p
        loader = scene.create_urdf_loader()
        loader.scale = self.scale
        loader.fix_root_link = True
        loader.load_multiple_collisions_from_file = True
        arts, _, _ = loader.parse(str(d / "mobility.urdf"))
        builder = arts[0]
        for lb in builder.link_builders:
            if lb.name == self.model.body:
                lb.collision_records = []
            if lb.name == self.model.door:
                lb.collision_groups = list(DOOR_GROUPS)
        builder.set_scene(scene)
        art = builder.build(fix_root_link=True)
        art.set_name(MICROWAVE)
        art.set_pose(pose)
        data = {"scale": self.scale, "extents": [x1 - x0, y1 - y0, 1.0], "contact_points": [],
                "functional_points": []}
        self.actor = ArticulationActor(art, data, mass=0.05)
        self.door_link.set_mass(float(door_mass))
        # the hollow body: five static slabs between the body's outside and its cavity (see the module's notes)
        sb = scene.create_actor_builder()
        sb.set_physx_body_type("static")
        (ox0, ox1), (oy0, oy1), (oz0, oz1) = self.model.outer
        (ix0, ix1), (iy0, iy1), (iz0, iz1) = self.model.inside
        slabs = (((ox0, ox1), (oy0, oy1), (oz0, iz0)),          # floor
                 ((ox0, ox1), (oy0, oy1), (iz1, oz1)),          # ceiling
                 ((ox0, ix0), (oy0, oy1), (iz0, iz1)),          # left wall
                 ((ix1, ox1), (oy0, oy1), (iz0, iz1)),          # right wall (the control panel's side)
                 ((ix0, ix1), (iy1, oy1), (iz0, iz1)))          # back wall
        for (a0, a1), (b0, b1), (c0, c1) in slabs:
            centre = np.array([a0 + a1, b0 + b1, c0 + c1]) / 2 * self.scale
            half = np.array([a1 - a0, b1 - b0, c1 - c0]) / 2 * self.scale
            sb.add_box_collision(sapien.Pose([float(v) for v in centre]), [float(v) for v in half])
        sb.collision_groups = list(BODY_GROUPS)
        self.body_static = sb.build(name=f"{MICROWAVE}_body")
        self.body_static.set_pose(sapien.Pose([float(v) for v in pose.p], quat_z(self.yaw)))
        j = self.joint
        j.set_friction(0.0)
        j.set_drive_properties(stiffness=0.0, damping=float(damping))
        # the handle in the door link's frame (taken with the door closed, as the constants are)
        self._handle_local = self._to_link(self.to_world(self.model.handle), self.model.door)
        self.set_door(door)
        self.contents: list = []

    @staticmethod
    def front_to_centre(model: int, size: float) -> float:
        """How far (m) behind the closed door's face the centre of the body's footprint is (what ``xy`` gives)."""
        m = MODELS[model]
        return float(((m.outer[1][0] + m.outer[1][1]) / 2 - m.door_y) * MODEL_SCALE * size)

    # -- parts and frames ---------------------------------------------------------------------------------
    @property
    def entity(self):
        return self.actor.actor

    def link(self, name: str):
        return self.actor.link_dict[name]

    @property
    def door_link(self):
        return self.link(self.model.door)

    @property
    def joint(self):
        return [j for j in self.entity.get_active_joints() if j.get_child_link().get_name() == self.model.door][0]

    @property
    def _qi(self) -> int:
        return [j.get_child_link().get_name() for j in self.entity.get_active_joints()].index(self.model.door)

    def to_world(self, p_frame) -> np.ndarray:
        """A frame point (model units) in world coordinates."""
        p = np.asarray(p_frame, float) * self.scale
        return self._frame[:3, :3] @ p + self._frame[:3, 3]

    def _to_link(self, p_world, link: str) -> np.ndarray:
        m = self.link(link).entity.get_pose().to_transformation_matrix()
        return np.linalg.inv(m)[:3, :3] @ np.asarray(p_world, float) + np.linalg.inv(m)[:3, 3]

    def _from_link(self, p_link, link: str) -> np.ndarray:
        m = self.link(link).entity.get_pose().to_transformation_matrix()
        return m[:3, :3] @ np.asarray(p_link, float) + m[:3, 3]

    def entity_ids(self) -> list[int]:
        return [int(lk.entity.per_scene_id) for lk in self.entity.get_links()]

    def door_entity_ids(self) -> list[int]:
        return [int(self.door_link.entity.per_scene_id)]

    # -- the door --------------------------------------------------------------------------------------------
    def door(self) -> float:
        """The door's angle (rad): 0 closed, pi/2 wide open."""
        return float(self.entity.get_qpos()[self._qi])

    def max_door(self) -> float:
        return float(self.entity.get_qlimits()[self._qi][1])

    def set_door(self, q: float) -> None:
        qpos = np.asarray(self.entity.get_qpos(), float).copy()
        qpos[self._qi] = float(np.clip(q, 0.0, self.max_door()))
        self.entity.set_qpos(qpos)
        self.entity.set_qvel(np.zeros_like(qpos))
        if self._held:
            self.joint.set_drive_target(float(qpos[self._qi]))

    def is_closed(self, tol: float = CLOSED_RAD) -> bool:
        return bool(self.door() < tol)

    def open_fraction(self) -> float:
        return self.door() / self.max_door()

    def self_closing(self, stiffness: float = 0.15, damping: float = 0.075) -> None:
        """A spring pulls the door shut (N m / rad on the hinge): it swings closed when let go."""
        self._closer, self._held = (float(stiffness), float(damping)), False
        self.joint.set_drive_properties(stiffness=float(stiffness), damping=float(damping), force_limit=50.0)
        self.joint.set_drive_target(0.0)

    def hold(self, q: float, stiffness: float = 50.0, damping: float = 5.0) -> None:
        """A stiff drive keeps the door at ``q`` (a door that stays open where it is put)."""
        self._closer, self._held = None, True
        self.set_door(q)
        self.joint.set_drive_properties(stiffness=float(stiffness), damping=float(damping), force_limit=200.0)
        self.joint.set_drive_target(float(q))

    def hinge(self) -> np.ndarray:
        return np.asarray(self.joint.get_global_pose().p, float)

    def handle_point(self, dz: float = 0.0) -> np.ndarray:
        """World point on the handle bar (its middle; ``dz`` up along it), wherever the door is."""
        return self._from_link(self._handle_local, self.model.door) + [0.0, 0.0, float(dz)]

    def handle_at(self, q: float, dz: float = 0.0) -> np.ndarray:
        """Where the handle's middle is with the door at ``q`` (rad)."""
        h, c = self.handle_point(dz), self.hinge()
        a = -(q - self.door())        # the door turns about -z
        r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        out = h.copy()
        out[:2] = c[:2] + r @ (h[:2] - c[:2])
        return out

    def grasp_yaw_deg(self, q: float | None = None) -> float:
        """The ``goto`` yaw (deg) of a level grasp pointing into the door's face at door angle ``q``."""
        return float(-np.degrees(self.door() if q is None else q) + np.degrees(self.yaw))

    def door_radius(self) -> float:
        return float(np.hypot(*(self.handle_point()[:2] - self.hinge()[:2])))

    def swing_path(self, q_to: float, step_deg: float = 10.0, dz: float = 0.0) -> list[dict]:
        """Waypoints of the handle from the door's angle now to ``q_to``: [{"xyz", "yaw", "q"}]."""
        q0 = self.door()
        n = max(1, int(np.ceil(abs(np.degrees(q_to - q0)) / step_deg)))
        return [{"xyz": [float(v) for v in self.handle_at(q, dz)], "yaw": self.grasp_yaw_deg(q), "q": float(q)}
                for q in np.linspace(q0, q_to, n + 1)[1:]]

    # -- the inside -------------------------------------------------------------------------------------------
    def inside_box(self, margin: float = 0.0) -> dict:
        """World box of the cavity (axis-aligned; for yaw 0): {"min", "max", "center"}; ``margin`` shrinks it on
        every side but the floor."""
        (a0, a1), (b0, b1), (c0, c1) = self.model.inside
        corners = np.array([self.to_world([x, y, z]) for x in (a0, a1) for y in (b0, b1) for z in (c0, c1)])
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        lo[:2] += margin
        hi -= margin
        return {"min": [float(v) for v in lo], "max": [float(v) for v in hi],
                "center": [float(v) for v in (lo + hi) / 2]}

    def floor_z(self) -> float:
        return self.inside_box()["min"][2]

    def front_y(self) -> float:
        """World y of the closed door's outer face (yaw 0)."""
        return float(self.to_world([0.0, self.model.door_y, 0.0])[1])

    def body_box(self) -> dict:
        (a0, a1), (b0, b1), (c0, c1) = self.model.outer
        corners = np.array([self.to_world([x, y, z]) for x in (a0, a1) for y in (self.model.door_y, b1) for z in (c0, c1)])
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        return {"min": [float(v) for v in lo], "max": [float(v) for v in hi]}

    def footprint(self, swing: bool = True) -> list[float]:
        """[x_min, y_min, x_max, y_max] of the body, and of the door's swing towards the robot."""
        b = self.body_box()
        x0, y0, x1, y1 = b["min"][0], b["min"][1], b["max"][0], b["max"][1]
        if swing:
            c, r = self.hinge(), self.door_radius() + 0.04
            x0, y0, x1 = min(x0, c[0] - 0.05), min(y0, c[1] - r), max(x1, c[0] + r)
        return [float(x0), float(y0), float(x1), float(y1)]

    def contains(self, xyz, margin: float = 0.0) -> bool:
        b = self.inside_box()
        p = np.asarray(xyz, float)
        return bool(all(b["min"][k] - margin <= p[k] <= b["max"][k] + margin for k in range(3)))

    def put(self, slot: int, modelname: str, model_id: int, *, at=(0.5, 0.5), yaw: float = 0.0, scale=None,
            gap: float = 0.002):
        """Create the model standing upright (RoboTwin's upright pose, turned ``yaw``) on the cavity floor, its
        footprint centred at ``at`` (fractions of the inside's x and y), ``gap`` above the floor."""
        from robotwin.envs.utils import create_actor

        from ._scene import create_scaled

        b = self.inside_box()
        q = quat_mul(quat_z(float(yaw)), UPRIGHT)
        pose = sapien.Pose([b["center"][0], b["center"][1], b["min"][2] + 0.05], q)
        if scale is None:
            actor = create_actor(self.task, pose=pose, modelname=modelname, convex=True, model_id=model_id)
        else:
            actor = create_scaled(self.task, pose, modelname, model_id, scale)
        xy = [b["min"][0] + at[0] * (b["max"][0] - b["min"][0]), b["min"][1] + at[1] * (b["max"][1] - b["min"][1])]
        settle_on(self.task, actor, xy, b["min"][2] + gap)
        self.contents.append(actor)
        return actor

    # -- the Hider interface ------------------------------------------------------------------------------------
    def slots(self) -> list[Slot]:
        b = self.inside_box()
        size = np.asarray(b["max"]) - np.asarray(b["min"])
        return [Slot(name="microwave", region={"min": b["min"], "max": b["max"]}, reveal="swing",
                     capacity_m=(float(size[0]), float(size[1]), float(size[2])), meta={"model": self.model_id})]

    def hidden(self, slot: int = 0) -> bool:
        return self.is_closed()

    def revealed(self, slot: int = 0) -> bool:
        return bool(self.door() >= REVEALED_RAD)

    def reveal_info(self, slot: int = 0) -> dict:
        """A swing: grasp the handle level (pitch 0) pointing into the door, fingers closing across the bar
        (roll 0), then follow ``path`` (the handle's arc, its yaw turning with the door)."""
        return {"grasp": [float(v) for v in self.handle_point()], "pitch": 0.0, "yaw": self.grasp_yaw_deg(),
                "roll": 0.0, "hinge": [float(v) for v in self.hinge()], "radius": self.door_radius(),
                "q": self.door(), "q_max": self.max_door(), "path": self.swing_path(np.radians(80.0)),
                "handle_half": self.model.handle_half * self.scale}

    def oracle_info(self) -> dict:
        return {"model": self.model_id, "door": self.door(), "door_deg": float(np.degrees(self.door())),
                "closed": self.is_closed(), "inside": self.inside_box(), "front_y": self.front_y(),
                "body": self.body_box(), "reveal": self.reveal_info()}


def settle_on(task, actor, xy, floor_z: float) -> None:
    """Move a just-built actor so its collision footprint is centred on ``xy`` and its lowest point is at
    ``floor_z`` (world)."""
    entity = getattr(actor, "actor", actor)
    v = task.world_vertices(actor)
    lo, hi = v.min(axis=0), v.max(axis=0)
    pose = entity.get_pose()
    p = np.asarray(pose.p, float) + [xy[0] - (lo[0] + hi[0]) / 2, xy[1] - (lo[1] + hi[1]) / 2, floor_z - lo[2]]
    entity.set_pose(sapien.Pose([float(c) for c in p], list(pose.q)))


# -- GraspSlip: the Offsets plugin of the P3 tasks (design §5.1) --------------------------------------------------
#: link6 of each arm; the grasp point (between the finger pads) lies GRASP_REACH along its x axis, the fingers close
#: along its y axis (HexaShell's RoboTwin rig)
HAND_LINKS = {"left": "fl_link6", "right": "fr_link6"}
GRASP_REACH = 0.143
#: the rail the fingers slide on lies this far along link6's x axis (the finger joints' origin)
RAIL_REACH = 0.0846


class GraspSlip:
    """Offsets plugin (design §5.1: GraspSlip, InHandYaw). A held object gives way in the fingers, once per grasp,
    when the hand first lifts it (``trigger="lift"``) or turns it (``"turn"``) clear of where it rested: what the
    hand holds is then not where the grasp put it, and only a look at the hand shows by how much.

    Three ways, any mix: ``turn_deg``, a turn about a line through the grasp point parallel to the fingers' closing
    axis (the one turn two flat pads allow without the object sliding across them); ``yaw_deg``, a twist about the
    vertical through ``yaw_about()`` (a round body's axis: its section between the pads stays the same, the pads
    slide round it); ``drop``, a slide along the pads (straight down, less any part along the closing axis); ``back``,
    a slide along the pads towards the palm (cut to stay 3 mm off the finger rail). None pushes the object into a
    finger. The amounts are drawn once per episode (the turns' signs too); the slide is
    cut so the grasp point stays 1 cm inside the object. It applies to whichever arm holds the object, whatever the
    agent does, over ``seconds``; it waits until the object, slipped, would clear the table. After the object is
    let go it re-arms (a new grasp slips the same way).
    """

    def __init__(self, task, actor, *, turn_deg=(0.0, 0.0), drop=(0.0, 0.0), back=(0.0, 0.0), yaw_deg=(0.0, 0.0),
                 yaw_about=None, yaw_sign: float | None = None, trigger: str = "lift", lift: float = 0.02,
                 turn_from_rest_deg: float = 40.0, seconds: float = 0.3):
        if trigger not in ("lift", "turn"):
            raise ValueError("trigger must be 'lift' or 'turn'")
        self.task, self.actor = task, actor
        self.entity = getattr(actor, "actor", actor)
        self.body = self.entity.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        local = task.local_vertices(actor)
        self.lo, self.hi = local.min(axis=0), local.max(axis=0)
        self.turn = float(np.radians(np.random.uniform(*turn_deg))) * (1.0 if np.random.rand() < 0.5 else -1.0)
        self.drop = float(np.random.uniform(*drop))
        # drawn only when asked for, so tasks without it keep their episodes' draws
        self.back = float(np.random.uniform(*back)) if back[1] > 0.0 else 0.0
        self.yaw = float(np.radians(np.random.uniform(*yaw_deg))) * (1.0 if np.random.rand() < 0.5 else -1.0)
        if yaw_sign is not None:                 # a set direction (counter-clockwise from above: +1); same draws
            self.yaw = abs(self.yaw) * float(np.sign(yaw_sign))
        self.yaw_about = yaw_about
        self.trigger, self.lift, self.turn_from_rest = trigger, float(lift), float(np.radians(turn_from_rest_deg))
        self.seconds = float(seconds)
        self.count = 0
        self._links = None
        self._active = None          # (arm, in-hand pose at the start, hand-frame turn axis point, slide, t)
        self._free_s = 0.0
        self._rest()

    # -- state ------------------------------------------------------------------------------------------------
    def _rest(self) -> None:
        self.rest = self.task.pose_of(self.actor)
        self.rest_low = float(self.task.world_vertices(self.actor)[:, 2].min())
        self.armed = True

    def _hand(self, arm: str) -> np.ndarray:
        if self._links is None:
            robot = self.task.robot
            self._links = {}
            for a, name in HAND_LINKS.items():
                entity = robot.left_entity if a == "left" else robot.right_entity
                self._links[a] = next(link for link in entity.get_links() if link.get_name() == name)
        return self._links[arm].entity_pose.to_transformation_matrix()

    def holder(self):
        """(arm, hand pose) of the closed gripper whose grasp point is in the object, else (None, None)."""
        m = self.task.pose_of(self.actor)
        robot = self.task.robot
        for arm in ("left", "right"):
            if (robot.get_left_gripper_val() if arm == "left" else robot.get_right_gripper_val()) > 0.9:
                continue
            h = self._hand(arm)
            g = h[:3, 3] + GRASP_REACH * h[:3, 0]
            gl = m[:3, :3].T @ (g - m[:3, 3])
            if np.all(gl >= self.lo - 0.012) and np.all(gl <= self.hi + 0.012):
                return arm, h
        return None, None

    def _triggered(self) -> bool:
        if self.trigger == "lift":
            return float(self.task.world_vertices(self.actor)[:, 2].min()) > self.rest_low + self.lift
        r = self.task.pose_of(self.actor)[:3, :3] @ self.rest[:3, :3].T
        return float(np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0))) > self.turn_from_rest

    # -- the slip -----------------------------------------------------------------------------------------------
    @staticmethod
    def _about(axis, angle: float, point) -> np.ndarray:
        """4x4 turn by ``angle`` about the line through ``point`` along unit ``axis``."""
        a = np.asarray(axis, float)
        k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
        r = np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)
        d = np.eye(4)
        d[:3, :3] = r
        d[:3, 3] = point - r @ point
        return d

    def _delta(self, c, f: float, slide, up_h, q_h) -> np.ndarray:
        """Hand-frame motion at fraction ``f``: the slide, then the turn about the hand's y axis through ``c`` (the
        pads), then the twist about the vertical ``up_h`` through ``q_h``."""
        move = np.eye(4)
        move[:3, 3] = slide * f
        return self._about(up_h, self.yaw * f, q_h) @ self._about([0.0, 1.0, 0.0], self.turn * f, c) @ move

    def _start(self, arm: str, h: np.ndarray) -> bool:
        m = self.task.pose_of(self.actor)
        inhand = np.linalg.inv(h) @ m
        c = np.array([GRASP_REACH, 0.0, 0.0])
        n = h[:3, 1]
        down = np.array([0.0, 0.0, -1.0]) - n * float(-n[2])
        slide_w = down / max(np.linalg.norm(down), 1e-9)
        # cut the slide so the grasp point stays 1 cm inside the object (it moves up the object as the object slides)
        s_obj = m[:3, :3].T @ slide_w
        g_obj = inhand[:3, :3].T @ (c - inhand[:3, 3])
        drop = self.drop
        for k in range(3):
            if s_obj[k] > 1e-6:
                drop = min(drop, max(0.0, (g_obj[k] - (self.lo[k] + 0.01)) / s_obj[k]))
            elif s_obj[k] < -1e-6:
                drop = min(drop, max(0.0, (g_obj[k] - (self.hi[k] - 0.01)) / s_obj[k]))
        slide = h[:3, :3].T @ slide_w * drop
        if self.back > 0.0:
            # towards the palm, until the object's part between the fingers is 3 mm off the rail the fingers ride on
            v = self.task.local_vertices(self.actor) @ inhand[:3, :3].T + inhand[:3, 3]
            near = v[(np.abs(v[:, 1]) < 0.05) & (np.abs(v[:, 2]) < 0.035)]
            room = float(near[:, 0].min()) - (RAIL_REACH + 0.003) if len(near) else 0.0
            slide = slide + np.array([-min(self.back, max(room, 0.0)), 0.0, 0.0])
        up_h = h[:3, :3].T @ np.array([0.0, 0.0, 1.0])
        q_w = np.asarray(self.yaw_about(), float) if self.yaw_about is not None else h[:3, 3] + GRASP_REACH * h[:3, 0]
        q_h = h[:3, :3].T @ (q_w - h[:3, 3])
        # room: slipped, the object must clear the table
        end = h @ self._delta(c, 1.0, slide, up_h, q_h) @ inhand
        low = float((self.task.local_vertices(self.actor) @ end[:3, :3].T + end[:3, 3])[:, 2].min())
        if low < TABLE_Z + self.task.table_z_bias + 0.006:
            return False
        self._active = (arm, inhand, c, slide, up_h, q_h, 0.0)
        return True

    def on_step(self, dt: float) -> None:
        if self._active is not None:
            arm, inhand, c, slide, up_h, q_h, t = self._active
            t = min(t + dt, self.seconds)
            f = t / self.seconds
            h = self._hand(arm)
            pose = h @ self._delta(c, f, slide, up_h, q_h) @ inhand
            self.entity.set_pose(sapien.Pose(pose[:3, 3].tolist(), _quat(pose[:3, :3])))
            self.body.set_linear_velocity([0.0, 0.0, 0.0])
            self.body.set_angular_velocity([0.0, 0.0, 0.0])
            self._active = None if t >= self.seconds else (arm, inhand, c, slide, up_h, q_h, t)
            if self._active is None:
                self.count += 1
                self.armed = False
            return
        arm, h = self.holder()
        if arm is None:
            self._free_s += dt
            if not self.armed and self._free_s > 0.5:
                self._rest()
            return
        self._free_s = 0.0
        if self.armed and self._triggered():
            self._start(arm, h)


def _quat(r: np.ndarray) -> list[float]:
    """w, x, y, z of a rotation matrix."""
    from transforms3d.quaternions import mat2quat

    return [float(v) for v in mat2quat(r)]
