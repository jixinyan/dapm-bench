"""P4 re-perceive after acting, outcome verification (T35): stand a bottle upright on a coaster. Letting go may not
end well: the first time the bottle is released over the coaster it may topple (and roll away), and only a look
after letting go tells whether it still stands.

Scene: one of RoboTwin's slim 001 bottles at its own size, standing on one side of the table, and RoboTwin's 019
coaster in the middle (smaller in hard). :class:`LandingTopple`: at the first release over the coaster, with
probability ``TOPPLE_P`` (drawn when the episode is built, so a seed's outcome is fixed), one horizontal impulse in a
random direction pushes the bottle's upper part: it tips over and, with the spin a push off its axis gives it, may
roll. Hard: the push is stronger, so the bottle may end up away from where the cameras looked at the start. The
wrong outcome is the bottle lying on the coaster.
"""

from __future__ import annotations

import numpy as np
import sapien
from robotwin.envs._base_task import Base_Task

from . import V1
from ._detail import keep_clear, make_scaled, raw_extents
from ._scene import create_scaled, model_size
from .base import TABLE_Z, UPRIGHT, BenchTask

BOTTLE = "001_bottle"
#: slim bottles (6-7.8 cm wide), made 19-21 cm tall (a half-litre bottle; their own 21-26 cm would tip over beyond
#: the arms' reach, docs/reach_map.md) and at most 6.8 cm wide (the 8.9 cm gripper then has room to close across a
#: lying one from above)
BOTTLE_IDS = (3, 4, 10, 13, 22)
BOTTLE_H = (0.19, 0.21)
BOTTLE_MAX_W = 0.068
#: kg: a part-filled plastic bottle (RoboTwin's density would make it about 1 kg)
BOTTLE_MASS = 0.3
#: 1/s: the rolling resistance of a part-filled bottle lying on its side (the liquid's drag; PhysX has no rolling
#: friction, so a round convex hull would roll on and on), as angular damping while it lies; PhysX's default else
LYING_DAMPING = 6.0
DEFAULT_DAMPING = 0.05
LYING_TILT_DEG = 60.0
COASTER = "019_coaster"
#: the coaster's own model_data scale (14.9 cm across, 8 mm thick); per tier, the fraction of its width kept
COASTER_SCALE = 0.055
COASTER_WIDTH = {"easy": 1.0, "hard": 0.75}
#: the bottle counts as upright within this tilt from vertical
MAX_TILT_DEG = 10.0
#: the chance that the first release over the coaster ends in a topple
TOPPLE_P = 0.85
#: the push (N s; these bottles, 0.3 kg, tip from about 0.05-0.07 N s) and where on the bottle it acts: a fraction
#: of its height up, and beside its axis by a fraction of its radius, either side (the spin that rolls it once it
#: lies). Hard: a stronger push, always off the axis, so the bottle rolls further, at times out of the start views
IMPULSE_NS = {"easy": (0.08, 0.095), "hard": (0.10, 0.125)}
PUSH_AT = (0.75, 0.9)
PUSH_OFF_AXIS = {"easy": (0.0, 0.4), "hard": (0.2, 0.6)}
#: a release counts as "over the coaster" when the bottle's base centre is this far beyond the coaster's rim at
#: most (more than any bottle that "stands on the coaster" can be)
OVER_MARGIN_M = 0.02
#: "above the table": the bottle's lowest point this high above the table top (lifted, or standing on the coaster)
LIFTED_M = 0.004
#: let go means the hand also backed away: both grasp points this far beyond the bottle's surface (fingers open
#: round the bottle would catch its fall towards the palm, and a hand left there would stand in for the grasp)
HAND_CLEAR_M = 0.10
#: where things are (world x, y): the coaster in the middle across, nearer the robot than the table's middle (the
#: arms reach down to the table only up to y ~ 0.05-0.1, docs/reach_map.md, and the bottle may fall either way; the
#: table's near edge is at y = -0.35), the bottle on one side
COASTER_XY = ((-0.06, 0.06), (-0.11, -0.09))
#: the bottle stands beside the coaster and a little further out, where an arm can still grasp it level round its body
#: (nearer the robot the arm's base leaves no room to come in level)
BOTTLE_X = (0.17, 0.24)
BOTTLE_Y = (-0.06, 0.04)
#: the room kept free of dressing round the coaster, where a toppled bottle lands and rolls
TOPPLE_ROOM_M = 0.30


def _body(actor):
    return actor.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)


def set_mass(actor, mass: float) -> None:
    """Give a dynamic actor ``mass`` and the inertia that goes with it. The builder computed the inertia for SAPIEN's
    default density (1000 kg/m^3) and the mass was then set apart from it, so the inertia is scaled from that
    density's mass (the collision hull's volume times 1000) to ``mass``; the principal axes stay."""
    from scipy.spatial import ConvexHull

    body = _body(actor)
    volume = float(ConvexHull(BenchTask.local_vertices(actor)).volume)
    inertia = np.asarray(body.get_inertia(), float) * float(mass) / (1000.0 * volume)
    body.set_mass(float(mass))
    body.set_inertia(inertia.astype(np.float32))


class LandingTopple:
    """Outcome plugin (design §5.1), landing topple: the first release of the bottle over the coaster may end with
    it tipping over. "Released over the coaster": the bottle was held (a gripper touched it while it was above the
    table: lifted, or standing on the coaster), then both grippers are open, nothing of either gripper touches it,
    both hands are clear of it (``HAND_CLEAR_M``), and its base centre is over the coaster. At that moment, if the
    episode drew ``fires``, one horizontal impulse
    ``impulse_ns`` in direction ``direction_deg`` acts on the bottle's upper part (``at`` of its height, ``off`` of
    its radius beside its axis); the physics does the rest. It happens once per episode, whatever comes after.

    Call :meth:`step` from the task's ``on_step``; ``released_at`` and ``toppled_at`` say when."""

    #: physics steps between contact readings (0.02 s at 250 Hz)
    EVERY = 5

    def __init__(self, task, actor, fires: bool, direction_deg: float, impulse_ns: float, at: float, off: float):
        self.task, self.actor = task, actor
        self.fires, self.direction_deg, self.impulse_ns = bool(fires), float(direction_deg), float(impulse_ns)
        self.at, self.off = float(at), float(off)
        self.held = False                    # held since the last release
        self.ever_held = False
        self.released_at: float | None = None
        self.toppled_at: float | None = None
        self._steps = 0

    def step(self, sim_time: float, dt: float) -> None:
        if self.released_at is not None:
            return
        self._steps += 1
        if self._steps % self.EVERY:
            return
        task = self.task
        touching = task.gripper_touches(self.actor)
        if touching:
            if task.bottom_z(self.actor) > task.floor_z() + LIFTED_M:
                self.held = self.ever_held = True
            return
        if not (self.held and task.grippers_open() and task.hands_clear()):
            return
        if not task.over_coaster(OVER_MARGIN_M):
            self.held = False                # let go elsewhere: the next release over the coaster is the first
            return
        self.released_at = sim_time
        if self.fires:
            self.push()
            self.toppled_at = sim_time
            task.note_change("toppled", at=[round(v, 3) for v in task.xyz(self.actor)])

    def push(self) -> None:
        """The impulse: horizontal, in the drawn direction, at the drawn point of the bottle's upper part."""
        task = self.task
        a = np.radians(self.direction_deg)
        d = np.array([np.cos(a), np.sin(a), 0.0])
        side = np.array([-d[1], d[0], 0.0])
        m = task.pose_of(self.actor)
        up = m[:3, :3] @ task._up_local[id(self.actor)]
        base = m[:3, 3]
        point = base + up * self.at * task.bottle_h + side * self.off * task.bottle_r - d * task.bottle_r
        body = _body(self.actor)
        body.wake_up()
        body.add_force_at_point((d * self.impulse_ns).astype(np.float32), point.astype(np.float32), "impulse")


class place_check(BenchTask, Base_Task):
    name = "place_check"
    capability = V1["place_check"]
    passive_check = False
    goal = "upright(bottle) ∧ on(bottle, coaster) ∧ released"

    def load_actors(self):
        tier = self.bench_tier
        # the coaster, in the middle of the table
        cx, cy = (float(np.random.uniform(*r)) for r in COASTER_XY)
        s = COASTER_SCALE * COASTER_WIDTH[tier]
        self.coaster = create_scaled(self, sapien.Pose([cx, cy, TABLE_Z], UPRIGHT), COASTER, 0, (s, COASTER_SCALE, s),
                                     body="static")
        v = self.local_vertices(self.coaster)            # its collision disc (narrower than its model_data says)
        self.coaster_r = 0.25 * float(np.ptp(v[:, 0]) + np.ptp(v[:, 2]))
        # the bottle, standing on one side
        side = float(np.random.choice([-1.0, 1.0]))
        bx, by = side * float(np.random.uniform(*BOTTLE_X)), float(np.random.uniform(*BOTTLE_Y))
        self.bottle_id = mid = int(np.random.choice(BOTTLE_IDS))
        self.bottle_h = float(np.random.uniform(*BOTTLE_H))
        raw = raw_extents(BOTTLE, mid)[0]
        own = model_size(BOTTLE, mid) / raw                      # its model_data scale, per axis
        width = float(max(raw[0] * own[0], raw[2] * own[2]))
        k = min(1.0, BOTTLE_MAX_W / width)
        scale = (float(own[0]) * k, self.bottle_h / float(raw[1]), float(own[2]) * k)
        self.bottle_r = 0.5 * width * k
        self.bottle = make_scaled(self, BOTTLE, mid, scale, (bx, by), yaw=float(np.random.uniform(-np.pi, np.pi)))
        set_mass(self.bottle, BOTTLE_MASS)
        self.remember_up(self.bottle)
        # the hidden outcome of the first release over the coaster
        fires = bool(np.random.random() < TOPPLE_P)
        self.topple = LandingTopple(self, self.bottle, fires, direction_deg=float(np.random.uniform(-180.0, 180.0)),
                                    impulse_ns=float(np.random.uniform(*IMPULSE_NS[tier])),
                                    at=float(np.random.uniform(*PUSH_AT)),
                                    off=float(np.random.choice([-1.0, 1.0]) * np.random.uniform(*PUSH_OFF_AXIS[tier])))
        # no dressing where the bottle stands, round the coaster where it lands, or on the way between
        self.prohibit(self.coaster, padding=0.03)
        self.prohibit(self.bottle, padding=0.04)
        room = TOPPLE_ROOM_M
        keep_clear(self, cx - room, cy - room, cx + room, cy + room)
        keep_clear(self, min(bx, cx) - 0.08, min(by, cy) - 0.12, max(bx, cx) + 0.08, max(by, cy) + 0.06)
        self._gripper_names = None
        self._steps, self._lying = 0, False

    def task_instruction(self) -> str:
        return "Stand the bottle upright on the coaster."

    # -- the predicates of the goal ------------------------------------------------------------------------
    def floor_z(self) -> float:
        """The table top under the coaster (world z)."""
        return float(self.box(self.coaster)["min"][2])

    def bottom_z(self, actor) -> float:
        return float(self.world_vertices(actor)[:, 2].min())

    def base_xy(self) -> np.ndarray:
        """The centre of the bottle's base (its origin is there)."""
        return np.asarray(self.bottle.get_pose().p[:2], float)

    def over_coaster(self, margin: float = 0.0) -> bool:
        c = np.asarray(self.coaster.get_pose().p[:2], float)
        return bool(np.hypot(*(self.base_xy() - c)) < self.coaster_r + margin)

    def upright(self) -> bool:
        return self.tilt_deg(self.bottle) <= MAX_TILT_DEG

    def on_coaster(self) -> bool:
        """The bottle's base centre over the coaster, its bottom resting on the coaster's top."""
        top = float(self.box(self.coaster)["max"][2])
        return self.over_coaster() and -0.006 < self.bottom_z(self.bottle) - top < 0.015

    def gripper_touches(self, actor) -> bool:
        """Some part of a gripper (its base or a finger) touches ``actor`` now (closer than 1 mm)."""
        if self._gripper_names is None:
            robot = self.robot
            self._gripper_names = (set(robot.left_fix_gripper_name) | set(robot.right_fix_gripper_name)
                                   | {g[0].child_link.get_name() for g in (*robot.left_gripper, *robot.right_gripper)})
        target = getattr(actor, "actor", actor).per_scene_id
        for contact in self.scene.get_contacts():
            a, b = contact.bodies[0].entity, contact.bodies[1].entity
            if target not in (a.per_scene_id, b.per_scene_id):
                continue
            other = b if a.per_scene_id == target else a
            if other.name in self._gripper_names and any(p.separation < 1e-3 for p in contact.points):
                return True
        return False

    def hands_clear(self) -> bool:
        """Both arms' grasp points are ``HAND_CLEAR_M`` beyond the bottle's surface (measured from its axis)."""
        m = self.pose_of(self.bottle)
        up, base = m[:3, :3] @ self._up_local[id(self.bottle)], m[:3, 3]
        for arm in ("left", "right"):
            p = np.asarray(getattr(self.robot, f"get_{arm}_tcp_pose")()[:3], float)
            t = float(np.clip((p - base) @ up, 0.0, self.bottle_h))
            if np.linalg.norm(p - (base + up * t)) < self.bottle_r + HAND_CLEAR_M:
                return False
        return True

    def released(self) -> bool:
        """Let go: both grippers open, nothing of them touching the bottle, both hands backed away from it."""
        return self.grippers_open() and not self.gripper_touches(self.bottle) and self.hands_clear()

    def check_success(self) -> bool:
        return bool(self.upright() and self.on_coaster() and self.released())

    # -- the outcome plugin, and the bottle's rolling resistance -------------------------------------------------
    def on_step(self, sim_time: float, dt: float) -> None:
        self.topple.step(sim_time, dt)
        self._steps += 1
        if self._steps % LandingTopple.EVERY == 0:
            lying = self.tilt_deg(self.bottle) > LYING_TILT_DEG
            if lying != self._lying:
                self._lying = lying
                _body(self.bottle).set_angular_damping(LYING_DAMPING if lying else DEFAULT_DAMPING)

    # -- what the evaluator traces ----------------------------------------------------------------------------
    def stages(self) -> dict[str, bool]:
        return {"grasped": self.topple.ever_held, "placed": self.topple.released_at is not None,
                "standing": self.upright() and self.on_coaster()}

    def key_entity_ids(self) -> list[int]:
        return self.entity_ids(self.bottle)

    def key_positions(self) -> dict[str, list[float]]:
        return {"bottle": self.xyz(self.bottle)}

    def oracle_info(self) -> dict:
        up = self.pose_of(self.bottle)[:3, :3] @ self._up_local[id(self.bottle)]
        return {"bottle": self.box(self.bottle), "bottle_xyz": self.xyz(self.bottle),
                "bottle_up": [float(v) for v in up], "tilt_deg": self.tilt_deg(self.bottle),
                "bottle_h": self.bottle_h, "bottle_r": self.bottle_r, "coaster": self.box(self.coaster),
                "coaster_r": self.coaster_r, "max_tilt_deg": MAX_TILT_DEG}
