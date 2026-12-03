"""P3 perceive while acting (F3.3 monitor progress, T30): put the marker into the open drawer and close the drawer.

RoboTwin's 036_cabinet at 0.7 of its size (:class:`._cabinet.CabinetTask`; drawers 13.8 cm square inside, walls
7 cm high, the drawer above 2.7 cm over them) stands on one side of the table with its middle drawer pulled out to
its stop, empty. (No arm reaches into a drawer straight down; into the middle one an arm reaches at pitch 75.) A
marker (RoboTwin's 058, 3 cm thick, shortened along its axis to 14.5-15 cm) lies on the table in front of the
table's middle, in the head camera's view. It is longer than the drawer is wide and deep, so it lies flat in the
drawer only along a diagonal (within 9-11 deg of it, its middle within 6-7 mm of the drawer's); any other way it rests
on the walls or leans from the floor against or over one, sticking up above the walls, and a drawer pushed shut on it
jams or traps it short of the closed limit.

What decides the outcome happens during the action: the random slide on drop (design 7.3, T30). The first time the
marker is let go over the open drawer (a gripper's two fingers stop pinching it there), it slides: turned about the
vertical through its middle by 25-45 deg (hard: 35-55 deg), either way, and moved 2-3.5 cm (hard: 2.5-4 cm) along its
length, either way, both drawn per episode. Turned off the diagonal it does not fit, so it comes to rest across the
walls, sticking up. This is a TASK-LOCAL PERTURBATION, a seeded kick, not a modelled physical cause: once the fingers
are clear of the marker (more than 10 cm away), or the drawer starts to move, the task puts the marker at the slid
pose just above the walls' (and front panel's) top and lets it fall onto them. (It waits for the fingers: put there
while open fingers still stand around it, the fingers turned it back onto the diagonal in a blind run.) It happens
once: a marker let go on the table does not use it up, and a marker taken again and let go in the drawer a second time
stays where it is put. Only a look at the drawer after letting go shows the marker sticking up (and where it lies,
for taking it again); a drawer pushed shut without looking jams or traps it.
"""

from __future__ import annotations

import numpy as np
import sapien
from robotwin.envs._base_task import Base_Task

from . import V1
from ._cabinet import CabinetTask, settle_on
from ._scene import create_scaled, model_size_raw, set_friction
from .base import TABLE_Z, BenchTask, quat_mul, quat_z

PEN = "058_markpen"
#: the 2.9-3 cm thick markers (id 2 is 3.8 cm thick; ids 4 and 5, 2.4 cm, squeeze out of a top grasp: pen_into_cup)
PEN_IDS = (0, 1, 3)
#: the model_data scale of the markers (their raw meshes are 10 times their size)
PEN_SCALE = 0.1
#: the marker's centre on the table (x towards the cabinet's side, y): in front of the table's middle, all of it in the
#: head camera's view (its picture ends at y ~ -0.247 on the table) and in front of the open drawer (it comes out to
#: y ~ -0.14), on the far side of the middle and clear of the drawer's width (|x| from 0.07): a gripper taking the
#: marker (its palm is 17 cm wide along the fingers' closing) does not touch the drawer. Its axis within ITEM_TURN
#: deg of across the table. (An arm swinging across the table to the far side would hit the open drawer.)
ITEM_X, ITEM_Y, ITEM_TURN = (-0.07, -0.01), (-0.21, -0.185), 30.0
#: how far (m) any of the marker may be beyond the drawer's walls across (contact) and above their top: lying flat it
#: is 4 cm below their top, while propped up across the drawer it stands above it (wedged along the pull by a closing
#: drawer, ~5 mm)
INSIDE_MARGIN_M, TOP_MARGIN_M = 0.005, 0.0


class close_with_item(CabinetTask, BenchTask, Base_Task):
    name = "close_with_item"
    capability = V1["close_with_item"]
    goal = "inside(item, drawer) ∧ closed(drawer) ∧ released"
    passive_check = False
    #: the slide on drop, per tier: the turn (deg, either way) and the move along the marker's length (m, either way)
    SLIDE_TURN_DEG = {"easy": (25.0, 45.0), "hard": (35.0, 55.0)}
    SLIDE_SHIFT_M = {"easy": (0.02, 0.035), "hard": (0.025, 0.04)}
    #: the marker's length (m) per tier: the drawer is 13.8 cm inside, so it lies flat only along a diagonal, within
    #: +-11 deg and 7 mm (easy) or +-9.5 deg and 6 mm (hard) of the drawer's middle diagonal; leaning from the floor
    #: over a wall it stands 0.8-1.1 cm higher than the drawer above lets pass
    ITEM_LEN = {"easy": (0.145, 0.147), "hard": (0.148, 0.150)}
    #: the drawer that is open (1 = the middle one), per tier
    DRAWERS = {"easy": (1,), "hard": (1,)}
    #: the cabinet a little further out and back than CabinetTask's, leaving the front of the table's middle to the
    #: marker (an arm still reaches the open drawer's middle at pitch 75, and both its diagonals)
    CABINET_X, CABINET_Y = (0.15, 0.17), (0.09, 0.10)

    def load_actors(self):
        side = float(np.random.choice([-1.0, 1.0]))
        self.build_cabinets((side,))
        self.place = (0, int(np.random.choice(self.DRAWERS[self.bench_tier])))
        self.open_drawer(self.place, 1.0)
        self.pen_id = int(np.random.choice(PEN_IDS))
        raw = model_size_raw(PEN, self.pen_id)
        self.pen_len = float(np.random.uniform(*self.ITEM_LEN[self.bench_tier]))
        self.pen_scale = [PEN_SCALE, self.pen_len / float(raw[1]), PEN_SCALE]
        heading = float(np.random.uniform(-ITEM_TURN, ITEM_TURN))
        xy = (side * float(np.random.uniform(*ITEM_X)), float(np.random.uniform(*ITEM_Y)))
        self.item = create_scaled(self, sapien.Pose([xy[0], xy[1], TABLE_Z + 0.05], self.item_quat(heading)), PEN,
                                  self.pen_id, self.pen_scale)
        settle_on(self, self.item, xy, TABLE_Z + float(getattr(self, "table_z_bias", 0.0)) + 0.002)
        set_friction(self.item, self.ITEM_FRICTION)
        self.prohibit(self.item, padding=0.03)
        tier = self.bench_tier
        self.slide_turn_deg = float(np.random.uniform(*self.SLIDE_TURN_DEG[tier])) * float(np.random.choice([-1.0, 1.0]))
        self.slide_shift_m = float(np.random.uniform(*self.SLIDE_SHIFT_M[tier])) * float(np.random.choice([-1.0, 1.0]))
        self.slid_at: float | None = None        # when the slide happened
        self._released_at: float | None = None   # when the marker was let go over the drawer (the slide pending)
        self._release_travel = 0.0
        self._pinched_before = False
        self._unpinched = 0
        self._steps = 0
        self._fingers = None

    # -- the marker's geometry -------------------------------------------------------------------------------
    @staticmethod
    def item_quat(heading_deg: float) -> list[float]:
        """The orientation that lays the marker flat with its axis (model y) along world heading ``heading_deg``
        (degrees from +x)."""
        return quat_z(np.radians(heading_deg) - np.pi / 2)

    def item_line(self) -> tuple[np.ndarray, np.ndarray, float]:
        """The marker's centre, unit axis (model y, from its origin end to the other) and length, from its
        collision shape."""
        m = self.pose_of(self.item)
        local = self.local_vertices(self.item)
        lo, hi = local.min(axis=0), local.max(axis=0)
        centre = m[:3, :3] @ ((lo + hi) / 2) + m[:3, 3]
        return centre, m[:3, :3] @ np.array([0.0, 1.0, 0.0]), float(hi[1] - lo[1])

    def item_radius(self) -> float:
        """Half the marker's thickness (its collision shape across its axis)."""
        local = self.local_vertices(self.item)
        return float(0.25 * (np.ptp(local[:, 0]) + np.ptp(local[:, 2])))

    def item_origin_for(self, centre, quat) -> np.ndarray:
        """Where the marker's origin goes for its centre to be at ``centre`` turned by ``quat`` (w, x, y, z; e.g.
        :meth:`item_quat`), for test set-ups."""
        from hexashell.benches.robotwin.sim import pose_matrix

        local = self.local_vertices(self.item)
        mid = (local.min(axis=0) + local.max(axis=0)) / 2
        r = pose_matrix(sapien.Pose([0.0, 0.0, 0.0], [float(q) for q in quat]))[:3, :3]
        return np.asarray(centre, float) - r @ mid

    def item_tilt_deg(self) -> float:
        """How far the marker's axis is from level (deg)."""
        axis = self.pose_of(self.item)[:3, :3] @ np.array([0.0, 1.0, 0.0])
        return float(np.degrees(np.arcsin(min(abs(float(axis[2])), 1.0))))

    def drawer(self):
        return self.cabinets[0], self.place[1]

    def item_inside(self) -> bool:
        """The marker lies wholly inside the drawer, below its walls' top (nothing of it on or over a wall or the
        front panel; propped up across the drawer it stands above the walls)."""
        cab, d = self.drawer()
        v = self.world_vertices(self.item)
        b = cab.inside_box(d)
        lo, hi = np.asarray(b["min"][:2]) - INSIDE_MARGIN_M, np.asarray(b["max"][:2]) + INSIDE_MARGIN_M
        across = bool(np.all((v[:, :2] >= lo) & (v[:, :2] <= hi)))
        return across and float(v[:, 2].max()) <= b["max"][2] + TOP_MARGIN_M

    # -- the episode -------------------------------------------------------------------------------------------
    # -- the slide on drop ---------------------------------------------------------------------------------------
    #: how often (physics steps) the contacts are read, and for how many reads in a row no pinch means let go
    EVERY, LET_GO_READS = 3, 3
    #: the fingers this far (m) from the marker's middle are clear of it
    CLEAR_M = 0.10

    def _finger_links(self) -> list[list]:
        if self._fingers is None:
            self._fingers = [[j[0].get_child_link() for j in g] for g in (self.robot.left_gripper,
                                                                            self.robot.right_gripper)]
        return self._fingers

    def pinched(self) -> bool:
        """Two fingers of one gripper touch the marker."""
        body = self.item.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        touching = set()
        for c in self.scene.get_contacts():
            a, b = c.bodies
            other = b if a is body else a if b is body else None
            if other is not None and len(c.points):
                touching.add(id(other))
        return any(sum(id(link) in touching for link in links) >= 2 for links in self._finger_links())

    def over_drawer(self, margin: float = 0.03) -> bool:
        """The marker's middle is over the open drawer's inside (within ``margin`` across), above its floor."""
        cab, d = self.drawer()
        if cab.open_fraction(d) < 0.5:
            return False
        b = cab.inside_box(d)
        c = self.item_line()[0]
        return bool(b["min"][0] - margin <= c[0] <= b["max"][0] + margin
                    and b["min"][1] - margin <= c[1] <= b["max"][1] + margin and c[2] > b["min"][2] - 0.01)

    def fingers_clear(self) -> bool:
        c = self.item_line()[0]
        return all(np.linalg.norm(self.pose_of(link)[:3, 3] - c) > self.CLEAR_M
                   for links in self._finger_links() for link in links)

    def slide(self) -> None:
        """Put the marker at its slid pose: turned about the vertical through its middle, moved along its length,
        its lowest point just above the walls' and the front panel's top (it then falls onto them)."""
        cab, d = self.drawer()
        centre, _, _ = self.item_line()
        turn = np.radians(self.slide_turn_deg)
        pose = self.item.actor.get_pose()
        q = quat_mul(quat_z(turn), [float(v) for v in pose.q])
        rz = np.array([[np.cos(turn), -np.sin(turn), 0.0], [np.sin(turn), np.cos(turn), 0.0], [0.0, 0.0, 1.0]])
        origin = centre + rz @ (np.asarray(pose.p, float) - centre)
        self.item.actor.set_pose(sapien.Pose([float(v) for v in origin], q))
        _, axis, _ = self.item_line()
        along = np.array([axis[0], axis[1], 0.0])
        along /= max(float(np.linalg.norm(along)), 1e-6)
        top = max(float(cab.inside_box(d)["max"][2]), float(cab.front_top_z(d))) + 0.003
        lift = max(0.0, top - float(self.world_vertices(self.item)[:, 2].min()))
        origin = origin + along * self.slide_shift_m + np.array([0.0, 0.0, lift])
        self.item.actor.set_pose(sapien.Pose([float(v) for v in origin], q))
        body = self.item.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        body.set_linear_velocity([0.0, 0.0, 0.0])
        body.set_angular_velocity([0.0, 0.0, 0.0])

    def on_step(self, sim_time: float, dt: float) -> None:
        if self.slid_at is not None:
            return
        self._steps += 1
        if self._steps % self.EVERY:
            return
        if self._released_at is None:
            if self.pinched():
                self._pinched_before, self._unpinched = True, 0
                return
            self._unpinched += 1
            if self._pinched_before and self._unpinched >= self.LET_GO_READS:
                self._pinched_before = False
                if self.over_drawer():
                    cab, d = self.drawer()
                    self._released_at, self._release_travel = sim_time, cab.travel(d)
            return
        cab, d = self.drawer()
        if self.fingers_clear() or cab.travel(d) < self._release_travel - 0.01:
            self.slide()
            self.slid_at = sim_time
            self.note_change("item_slid", turn_deg=self.slide_turn_deg, shift_m=self.slide_shift_m)

    def task_instruction(self) -> str:
        return "Put the marker in the open drawer and close the drawer."

    def key_entity_ids(self) -> list[int]:
        return self.entity_ids(self.item)

    def key_points(self) -> list[np.ndarray]:
        return [self.item_line()[0]]

    def check_success(self) -> bool:
        cab, d = self.drawer()
        return bool(cab.is_closed(d) and self.item_inside() and self.grippers_open())

    # -- what the evaluator traces -----------------------------------------------------------------------------
    def stages(self) -> dict[str, bool]:
        cab, d = self.drawer()
        v = self.world_vertices(self.item)
        inside = self.item_inside()
        return {"lifted": float(v[:, 2].min()) > TABLE_Z + float(getattr(self, "table_z_bias", 0.0)) + 0.02,
                "in_drawer": self.where(self.item) == tuple(self.place), "inside": inside,
                "closed": inside and cab.is_closed(d)}

    def key_positions(self) -> dict[str, list[float]]:
        cab, d = self.drawer()
        return {"item": [float(c) for c in self.item_line()[0]],
                "drawer_handle": [float(c) for c in cab.handle_point(d)]}

    def hider_states(self) -> dict[str, bool]:
        return {}                     # nothing is hidden at the start: the drawer is open and empty

    def oracle_info(self) -> dict:
        centre, axis, length = self.item_line()
        cab, d = self.drawer()
        return {**self.cabinets_info(), "place": list(self.place),
                "item": {"center": [float(c) for c in centre], "axis": [float(a) for a in axis], "length": length,
                         "radius": self.item_radius(), "box": self.box(self.item), "tilt_deg": self.item_tilt_deg()},
                "inside": self.item_inside(), "in_drawer": self.where(self.item) == tuple(self.place),
                "closed": bool(cab.is_closed(d)),
                "table_z": float(TABLE_Z + float(getattr(self, "table_z_bias", 0.0)))}
