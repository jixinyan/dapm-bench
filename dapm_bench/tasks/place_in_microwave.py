"""P3 perceive while acting: put a cup on the coaster inside a microwave whose door stands open. Inside the
microwave the arm, its hand and the cup hide the coaster from the head camera and from the hand's own wrist
camera; only a view from beside the hand, through the opening, shows the cup meeting the coaster.

The grasp slips (``_doors.GraspSlip``, the Offsets plugin): when the cup is first lifted it slides 1.7-2.2 cm back
between the finger pads, towards the palm. Set down where a rigid grasp would put it, it lands that much short of
the coaster's middle (more than the tolerance); only a look at the cup in the hand shows where it sits. (A turn on
the pads is no use here: pressing the cup onto the coaster turns it back.)

The microwave is RoboTwin's 044_microwave (either model) at twice its scale, hollow (``_doors.Microwave``), door
held open by a stiff joint drive. Twice, because a level hand's wrist rides 9 cm above its grasp point: the
cavity has to be about 20 cm tall for the hand to set a cup down inside it. The coaster is RoboTwin's
019_coaster and the cup a round 021_cup, both scaled (the cup to fit a level grasp). Hard: a smaller coaster
as deep in the shallower model as the hand reaches, a tighter tolerance.
"""

from __future__ import annotations

import numpy as np
import sapien
from robotwin.envs._base_task import Base_Task

from ._doors import GraspSlip, Microwave, settle_on
from ._scene import create_scaled, model_size_raw
from .base import TABLE_Z, UPRIGHT, BenchTask, quat_mul, quat_z

SIZE = 2.0
#: the microwave's body centre (x) and its door's face (y): the right arm reaches a level hand in front of the
#: opening only left of x ~ 0.02, and deep inside only right of x ~ -0.04
BODY_X = (0.01, 0.04)
FRONT_Y = (-0.04, -0.02)
CUP = "021_cup"
CUP_IDS = (0, 2, 3, 5)                 # round, no handle
CUP_DIAMETER = (0.070, 0.076)          # scaled to this, for a level grasp (the gripper opens to ~9 cm)
#: in front of the opening, where the right arm reaches it level (pitch 0) as it does inside, and at least
#: CUP_DOOR right of the open door (the open fingers pass beside it); CUP_BACK: how far in front of the door's face
CUP_X, CUP_BACK, CUP_DOOR = (-0.10, -0.02), (0.10, 0.14), 0.13
COASTER = "019_coaster"
#: per tier: coaster diameter, how close the cup's centre must come to the coaster's, its place in the cavity
COASTER_D = {"easy": 0.10, "hard": 0.08}
#: (the slip puts a cup set down where a rigid grasp would 1.8-2.2 cm short; pressed onto the coaster's edge it can
#: slide up to ~1 cm on)
TOL = {"easy": 0.007, "hard": 0.006}
#: upright: a cup standing on the coaster tilts < 1 deg; one leaning on a finger or over the coaster's edge, more
MAX_TILT_DEG = 6.0
#: how far behind the door's face the coaster's middle may be: after the slip the hand holds the cup 2 cm behind
#: its grasp point, and oracle runs set cups down with the hand up to 16 cm in (none deeper did)
MAX_DEPTH = 0.14
#: how far the cup slides back between the finger pads, towards the palm, when first lifted (m)
SLIP_BACK = (0.018, 0.022)


class place_in_microwave(BenchTask, Base_Task):
    name = "place_in_microwave"
    capability = "perceive_while_acting"
    goal = "on(cup, coaster, 0.7 cm|0.6 cm) ∧ upright(cup, 6°) ∧ released"
    #: what the placing needs (how the cup hangs in the hand after the slip) does not exist at the start
    passive_check = False

    def load_actors(self):
        # hard: the shallower model (7310)
        model = 1 if self.hard else int(np.random.randint(2))
        x = float(np.random.uniform(*BODY_X))
        front = float(np.random.uniform(*FRONT_Y))
        self.microwave = Microwave(self, (x, front + Microwave.front_to_centre(model, SIZE)), model=model, size=SIZE)
        self.microwave.hold(float(np.radians(np.random.uniform(84.0, 90.0))))
        mw = self.microwave
        self.prohibited_area.append(mw.footprint(swing=True))
        # the coaster on the cavity floor
        cd = COASTER_D[self.bench_tier]
        raw = model_size_raw(COASTER, 0)
        s = cd / float(raw[0])
        self.coaster_r = cd / 2
        b = mw.inside_box()
        # x: where a level hand reaches both in front of the opening and deep inside (oracle runs: with the hand
        # at x >= 0.024 the arm comes in at the edge of its reach and its forearm meets the opening's lower lip;
        # at x <= 0.018 it does not)
        x_lo = max(b["min"][0] + self.coaster_r + 0.02, -0.04)
        x_hi = max(min(b["max"][0] - self.coaster_r - 0.02, 0.015), x_lo)
        cx = float(np.random.uniform(x_lo, x_hi))
        deep = min(b["max"][1] - self.coaster_r - 0.01, front + MAX_DEPTH)
        if self.hard:
            cy = deep                                       # as deep in as the hand reaches
        else:
            cy = float(np.random.uniform(min(b["min"][1] + self.coaster_r + 0.05, deep), deep))
        self.coaster = create_scaled(self, sapien.Pose([cx, cy, b["min"][2] + 0.02], UPRIGHT), COASTER, 0,
                                     (s, s, s), body="static")
        settle_on(self, self.coaster, (cx, cy), b["min"][2] + 0.0005)
        # the cup, upright on the table in front of the microwave's opening
        cid = int(np.random.choice(CUP_IDS))
        raw = model_size_raw(CUP, cid)
        cs = float(np.random.uniform(*CUP_DIAMETER)) / float(max(raw[0], raw[2]))
        self.cup_d, self.cup_h = float(max(raw[0], raw[2]) * cs), float(raw[1] * cs)
        x_lo = min(max(CUP_X[0], float(mw.hinge()[0]) + CUP_DOOR), CUP_X[1])
        cup_xy = (float(np.random.uniform(x_lo, CUP_X[1])), front - float(np.random.uniform(*CUP_BACK)))
        q = quat_mul(quat_z(float(np.random.uniform(-np.pi, np.pi))), UPRIGHT)
        self.cup = create_scaled(self, sapien.Pose([cup_xy[0], cup_xy[1], TABLE_Z + 0.02], q), CUP, cid, (cs, cs, cs))
        settle_on(self, self.cup, cup_xy, TABLE_Z + self.table_z_bias + 0.001)
        self.remember_up(self.cup)
        self.prohibit(self.cup, padding=0.04)
        # the way from the cup into the microwave, and the camera arm's view in front of the opening
        self.prohibited_area.append([b["min"][0] - 0.12, min(cup_xy[1], -0.25) - 0.06, max(cup_xy[0], b["max"][0]) + 0.08,
                                     b["max"][1]])
        self.slip = GraspSlip(self, self.cup, back=SLIP_BACK, trigger="lift", lift=0.02)

    def on_step(self, sim_time: float, dt: float) -> None:
        self.slip.on_step(dt)

    def task_instruction(self) -> str:
        return "Put the cup on the coaster inside the microwave, upright."

    def key_points(self) -> list[np.ndarray]:
        return [np.asarray(self.coaster.get_pose().p, float)]

    def coaster_top(self) -> float:
        return float(self.world_vertices(self.coaster)[:, 2].max())

    def cup_offset(self) -> float:
        """Horizontal distance (m) between where the cup stands (its base's middle) and the coaster's middle."""
        c = self.world_vertices(self.cup)
        k = self.world_vertices(self.coaster)
        base = (c.min(axis=0) + c.max(axis=0)) / 2 - np.asarray(self.up_axis(self.cup)) * (self.cup_h / 2)
        kc = (k.min(axis=0) + k.max(axis=0)) / 2
        return float(np.hypot(base[0] - kc[0], base[1] - kc[1]))

    def cup_on_coaster(self) -> bool:
        low = float(self.world_vertices(self.cup)[:, 2].min())
        return bool(self.cup_offset() < TOL[self.bench_tier] and abs(low - self.coaster_top()) < 0.012
                    and self.tilt_deg(self.cup) < MAX_TILT_DEG)

    def check_success(self) -> bool:
        return self.cup_on_coaster() and self.grippers_open()

    # -- what the evaluator traces ------------------------------------------------------------------------------
    def stages(self) -> dict[str, bool]:
        low = float(self.world_vertices(self.cup)[:, 2].min())
        return {"lifted": low > TABLE_Z + self.table_z_bias + 0.01,
                "inside": self.microwave.contains(self.cup.get_pose().p, margin=0.01),
                "placed": self.cup_on_coaster()}

    def key_positions(self) -> dict[str, list[float]]:
        return {"cup": self.xyz(self.cup), "coaster": self.xyz(self.coaster)}

    def oracle_info(self) -> dict:
        v = self.world_vertices(self.cup)
        k = self.world_vertices(self.coaster)
        return {"microwave": self.microwave.oracle_info(),
                "cup": {"center": [float(c) for c in (v.min(axis=0) + v.max(axis=0)) / 2], "top_z": float(v[:, 2].max()),
                        "bottom_z": float(v[:, 2].min()), "diameter": self.cup_d, "height": self.cup_h,
                        "tilt_deg": self.tilt_deg(self.cup), "up": self.up_axis(self.cup)},
                "coaster": {"center": [float(c) for c in (k.min(axis=0) + k.max(axis=0)) / 2], "radius": self.coaster_r,
                            "top_z": self.coaster_top()},
                "tolerance": TOL[self.bench_tier], "offset": self.cup_offset(), "on_coaster": self.cup_on_coaster(),
                "table_z": float(TABLE_Z + self.table_z_bias), "slips": self.slip.count}

    def up_axis(self, actor) -> list[float]:
        """The world direction of the actor's local axis that pointed up when :meth:`remember_up` was called."""
        return [float(v) for v in self.pose_of(actor)[:3, :3] @ self._up_local[id(actor)]]
