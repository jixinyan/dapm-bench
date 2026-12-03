"""P3 perceive while acting: put a marker into a cup (easy) or pen cup (hard).

What the insertion needs is not in the start view: the grasp slips (``_detail.GraspSlip``). The first time a
gripper lifts the marker, it pivots between the finger pads by 32-40 deg (hard: 26-31), either way round, so held
level it leans and its lower end hangs 5-6 cm (hard: 4.2-4.9 cm) off where the hand is: beyond the rim (the cup's
outer radius is 4.3 cm; the hard tier's pen cup, 3.4 cm). Only a look at the marker in the hand shows how it leans;
while inserting, the marker and the gripper hide the cup's mouth from the head camera and the hand's own wrist
camera.
"""

from __future__ import annotations

import numpy as np
import sapien
from robotwin.envs._base_task import Base_Task
from robotwin.envs.utils import create_actor

from . import V1
from ._detail import GraspSlip
from ._scene import model_size
from .base import TABLE_Z, UPRIGHT, BenchTask, quat_z

PEN = "058_markpen"
#: the thicker markers: a top-down grasp must stop ~1.4 cm above the table (its fingertips clear it), so on the
#: thinnest ones (ids 4, 5) it closes well above their middle line and they squeeze out (oracle runs)
PEN_IDS = (0, 1, 2, 3)
PEN_HALF = 0.096                  # its origin is at one end, 19.2 cm from the other
#: the cup per tier: model, id, how the instruction calls it. Easy: RoboTwin's 021 cup (8.6 cm wide, 9 cm tall);
#: hard: the purple 059 pen cup (6.8 cm). The other pen cups have pens modelled in their mouths (ids 0, 2-4), are
#: a see-through mesh (id 5) or too narrow for a marker (id 6)
CUP = {"easy": ("021_cup", 0, "cup"), "hard": ("059_pencup", 1, "pen cup")}
WALL_M = 0.004                    # the mouth's radius: outer radius less the wall
BELOW_RIM_M = 0.02
#: upright: not lying. A marker standing on a cup's bottom leans against the rim at up to ~41 deg (cup, 9 cm deep) or
#: ~45 deg (pen cup, 5.8 cm deep inside); one lying across the mouth or on the table is at 80-90 deg
MAX_PEN_TILT_DEG = 50.0


class pen_into_cup(BenchTask, Base_Task):
    name = "pen_into_cup"
    capability = V1["pen_into_cup"]
    goal = "inserted(pen, cup, 2 cm) ∧ upright(pen, 50°) ∧ released"
    passive_check = False
    #: how far the grasp slips (deg, either way), per tier: enough that the lower end, hanging where the hand is,
    #: lands beyond the rim (easy: 5-6 cm off, the cup's outer radius is 4.3 cm; hard: 4.2-4.9 cm off, 3.4 cm). A
    #: hand tilted back by more than ~30 deg is out of reach over the cup, so hard's slip stays below that.
    SLIP_DEG = {"easy": (32.0, 40.0), "hard": (26.0, 31.0)}

    def load_actors(self):
        side = 1.0 if np.random.rand() < 0.5 else -1.0      # the pen on one arm's side, the cup on the other
        yaw = float(np.pi / 2 + np.random.uniform(-0.3, 0.3))
        axis = np.array([-np.sin(yaw), np.cos(yaw), 0.0])    # quat_z(yaw) turns the pen's axis (model y) here
        mid = np.array([side * np.random.uniform(0.12, 0.22), np.random.uniform(-0.08, 0.02), 0.0])
        origin = mid - axis * PEN_HALF
        self.pen = create_actor(self, pose=sapien.Pose([float(origin[0]), float(origin[1]), TABLE_Z + 0.016],
                                                       quat_z(yaw)),
                                modelname=PEN, convex=True, model_id=int(np.random.choice(PEN_IDS)))
        self.prohibit(self.pen, padding=0.03)
        slip = float(np.random.uniform(*self.SLIP_DEG[self.bench_tier])) * (1.0 if np.random.rand() < 0.5 else -1.0)
        self.slip = GraspSlip(self, self.pen, slip)
        model, cid, self.cup_name = CUP[self.bench_tier]
        size = model_size(model, cid)
        self.cup_radius, self.cup_height = float(min(size[0], size[2]) / 2 - WALL_M), float(size[1])
        cxy = [-side * np.random.uniform(0.1, 0.2), np.random.uniform(-0.02, 0.08)]
        self.cup = create_actor(self, pose=sapien.Pose([float(cxy[0]), float(cxy[1]), TABLE_Z], UPRIGHT),
                                modelname=model, convex=True, is_static=True, model_id=cid)
        self.prohibit(self.cup, padding=0.03)

    def on_step(self, sim_time: float, dt: float) -> None:
        self.slip.step(sim_time, dt)

    def task_instruction(self) -> str:
        return f"Put the marker into the {self.cup_name}."

    def rim(self) -> np.ndarray:
        return np.asarray(self.cup.get_pose().p, float) + [0.0, 0.0, self.cup_height]

    def key_points(self) -> list[np.ndarray]:
        return [self.rim()]

    def pen_line(self) -> tuple[np.ndarray, np.ndarray, float]:
        """The pen's centre, unit axis (from its origin end to the other) and length, from its collision shape."""
        m = self.pose_of(self.pen)
        local = self.local_vertices(self.pen)
        lo, hi = local.min(axis=0), local.max(axis=0)
        centre = m[:3, :3] @ ((lo + hi) / 2) + m[:3, 3]
        return centre, m[:3, :3] @ np.array([0.0, 1.0, 0.0]), float(hi[1] - lo[1])

    def oracle_info(self) -> dict:
        centre, axis, length = self.pen_line()
        v = self.world_vertices(self.pen)
        return {"pen": {"center": [float(c) for c in centre], "axis": [float(a) for a in axis], "length": length,
                        "top_z": float(v[:, 2].max()), "tilt_deg": self.pen_tilt_deg()},
                "cup": {"center": self.xyz(self.cup), "rim": [float(c) for c in self.rim()],
                        "inner_radius": self.cup_radius, "height": self.cup_height},
                "pen_low_z": float(v[:, 2].min()), "table_z": float(TABLE_Z + self.table_z_bias)}

    # -- what the evaluator traces ------------------------------------------------------------------------------
    def stages(self) -> dict[str, bool]:
        v = self.world_vertices(self.pen)
        low = v[np.argmin(v[:, 2])]
        rim = self.rim()
        return {"lifted": float(low[2]) > TABLE_Z + self.table_z_bias + 0.02,
                "upright": self.pen_tilt_deg() < MAX_PEN_TILT_DEG,
                "in_cup": bool(low[2] < rim[2] - BELOW_RIM_M and np.hypot(*(low[:2] - rim[:2])) < self.cup_radius)}

    def key_positions(self) -> dict[str, list[float]]:
        return {"pen": [float(c) for c in self.pen_line()[0]], "rim": [float(c) for c in self.rim()]}

    def pen_tilt_deg(self) -> float:
        axis = self.pose_of(self.pen)[:3, :3] @ np.array([0.0, 1.0, 0.0])
        return float(np.degrees(np.arccos(min(abs(axis[2]), 1.0))))

    def check_success(self) -> bool:
        v = self.world_vertices(self.pen)
        low = v[np.argmin(v[:, 2])]
        rim = self.rim()
        return bool(low[2] < rim[2] - BELOW_RIM_M and np.hypot(*(low[:2] - rim[:2])) < self.cup_radius
                    and self.pen_tilt_deg() < MAX_PEN_TILT_DEG and self.grippers_open())
