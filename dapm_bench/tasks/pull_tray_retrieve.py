"""Induced change: the object stands on a tray out of reach; pulling the tray moves (and may tip) it, out of the
head camera's view behind the arm.

Randomness: the tray (model, place, friction), where the object stands on its far half, the object's model. The
plate stands at the front, so the tray can be pulled until the object is within reach (about y = 0.04) and the
object carried to the plate by the arm on whichever side it ends up.
"""

from __future__ import annotations

import numpy as np
import sapien
from robotwin.envs._base_task import Base_Task
from robotwin.envs.utils import create_actor

from ._scene import footprint, get_available_model_ids, set_friction
from .base import TABLE_Z, UPRIGHT, BenchTask, quat_mul, quat_z

TRAY = "008_tray"                 # 30.7 cm long (turned along x), 18.7-23.5 cm deep, 3-4 cm high
#: its centre: its far side stays on the table (whose far edge is y = 0.35), the object beyond the arms' reach
TRAY_X = (-0.08, 0.08)
TRAY_Y = (0.21, 0.24)
FAR_EDGE = 0.345
OBJECT_DY = 0.035                 # the object on the tray's far half
OBJECT_DX = 0.07
TRAY_FRICTION = (0.3, 0.8)
#: kg: a tray and a full can or bottle (RoboTwin builds them at 10 g, which any touch sends flying)
TRAY_MASS = 0.3
OBJECT_MASS = {"easy": 0.2, "hard": 0.2}
#: low and steady / tall and tippy; the bottles slim enough (<= 8 cm) for the gripper
OBJECT = {"easy": ("071_can", "can", None), "hard": ("001_bottle", "bottle", (3, 4, 9, 10, 11, 13, 22))}
#: the plate: at the front, clear of the tray pulled until the object is within reach
PLATE = (0.0, -0.25)


def _body(actor):
    return actor.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)


class pull_tray_retrieve(BenchTask, Base_Task):
    name = "pull_tray_retrieve"
    capability = "dynamic_adaptation"
    passive_check = False
    goal = "on(object, plate) ∧ released"

    def load_actors(self):
        tid = int(np.random.choice(get_available_model_ids(TRAY)))
        depth = footprint(TRAY, tid)[0]          # turned: the model's depth lies along y
        x = float(np.random.uniform(*TRAY_X))
        y = float(np.random.uniform(TRAY_Y[0], min(TRAY_Y[1], FAR_EDGE - depth / 2)))
        self.tray = create_actor(self, pose=sapien.Pose([x, y, TABLE_Z], quat_mul(quat_z(np.pi / 2), UPRIGHT)),
                                 modelname=TRAY, convex=True, model_id=tid)
        set_friction(self.tray, float(np.random.uniform(*TRAY_FRICTION)))
        _body(self.tray).set_mass(TRAY_MASS)
        self.prohibit(self.tray, padding=0.03)
        model, self.object_name, ids = OBJECT[self.bench_tier]
        top = TABLE_Z + 0.035
        dx = float(np.random.uniform(-OBJECT_DX, OBJECT_DX))
        self.object = create_actor(self, pose=sapien.Pose([x + dx, y + OBJECT_DY, top], UPRIGHT),
                                   modelname=model, convex=True,
                                   model_id=int(np.random.choice(ids or get_available_model_ids(model))))
        _body(self.object).set_mass(OBJECT_MASS[self.bench_tier])
        self.remember_up(self.object)
        self.add_plate(PLATE)
        self._tray_y0 = y
        self._seen = set()
        # the tray's way towards the robot stays free of dressing
        self.prohibited_area.append([x - 0.18, -0.15, x + 0.18, y])

    def task_instruction(self) -> str:
        return f"The {self.object_name} is out of reach on the tray. Get it onto the plate."

    # -- what the evaluator traces ----------------------------------------------------------------------
    def stages(self) -> dict[str, bool]:
        pulled = self.tray.get_pose().p[1] < self._tray_y0 - 0.05
        tray_top = self.box(self.tray)["max"][2]
        st = {"pulled": bool(pulled), "grasped": self.box(self.object)["min"][2] > tray_top + 0.03,
              "placed": self.on_plate(self.object)}
        # the changes the pull brings about, once each
        for kind, now in (("tray_moved", st["pulled"]), ("object_tipped", self.tilt_deg(self.object) > 45)):
            if now and kind not in self._seen:
                self._seen.add(kind)
                self.note_change(kind)
        return st

    def key_positions(self) -> dict[str, list[float]]:
        return {"object": self.xyz(self.object)}

    def oracle_info(self) -> dict:
        up = self.pose_of(self.object)[:3, :3] @ self._up_local[id(self.object)]
        return {"tray": self.box(self.tray), "object": self.box(self.object), "object_xyz": self.xyz(self.object),
                "object_tilt_deg": self.tilt_deg(self.object), "object_up": [float(v) for v in up],
                "plate": self.box(self.plate)}

    def check_success(self) -> bool:
        return self.on_plate(self.object) and self.grippers_open()
