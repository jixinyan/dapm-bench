"""C2 (fine detail): several cans of one kind stand in a row with their labels turned away from the robot; from
behind they look alike. Put the one with the described label on the plate.

The cans are a ``_detail.LookAlikes`` set (RoboTwin's red soda cans, all made the same size), each turned so its
distinguishing face points straight away from the head camera (``face_away``). The description names what only
that can's front shows (the Coca-Cola logo, the grapes), so exactly one can in the row fits it. Reveal: lift a can and turn it to a camera (the arms cannot bring a wrist camera behind
the row: a camera looking back at the robot is out of reach), or look between the cans from the side.
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from . import V1
from ._detail import RED_CANS, face_away, row_xs
from .base import BenchTask


class read_label_pick(BenchTask, Base_Task):
    name = "read_label_pick"
    capability = V1["read_label_pick"]
    goal = "on(can[described], plate) ∧ released"

    # -- the task's parameters ---------------------------------------------------------------------------------
    SET = RED_CANS
    N = {"easy": 4, "hard": 5}
    #: centre-to-centre distance of the cans in the row (they are 5.3 cm wide)
    SPACING = {"easy": 0.10, "hard": 0.08}
    ROW_Y = (-0.07, -0.04)
    #: how far a can's face may be turned from straight away from the head camera
    JITTER_DEG = 6.0
    #: the face points that must stay hidden: the face's middle and this far round either side
    FACE_SPREAD_DEG = 60.0
    PLATE = ((-0.05, 0.05), (-0.21, -0.19))

    def load_actors(self):
        tier = self.bench_tier
        n = self.N[tier]
        self.target_id = int(np.random.choice(list(self.SET.descriptions)))
        others = [m for m in self.SET.ids if m != self.target_id]
        ids = [self.target_id] + [int(np.random.choice(others)) for _ in range(n - 1)]
        order = np.random.permutation(n)
        ids = [ids[k] for k in order]
        self.target = int(np.where(order == 0)[0][0])
        self.ids = ids
        y0 = float(np.random.uniform(*self.ROW_Y))
        xs = row_xs(n, self.SPACING[tier] * (n - 1), jitter=0.005)
        self.cans = []
        for mid, x in zip(ids, xs):
            xy = (float(x), y0 + float(np.random.uniform(-0.008, 0.008)))
            can = self.SET.make(self, mid, xy, face_away(self.SET.face_deg, xy, jitter_deg=self.JITTER_DEG))
            self.prohibit(can, padding=0.04)
            self.cans.append(can)
        v = self.local_vertices(self.cans[0])
        self.radius = float(0.25 * (np.ptp(v[:, 0]) + np.ptp(v[:, 2])))
        self.add_plate((float(np.random.uniform(*self.PLATE[0])), float(np.random.uniform(*self.PLATE[1]))))

    def task_instruction(self) -> str:
        return f"Put the {self.SET.descriptions[self.target_id]} on the plate."

    def key_points(self) -> list[np.ndarray]:
        """The distinguishing face of every can: seeing any of them tells which can is (or is not) the one."""
        return [p for can in self.cans
                for p in self.SET.face_points(self.pose_of(can), self.radius, self.FACE_SPREAD_DEG)]

    def face_dir_deg(self, k: int) -> float:
        """Where can ``k``'s distinguishing face points now (deg, 0 = +x, 90 = +y)."""
        m = self.pose_of(self.cans[k])
        a = np.radians(self.SET.face_deg)
        d = m[:3, :3] @ np.array([np.sin(a), 0.0, np.cos(a)])
        return float(np.degrees(np.arctan2(d[1], d[0])))

    def check_success(self) -> bool:
        return self.on_plate(self.cans[self.target]) and self.grippers_open()

    def oracle_info(self) -> dict:
        return {"cans": [self.box(c) for c in self.cans], "target": self.target, "ids": self.ids,
                "face_dir_deg": [self.face_dir_deg(k) for k in range(len(self.cans))],
                "plate": self.box(self.plate)}
