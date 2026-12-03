"""C2 (geometry, height): bottles stand in a cluster at different depths, partly hiding each other; their tops
(cap and neck) are above the head camera's picture, so neither the picture nor its depth tells which is tallest.
Put the tallest on the plate. Easy: the tallest is 3+ cm taller than the rest; hard: 0.8-1.5 cm, and one more
bottle.

The bottles are RoboTwin's 001 bottles made the tallest heights (their height scaled, their width kept). Each
stands far enough back that its top ``HIDDEN_TOP_M`` is out of the head camera's picture (``head_top_edge_z``), and
in the middle, out of the wrist cameras' pictures at home; ``key_points`` (points on every bottle's cap and neck)
checks that no start camera sees any of them. What the head camera does see of a bottle - its lower part, up to the
picture's edge - is only a lower bound of its height, the same for all. Reveal: a wrist camera level with the tops,
or looking down on them.
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from . import V1
from ._detail import keep_clear, make_scaled, raw_extents, staggered_tops_hidden
from ._scene import model_size
from .base import BenchTask


class tallest_bottle(BenchTask, Base_Task):
    name = "tallest_bottle"
    capability = V1["tallest_bottle"]
    goal = "on(bottle[tallest], plate) ∧ released"

    # -- the task's parameters ---------------------------------------------------------------------------------
    BOTTLE = "001_bottle"
    #: bottles 6-8 cm wide (graspable round the body) that stand still when made 28-30 cm tall (9 and 11 rock)
    IDS = (3, 4, 10, 13, 22)
    N = {"easy": 3, "hard": 4}
    #: the tallest's height, how much shorter the second is, and the steps below it
    TALLEST_M = (0.285, 0.30)
    TOP_GAP_M = {"easy": (0.03, 0.04), "hard": (0.008, 0.015)}
    STEP_M = {"easy": (0.005, 0.012), "hard": (0.008, 0.015)}
    #: where they stand: across the middle, 10-11 cm apart (an open hand fits between), staggered in depth
    X_SPAN = {"easy": 0.22, "hard": 0.30}
    X_CENTER = -0.03
    Y = (0.11, 0.17)
    MIN_DY = 0.02
    #: this much of every bottle's top must be above the head camera's picture
    HIDDEN_TOP_M = 0.035
    PLATE = ((-0.04, 0.04), (-0.17, -0.15))

    def load_actors(self):
        tier = self.bench_tier
        n = self.N[tier]
        tallest = float(np.random.uniform(*self.TALLEST_M))
        hs = [tallest, tallest - float(np.random.uniform(*self.TOP_GAP_M[tier]))]
        while len(hs) < n:
            hs.append(hs[-1] - float(np.random.uniform(*self.STEP_M[tier])))
        places, heights = staggered_tops_hidden(hs, self.X_SPAN[tier], self.X_CENTER, self.Y, self.MIN_DY,
                                                self.HIDDEN_TOP_M)
        self.heights = heights
        self.bottles, self.ids = [], []
        ids = np.random.choice(self.IDS, size=n, replace=False)
        for (x, y), h, mid in zip(places, heights, ids):
            mid = int(mid)
            own = model_size(self.BOTTLE, mid) / raw_extents(self.BOTTLE, mid)[0]
            e = raw_extents(self.BOTTLE, mid)[0]
            scale = (float(own[0]), float(h / e[1]), float(own[2]))
            b = make_scaled(self, self.BOTTLE, mid, scale, (x, y), yaw=float(np.random.uniform(-np.pi, np.pi)))
            self.prohibit(b, padding=0.03)
            keep_clear(self, x - 0.07, -0.08, x + 0.07, y)           # the level approach from the front
            self.remember_up(b)
            self.bottles.append(b)
            self.ids.append(mid)
        self.target = int(np.argmax(self.heights))
        self.add_plate((float(np.random.uniform(*self.PLATE[0])), float(np.random.uniform(*self.PLATE[1]))))

    def task_instruction(self) -> str:
        return "Put the tallest bottle on the plate."

    def top_points(self, k: int) -> list[np.ndarray]:
        """Points on bottle k's axis at its top and down its neck."""
        m = self.pose_of(self.bottles[k])
        up = m[:3, :3] @ np.array([0.0, 1.0, 0.0])
        v = self.world_vertices(self.bottles[k])
        base = np.array([*(0.5 * (v[:, :2].min(axis=0) + v[:, :2].max(axis=0))), v[:, 2].min()])
        h = float(v[:, 2].max() - v[:, 2].min())
        return [base + up * (h - d) for d in (0.0, 0.015, 0.03)]

    def key_points(self) -> list[np.ndarray]:
        return [p for k in range(len(self.bottles)) for p in self.top_points(k)]

    def check_success(self) -> bool:
        """The tallest rests on the plate (standing or lying): its middle over the plate, its bottom on it."""
        b, p = self.box(self.bottles[self.target]), np.asarray(self.plate.get_pose().p, float)
        c = b["center"]
        return bool(np.hypot(c[0] - p[0], c[1] - p[1]) < 0.08 and b["min"][2] < p[2] + 0.04
                    and self.grippers_open())

    def oracle_info(self) -> dict:
        return {"bottles": [self.box(b) for b in self.bottles], "heights": self.heights, "target": self.target,
                "tilt_deg": [self.tilt_deg(b) for b in self.bottles], "plate": self.box(self.plate)}
