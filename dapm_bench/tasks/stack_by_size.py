"""C2 (geometry, size): three boxes of one model at different scales stand on one side of the table, near the
robot. Stack them, biggest at the bottom.

The catalog had the boxes in the head camera's view, partly hiding each other. But the head camera's depth gives
every visible top face's height and extent exactly, and an elevated camera always sees the top faces, so the sizes
leak. Here the boxes stand beside the arm, out of the head camera's picture (its side edge) and below the wrist
cameras' view at home; they stand at different depths and partly hide each other from a camera above the arm's
home. Reveal: bring a wrist camera over them. ``key_entity_ids`` (all boxes) checks that no start camera sees any.
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from . import V1
from ._detail import make_hull, raw_extents
from ._scene import footprint, model_size
from .base import BenchTask

#: stacked: the upper box's bottom within this of the lower box's top, and its centre over the lower box's top
STACK_DZ_M = 0.015
MAX_TILT_DEG = 15.0


class stack_by_size(BenchTask, Base_Task):
    name = "stack_by_size"
    capability = V1["stack_by_size"]
    goal = "on(big, table) ∧ stacked(middle, big) ∧ stacked(small, middle) ∧ upright(all, 15°) ∧ released"

    # -- the task's parameters ---------------------------------------------------------------------------------
    #: near-cubic boxes (model, id) 7-8 cm at their own scale; all boxes of a scene are one model
    BOXES = (("112_tea-box", 1), ("112_tea-box", 3), ("112_tea-box", 5), ("113_coffee-box", 1),
             ("113_coffee-box", 2))
    #: sizes (of the model's own); hard: 5-6% apart and smaller overall (8 cm boxes 5% apart, held across their full
    #: width, slipped and were thrown when set down)
    SCALES = {"easy": (0.8, 0.9, 1.0), "hard": (0.8, 0.85, 0.9)}
    #: where the boxes stand: on the right (+x) - the head camera sits left of the middle, so its picture reaches
    #: further left, past the left arm's easy reach - beside the right arm, out of the head camera's picture
    SIDE = 1.0
    X = (0.33, 0.47)
    Y = (-0.28, -0.10)
    #: centre distance between two boxes: their size and this gap (an open hand's finger fits in it)
    MIN_GAP_M = 0.035

    def load_actors(self):
        self.side = self.SIDE
        self.model, self.mid = self.BOXES[int(np.random.randint(len(self.BOXES)))]
        own = float(model_size(self.model, self.mid)[0] / raw_extents(self.model, self.mid)[0][0])
        self.scales = list(self.SCALES[self.bench_tier])
        order = np.random.permutation(3)                 # which place gets which size
        spots = self._spots()
        self.boxes = [None, None, None]
        for k, place in zip(order, spots):
            s = own * self.scales[k]
            # one convex hull: the model's own collision is thin wall plates that a box set on another went
            # through (and flew off)
            box = make_hull(self, self.model, self.mid, s, place, yaw=float(np.random.uniform(-np.pi, np.pi)))
            self.prohibit(box, padding=0.03)
            self.remember_up(box)
            self.boxes[k] = box

    def _spots(self) -> list[tuple[float, float]]:
        """Three places on the side, apart, at different depths."""
        size = float(max(footprint(self.model, self.mid)[:2]))
        for _ in range(2000):
            xs = np.random.uniform(*self.X, 3)
            ys = np.sort(np.random.uniform(*self.Y, 3))
            pts = np.stack([xs, ys], axis=1)
            d = np.linalg.norm(pts[:, None] - pts[None], axis=2) + np.eye(3)
            if d.min() > size + self.MIN_GAP_M:
                return [(float(self.side * x), float(y)) for x, y in pts]
        return [(float(self.side * x), float(y)) for x, y in zip((0.33, 0.45, 0.33), (-0.27, -0.19, -0.11))]

    def task_instruction(self) -> str:
        where = "right" if self.side > 0 else "left"
        # where the boxes stand, not a place to stack them: the goal takes the stack anywhere on the table
        return (f"Three boxes stand on the {where} of the table. Stack them, the biggest at the bottom and the "
                f"smallest on top.")

    def key_entity_ids(self) -> list[int]:
        return [i for b in self.boxes for i in self.entity_ids(b)]

    def _on(self, upper, lower) -> bool:
        u, lo = self.box(upper), self.box(lower)
        c = u["center"]
        return bool(abs(u["min"][2] - lo["max"][2]) < STACK_DZ_M and lo["min"][0] < c[0] < lo["max"][0]
                    and lo["min"][1] < c[1] < lo["max"][1])

    def check_success(self) -> bool:
        small, mid, big = self.boxes
        table = self.box(big)["min"][2] < self.table_top() + 0.01
        return bool(table and self._on(mid, big) and self._on(small, mid)
                    and all(self.tilt_deg(b) < MAX_TILT_DEG for b in self.boxes) and self.grippers_open())

    def table_top(self) -> float:
        from .base import TABLE_Z

        return TABLE_Z + float(getattr(self, "table_z_bias", 0.0))

    def oracle_info(self) -> dict:
        """boxes[k]: the k-th smallest (0 small, 1 middle, 2 big)."""
        out = {"boxes": [self.box(b) for b in self.boxes], "scales": self.scales,
               "yaw_deg": [], "size": []}
        for b in self.boxes:
            m = self.pose_of(b)
            ax = m[:3, :3] @ np.array([0.0, 0.0, 1.0])       # model z: world x when UPRIGHT
            out["yaw_deg"].append(float(np.degrees(np.arctan2(ax[1], ax[0]))))
            v = self.local_vertices(b)
            ext = v.max(axis=0) - v.min(axis=0)               # model x, y (up), z
            out["size"].append([float(ext[2]), float(ext[0]), float(ext[1])])
        return out
