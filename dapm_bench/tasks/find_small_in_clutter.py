"""C1 (fine detail, search): a small item lies somewhere on a cluttered table, behind one of the everyday objects
standing along the front; neither the head camera nor the wrist cameras at home see it. Find it and put it on the
plate. Hard: a look-alike of the same kind lies behind another object; only one matches the description.

The occluders are tall cartons and bottles standing along the front, wide side towards the head camera; the item
lies close behind one, across the head camera's line of sight through it. The table also gets 8-12 ordinary
dressing objects. Reveal: move a wrist camera over the objects and look behind them.
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from . import V1
from ._detail import HEAD_EYE, SMALL, flat_shape, make_scaled, raw_extents
from ._scene import footprint, model_size
from .base import BenchTask


class find_small_in_clutter(BenchTask, Base_Task):
    name = "find_small_in_clutter"
    capability = V1["find_small_in_clutter"]
    goal = "on(item[described], plate) ∧ released"
    dressing = (8, 12)

    # -- the task's parameters ---------------------------------------------------------------------------------
    #: what may be asked for (keys of _detail.SMALL); hard: only kinds with described look-alikes
    ITEMS = {"easy": ("battery", "cards", "eraser"), "hard": ("battery", "cards")}
    #: occluders: opaque, about 10 cm across and 19-20 cm tall (model, id): a milk carton, glue bottles (the perfume
    #: bottles are glass, the fans and the chalkboard see-through or on legs, the bigger cartons crowd the arms)
    OCCLUDERS = (("038_milk-box", 3), ("095_glue", 0), ("095_glue", 1))
    N_OCCLUDERS = {"easy": 3, "hard": 4}
    #: where occluders may stand (x), their depth (y), and the gap between an occluder's back and the item (a
    #: finger fits in it)
    SLOTS_X = (-0.25, -0.13, 0.13, 0.25)
    OCC_Y = (-0.09, -0.075)
    BEHIND = (0.028, 0.035)
    PLATE = ((-0.02, 0.02), (-0.255, -0.245))

    def load_actors(self):
        tier = self.bench_tier
        kind = str(np.random.choice(self.ITEMS[tier]))
        self.kind = SMALL[kind]
        n = self.N_OCCLUDERS[tier]
        slots = sorted(np.random.choice(len(self.SLOTS_X), size=n, replace=False))
        picks = np.random.choice(len(self.OCCLUDERS), size=n, replace=n > len(self.OCCLUDERS))
        self.occluders, self.spots = [], []
        for slot, pick in zip(slots, picks):
            model, mid = self.OCCLUDERS[int(pick)]
            x = self.SLOTS_X[int(slot)] + float(np.random.uniform(-0.015, 0.015))
            y = float(np.random.uniform(*self.OCC_Y))
            # the wide side (world x when UPRIGHT) square to the head camera's line of sight
            facing = float(np.arctan2(x - HEAD_EYE[0], y - HEAD_EYE[1]) * -1.0)
            yaw = facing
            wx, wy, _ = footprint(model, mid)
            if wy > wx:
                yaw += np.pi / 2
                wx, wy = wy, wx
            own = float(model_size(model, mid)[0] / raw_extents(model, mid)[0][0])
            occ = make_scaled(self, model, mid, own, (x, y), yaw=yaw)
            self.prohibit(occ, padding=0.03)
            self.occluders.append(occ)
            # its back, seen from the head camera: the item lies on the camera's line through it
            self.spots.append(((x, y), 0.5 * wy, facing))
        order = list(np.random.permutation(n))
        self.hidden_at = int(order[0])
        ids = list(np.random.permutation(self.kind.ids))
        self.target_id = int(ids[0])
        self.items, self.item_ids = [], []
        n_items = 2 if tier == "hard" else 1
        for k in range(n_items):
            mid = int(ids[k % len(ids)])
            (ox, oy), half_depth, facing = self.spots[int(order[k])]
            ray = np.array([ox - HEAD_EYE[0], oy - HEAD_EYE[1]])
            ray /= np.linalg.norm(ray)
            # across the line, close behind: its narrow side is what must hide in depth
            depth = float(min(self.kind.size(mid)[:2]))
            sx, sy = np.array([ox, oy]) + ray * (half_depth + float(np.random.uniform(*self.BEHIND)) + 0.5 * depth)
            yaw = self.kind.along_y(mid) + np.pi / 2 + facing + float(np.random.uniform(-0.1, 0.1))
            item, _ = self.kind.make(self, (float(sx), float(sy)), yaw=yaw, mid=mid)
            self.items.append(item)
            self.item_ids.append(mid)
            self.prohibit(item, padding=0.05)
        self.item = self.items[0]
        self.add_plate((float(np.random.uniform(*self.PLATE[0])), float(np.random.uniform(*self.PLATE[1]))))

    def described(self) -> str:
        return self.kind.descriptions[self.target_id] if self.hard else self.kind.name

    def task_instruction(self) -> str:
        return f"Find the {self.described()} and put it on the plate."

    def key_entity_ids(self) -> list[int]:
        return [i for item in self.items for i in self.entity_ids(item)]

    def check_success(self) -> bool:
        return self.on_plate(self.item) and self.grippers_open()

    def oracle_info(self) -> dict:
        return {"item": self.box(self.item), "item_shape": flat_shape(self, self.item),
                "others": [self.box(i) for i in self.items[1:]],
                "occluders": [self.box(o) for o in self.occluders], "item_id": self.target_id,
                "plate": self.box(self.plate)}
