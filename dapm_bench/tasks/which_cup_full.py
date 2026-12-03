"""C2 (fine detail): of several identical tall opaque cups one holds a small item; only a camera just above a
cup's mouth sees its bottom. Put the cup with the named item on the coaster, upright.

The cups are RoboTwin's 021 cup made tall and narrow (``_detail.TallCup``); the items are RoboTwin models made
small (``_detail.SMALL``). Hard: more cups, and other cups hold other small items, so seeing *something* at the
bottom is not enough.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import sapien
from robotwin.envs._base_task import Base_Task
from robotwin.envs.utils import create_actor

from . import V1
from ._detail import SMALL, TallCup, row_xs
from .base import PLATE_XY, TABLE_Z, UPRIGHT, BenchTask

COASTER = "019_coaster"
ON_COASTER_M = 0.05
MAX_TILT_DEG = 15.0


class which_cup_full(BenchTask, Base_Task):
    name = "which_cup_full"
    capability = V1["which_cup_full"]
    goal = "on(cup[holding item], coaster) ∧ upright(cup, 15°) ∧ inside(item, cup) ∧ released"

    # -- the task's parameters (a generator varies these) ----------------------------------------------------
    #: cups per tier, and the cup (all cups of a scene are the same)
    N_CUPS = {"easy": 3, "hard": 4}
    CUP = {"easy": TallCup(height_m=0.13), "hard": TallCup(height_m=0.14)}
    #: the items one may be asked for; per tier, how many other cups hold a different item
    ITEMS = ("battery", "block", "toy car")
    #: items are made at most this long, so that at any yaw they lie inside the cup's bottom (5.2 cm across; a
    #: 4.5 cm toy car jammed against the wall and threw the cup off the table)
    ITEM_MAX_M = 0.038
    OTHERS_FILLED = {"easy": 0, "hard": 2}
    #: the cups stand in a row across the table at this depth (y), spread over SPAN
    ROW_Y = (-0.06, -0.02)
    SPAN = {"easy": 0.36, "hard": 0.42}

    def load_actors(self):
        tier = self.bench_tier
        n, self.cup_spec = self.N_CUPS[tier], self.CUP[tier]
        y0 = float(np.random.uniform(*self.ROW_Y))
        self.cups = []
        for x in row_xs(n, self.SPAN[tier], jitter=0.01):
            cup = self.cup_spec.make(self, (float(x), y0 + float(np.random.uniform(-0.01, 0.01))),
                                     yaw=float(np.random.uniform(-np.pi, np.pi)))
            self.prohibit(cup, padding=0.05)
            self.remember_up(cup)
            self.cups.append(cup)
        keys = list(np.random.permutation(self.ITEMS))
        self.item_key = str(keys[0])
        self.item_name = SMALL[self.item_key].name
        order = list(np.random.permutation(n))
        self.full = int(order[0])
        others = order[1:1 + self.OTHERS_FILLED[tier]]
        self.items, self.item_cup = [], []
        for k, (cup_i, key) in enumerate(zip([self.full] + others, keys)):
            p = self.cups[cup_i].get_pose().p
            kind = SMALL[str(key)]
            kind = replace(kind, longest_m=min(kind.longest_m, self.ITEM_MAX_M))
            item, _ = kind.make(self, (float(p[0]), float(p[1])), TABLE_Z + self.cup_spec.floor_z(),
                                yaw=float(np.random.uniform(-np.pi, np.pi)))
            self.items.append(item)
            self.item_cup.append(int(cup_i))
        self.item = self.items[0]
        xy = (float(np.random.uniform(-0.08, 0.08)), PLATE_XY[1] - 0.02)
        self.coaster = create_actor(self, pose=sapien.Pose([xy[0], xy[1], TABLE_Z], UPRIGHT), modelname=COASTER,
                                    convex=True, is_static=True, model_id=0)
        self.prohibit(self.coaster, padding=0.04)

    def task_instruction(self) -> str:
        return (f"One of the cups has a {self.item_name} in it. Put that cup, with the {self.item_name} still in it, "
                f"on the coaster, upright.")

    def key_entity_ids(self) -> list[int]:
        return [i for item in self.items for i in self.entity_ids(item)]

    def passive_ok(self, px: dict[str, int], pts_visible: dict[str, list[bool]]) -> tuple[bool, str]:
        """The start hides the items, and the scene stands as built: every cup upright on the table (an item jammed
        against a cup's wall once threw the cup off)."""
        floor = TABLE_Z + float(getattr(self, "table_z_bias", 0.0))
        for k, cup in enumerate(self.cups):
            if self.box(cup)["min"][2] < floor - 0.01 or self.tilt_deg(cup) > 5.0:
                return False, f"scene: cup {k} is not standing on the table"
        return super().passive_ok(px, pts_visible)

    def item_inside(self) -> bool:
        """The named item is still at the bottom of its cup."""
        cup = self.cups[self.full]
        c, p = np.asarray(cup.get_pose().p, float), np.asarray(self.item.get_pose().p, float)
        return bool(np.hypot(*(p[:2] - c[:2])) < self.cup_spec.width_m / 2 and p[2] < c[2] + self.cup_spec.height_m)

    def check_success(self) -> bool:
        cup, c = self.cups[self.full], self.coaster.get_pose().p
        p = cup.get_pose().p
        return bool(np.hypot(p[0] - c[0], p[1] - c[1]) < ON_COASTER_M and self.tilt_deg(cup) < MAX_TILT_DEG
                    and self.item_inside() and self.grippers_open())

    def oracle_info(self) -> dict:
        return {"cups": [self.box(c) for c in self.cups], "target": self.full,
                "items": [self.xyz(i) for i in self.items], "item_cup": self.item_cup,
                "cup_width": self.cup_spec.width_m, "cup_height": self.cup_spec.height_m,
                "coaster": self.box(self.coaster), "tilt_deg": self.tilt_deg(self.cups[self.full])}
