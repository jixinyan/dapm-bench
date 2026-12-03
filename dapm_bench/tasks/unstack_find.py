"""C5 Dynamic adaptation: a small item is under a stack of identical upside-down cups, each set over the upturned
bottom of the one below; take the cups off from the top until it shows, and put it on the plate. Lifting a cup
lower down drags or knocks over the ones above. Hard: four smaller cups.

The catalog's upside-down 002 bowls offer nothing to grasp on their upturned foot (a 2-3 mm ring that flares at
once into the body) and nest too closely to hide anything between them; the cups of ``_hide.COVERS`` (graspable
upturned bottoms, tapered so that one set over another rests on its edge with room above it) keep the task.
Built on :class:`._pots.CupStack`. The item lies under the bottom cup: between two nested cups, the fingers that
hold the upper cup (round its tapered wall, the only grasp it does not slip out of) pinch the item through the
thin wall, and it was carried off with the cup and flung off the table. The randomness: the cups' size, the
stack's place, which item (and model).
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from . import V1
from ._hide import SMALL_ITEMS, SmallItem, add_plate, footprint_of, table_top
from ._pots import CupStack
from ._scene import model_size_raw
from .base import BenchTask

N_CUPS = {"easy": 3, "hard": 4}
#: the stack stands on one side of the table, near the robot; the plate on the other side
STACK_X = (0.16, 0.24)
STACK_Y = (-0.12, -0.08)
PLATE_X = 0.12
PLATE_Y = -0.2
#: where cups taken off the stack can be put down: (dx outwards, dy) from the stack, beside it and nearer the
#: robot, 10 cm apart
ASIDE = ((0.11, 0.0), (0.10, -0.11), (0.0, -0.14), (-0.10, -0.12))
#: the slots an item may lie in (see above) and how many other items lie in the other ones
ITEM_SLOTS = (0,)
DISTRACTORS = {"easy": 0, "hard": 0}
#: an item's collision shape reaches this much farther from the column's axis than its model size says
REACH_ALLOWANCE = 1.25
#: the items the stack hides: ``_hide.SMALL_ITEMS``, the battery and the toy car made smaller (3.6 and 3.7 cm
#: long) so that they clear the narrowest part of the cup over them (at their usual size they touched its wall,
#: were wedged, carried off with the cup and flung off the table)
ITEMS = {**SMALL_ITEMS,
         "061_battery": SmallItem("061_battery", (0, 5), "battery", "batteries", 0.019),
         "057_toycar": SmallItem("057_toycar", (1, 3), "toy car", "toy cars", 0.019)}
#: the cup of the stack (``_pots.NEST_DEPTH``: the only one that nests deep enough to stand steady) and its size
STACK_COVER = ("021_cup", 0)
SIZE = {"easy": (0.95, 1.05), "hard": (0.88, 0.95)}     # the hard stack is taller: smaller cups keep it in reach


class unstack_find(BenchTask, Base_Task):
    name = "unstack_find"
    capability = V1["unstack_find"]
    #: what check_success checks (the design's predicate notation)
    goal = "on(item, plate) ∧ released(left) ∧ released(right)"

    def load_actors(self):
        side = 1.0 if np.random.rand() < 0.5 else -1.0
        x = side * float(np.random.uniform(*STACK_X))
        y = float(np.random.uniform(*STACK_Y))
        self.stack = CupStack(self, (x, y), N_CUPS[self.bench_tier], cover=STACK_COVER,
                              size=float(np.random.uniform(*SIZE[self.bench_tier])))
        n = self.stack.n
        slots = [k for k in ITEM_SLOTS if k < n and self._fitting(k)]
        self.target_slot = int(slots[int(np.random.randint(len(slots)))])
        choices = self._fitting(self.target_slot)
        self.item_kind, mid = choices[int(np.random.randint(len(choices)))]
        self.item = self._put(self.target_slot, self.item_kind, mid)
        others = [k for k in ITEM_SLOTS if k < n and k != self.target_slot]
        np.random.shuffle(others)
        self.distractors = []
        for slot in others[:DISTRACTORS[self.bench_tier]]:
            choices = [c for c in self._fitting(slot) if c[0] != self.item_kind]
            if choices:
                kind, mid = choices[int(np.random.randint(len(choices)))]
                self.distractors.append(self._put(slot, kind, mid))
        add_plate(self, (-side * PLATE_X, PLATE_Y))
        self.aside = [(x + side * dx, y + dy) for dx, dy in ASIDE[:n]]
        for ax, ay in self.aside:
            self.prohibited_area.append([ax - 0.06, ay - 0.06, ax + 0.06, ay + 0.06])

    def _fitting(self, slot: int) -> list[tuple[str, int]]:
        """(kind, model id) of the small items that fit in a slot of the stack, standing as RoboTwin stands them."""
        out = []
        for kind, spec in ITEMS.items():
            for mid in spec.ids:
                e = model_size_raw(spec.model, mid) * spec.scale        # model x, y (up), z
                if self.stack.fits(slot, REACH_ALLOWANCE * 0.5 * float(np.hypot(e[0], e[2])), float(e[1])):
                    out.append((kind, int(mid)))
        return out

    def _put(self, slot: int, kind: str, mid: int):
        spec = ITEMS[kind]
        return self.stack.put(slot, spec.model, mid, scale=spec.scale)

    def setup_demo(self, bench_tier: str = "easy", **kw):
        super().setup_demo(bench_tier=bench_tier, **kw)
        self.stack.remember_home()          # after RoboTwin's stability check has let the stack settle

    def task_instruction(self) -> str:
        return f"There is a {ITEMS[self.item_kind].name} under the stacked cups. Put it on the plate."

    def key_entity_ids(self) -> list[int]:
        return [i for a in [self.item, *self.distractors] for i in self.entity_ids(a)]

    def passive_ok(self, px, pts_visible):
        ok, why = super().passive_ok(px, pts_visible)
        if not ok:
            return ok, why
        for k in range(self.stack.n):
            if self.stack.tilt_deg(k) > 2.0:
                return False, f"clue:cup_{k}_tilted"
        for a in [self.item, *self.distractors]:
            if self.stack.cover_of(a) is None:
                return False, "clue:item_uncovered"
        return True, "ok"

    def check_success(self) -> bool:
        return self.on_plate(self.item) and self.grippers_open()

    def oracle_info(self) -> dict:
        return {"target_slot": self.target_slot, "item_name": ITEMS[self.item_kind].name,
                "item": footprint_of(self, self.item), "cups": self.stack.oracle_info(),
                "reveal": self.stack.reveal_info(self.target_slot), "revealed": self.stack.revealed(self.target_slot),
                "plate": self.xyz(self.plate), "table_z": table_top(self), "aside": [list(a) for a in self.aside],
                "cup_height": self.stack.height, "nest_depth": self.stack.nest_depth()}
