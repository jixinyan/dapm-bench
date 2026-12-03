"""C5 Dynamic adaptation: an open box holds a pile of everyday objects; the named one lies at the bottom, covered.
Take objects out (and put them down out of the way) until it shows, then put it on the plate. Taking one out lets
the others slide and may cover it again. Hard: a pile of six instead of four.

The catalog's basket (110) has slotted walls and the other plastic boxes are see-through or low, so the box is
RoboTwin's opaque ``062_plasticbox`` 2, made 1.2 times its size (23 cm square, 13 cm tall). Built on :class:`._pots.BoxPile`. The
randomness: the box's side and place, the target and where it lies, the pile's objects and their places.
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from . import V1
from ._hide import add_plate, footprint_of, table_top
from ._pots import PILE_ITEMS, BoxPile
from .base import BenchTask

PILE = {"easy": 4, "hard": 6}            # objects in the box, the target included
N_OVER = {"easy": 1, "hard": 2}          # of them, long flat ones laid over the target (a phone first)
BOX_X = (0.17, 0.21)
BOX_Y = (-0.07, -0.04)
BOX_SIZE = 1.2                           # 20 cm inside: a phone (16 cm) lies anywhere in it
PLATE_X, PLATE_Y = 0.07, -0.21               # near the middle: the box's arm reaches it without meeting the other
#: where objects taken out can be put down, (dx outwards, dy) from the box: beside it and in front of it
ASIDE = ((0.21, 0.04), (0.21, -0.07), (0.10, -0.21), (0.0, -0.22), (-0.10, -0.21))


class buried_in_basket(BenchTask, Base_Task):
    name = "buried_in_basket"
    capability = V1["buried_in_basket"]
    #: what check_success checks (the design's predicate notation)
    goal = "on(target, plate) ∧ released(left) ∧ released(right)"

    def load_actors(self):
        side = 1.0 if np.random.rand() < 0.5 else -1.0
        x, y = side * float(np.random.uniform(*BOX_X)), float(np.random.uniform(*BOX_Y))
        self.box = BoxPile(self, (x, y), size=BOX_SIZE, yaw=float(np.radians(np.random.uniform(-8, 8))))
        targets = [k for k, it in PILE_ITEMS.items() if it.role == "target"]
        self.target_model = str(np.random.choice(targets))
        tmid = int(np.random.choice(PILE_ITEMS[self.target_model].ids))
        at = tuple(float(v) for v in np.random.uniform(-0.015, 0.015, 2))
        self.target = self.box.put(0, self.target_model, tmid, at=at, turn=float(np.random.uniform(-0.06, 0.06)))
        # the phone (7.5 cm wide) covers every target; a keyboard may go on it
        sheets = ["077_phone"] + [k for k, it in PILE_ITEMS.items() if it.role == "sheet" and k != "077_phone"]
        rest = [k for k, it in PILE_ITEMS.items() if it.role != "sheet" and k != self.target_model]
        np.random.shuffle(rest)
        n_over = N_OVER[self.bench_tier]
        names = sheets[:n_over] + rest[:PILE[self.bench_tier] - 1 - n_over]
        items = [(k, int(np.random.choice(PILE_ITEMS[k].ids))) for k in names]
        self.pile = self.box.bury(items, n_over=n_over)
        add_plate(self, (-side * PLATE_X, PLATE_Y))
        self.aside = [(x + side * dx, y + dy) for dx, dy in ASIDE]
        for ax, ay in self.aside:
            self.prohibited_area.append([ax - 0.05, ay - 0.05, ax + 0.05, ay + 0.05])

    def task_instruction(self) -> str:
        return f"There is a {PILE_ITEMS[self.target_model].name} at the bottom of the box. Put it on the plate."

    def key_entity_ids(self) -> list[int]:
        return self.entity_ids(self.target)

    def passive_ok(self, px, pts_visible):
        ok, why = super().passive_ok(px, pts_visible)
        if not ok:
            return ok, why
        if not self.box.inside(self.target):
            return False, "clue:target_out_of_box"
        if not self.box.hidden(0):
            return False, "clue:target_uncovered"
        for k, a in enumerate(self.pile):
            if not self.box.inside(a, margin=-0.02):
                return False, f"clue:object_{k}_out_of_box"
        return True, "ok"

    def check_success(self) -> bool:
        return self.on_plate(self.target) and self.grippers_open()

    def oracle_info(self) -> dict:
        return {"target_name": PILE_ITEMS[self.target_model].name, "target": footprint_of(self, self.target),
                "box": self.box.oracle_info(), "reveal": self.box.reveal_info(0), "revealed": self.box.revealed(0),
                "plate": self.xyz(self.plate), "table_z": table_top(self), "aside": [list(a) for a in self.aside]}
