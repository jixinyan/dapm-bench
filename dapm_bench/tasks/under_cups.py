"""C1 Information acquisition: a small item is under one of several identical upside-down cups; lift cups to find
it and put it on the plate. Hard: more cups, and other small items under some of the others.

Built on :class:`._hide.Cups`. The randomness: the cup model, the row's depth, which cup, which item (and model),
the distractors (hard).
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from . import V1
from ._hide import SMALL_ITEMS, Cups, add_plate, choose_cover, footprint_of, raised, table_top
from .base import BenchTask

#: the cups' x across the table; the middle one stands a little nearer the robot (both arms reach it there)
ROW_X = {"easy": (-0.18, 0.0, 0.18), "hard": (-0.30, -0.15, 0.0, 0.15, 0.30)}
ROW_Y = (-0.01, 0.02)
MIDDLE_DY = -0.03
#: how many of the other cups hide a distractor (other kinds of small items)
DISTRACTORS = {"easy": 0, "hard": 2}
PLATE_XY = (0.0, -0.19)
#: where an arm can put a lifted cup down out of the way, per arm
ASIDE = {"left": (-0.22, -0.15), "right": (0.22, -0.15)}
MAX_CUP_TILT_DEG = 1.5


class under_cups(BenchTask, Base_Task):
    name = "under_cups"
    capability = V1["under_cups"]
    goal = "on(item, plate) ∧ released"

    def load_actors(self):
        xs = np.asarray(ROW_X[self.bench_tier], float)
        y0 = float(np.random.uniform(*ROW_Y))
        xys = [(float(x + np.random.uniform(-0.01, 0.01)), y0 + (MIDDLE_DY if abs(x) < 1e-6 else 0.0)
                + float(np.random.uniform(-0.01, 0.01))) for x in xs]
        self.cups = Cups(self, xys, cover=choose_cover())
        kinds = list(SMALL_ITEMS)
        self.item_kind = kinds[int(np.random.randint(len(kinds)))]
        self.target_cup = int(np.random.randint(len(xys)))
        self.item = self._put(self.target_cup, self.item_kind)
        others = [k for k in range(len(xys)) if k != self.target_cup]
        np.random.shuffle(others)
        other_kinds = [k for k in kinds if k != self.item_kind]
        self.distractors = []
        for i, cup in enumerate(others[:DISTRACTORS[self.bench_tier]]):
            self.distractors.append(self._put(cup, other_kinds[i % len(other_kinds)]))
        add_plate(self, PLATE_XY)

    def _put(self, cup: int, kind: str):
        spec = SMALL_ITEMS[kind]
        return self.cups.put(cup, spec.model, int(np.random.choice(spec.ids)), scale=spec.scale)

    def task_instruction(self) -> str:
        return f"The {SMALL_ITEMS[self.item_kind].name} is under one of the cups. Put it on the plate."

    def key_entity_ids(self) -> list[int]:
        return [i for a in [self.item, *self.distractors] for i in self.entity_ids(a)]

    def passive_ok(self, px, pts_visible):
        ok, why = super().passive_ok(px, pts_visible)
        if not ok:
            return ok, why
        for k in range(self.cups.n):
            if not self.cups.resting(k, tilt_deg=MAX_CUP_TILT_DEG, lift_m=0.003):
                return False, f"clue:cup_{k}_not_flat"
        for a in [self.item, *self.distractors]:
            if self.cups.cover_of(a) is None:
                return False, "clue:item_uncovered"
        return True, "ok"

    def check_success(self) -> bool:
        """on(item, plate) ∧ released"""
        return self.on_plate(self.item) and self.grippers_open()

    # -- what the evaluator traces ------------------------------------------------------------------------------
    def stages(self) -> dict[str, bool]:
        return {"revealed": self.cups.revealed(self.target_cup),
                "grasped": raised(self, self.item, self.cups.base_z), "placed": self.on_plate(self.item)}

    def key_positions(self) -> dict[str, list[float]]:
        return {"item": self.xyz(self.item)}

    def hider_states(self) -> dict[str, bool]:
        return self.cups.states()

    def oracle_info(self) -> dict:
        return {"target_cup": self.target_cup, "item_name": SMALL_ITEMS[self.item_kind].name,
                "item": footprint_of(self, self.item), "cups": self.cups.oracle_info(),
                "plate": self.xyz(self.plate), "table_z": table_top(self),
                "aside": {arm: list(xy) for arm, xy in ASIDE.items()}}
