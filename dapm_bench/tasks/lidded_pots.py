"""C1 Information acquisition: a food is in one of several identical kitchen pots with their lids on; lift lids to
find it and put it on the plate. Hard: four pots, and other foods in some of the others.

Built on :class:`._pots.LiddedPots` (RoboTwin's ``060_kitchenpot``, hollow, free lids) via :func:`._pots.pot_row`.
The randomness: the pot model, which places of the row hold pots (easy), the row's depth and jitter, which pot,
which food (and variant), the distractor foods (hard).
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from . import V1
from ._hide import add_plate, footprint_of, table_top
from ._pots import FOODS, kinds_that_fit, pot_row
from .base import BenchTask

N_POTS = {"easy": 3, "hard": 4}
#: how many of the other pots hold another food
DISTRACTORS = {"easy": 0, "hard": 2}
#: the plate in front of the row (0.72 of RoboTwin's 23 cm plate)
PLATE_XY = (0.0, -0.255)
PLATE_SIZE = 0.72


class lidded_pots(BenchTask, Base_Task):
    name = "lidded_pots"
    capability = V1["lidded_pots"]
    #: what check_success checks (the design's predicate notation)
    goal = "on(food, plate) ∧ released(left) ∧ released(right)"

    def load_actors(self):
        n = N_POTS[self.bench_tier]
        self.pots, self.row_x, self.aside = pot_row(self, n)
        kinds = kinds_that_fit(FOODS, self.pots.pots[0].model_id)
        np.random.shuffle(kinds)
        self.food_kind = kinds[0]
        self.target_pot = int(np.random.randint(n))
        self.food = self._put(self.target_pot, kinds[0])
        others = [k for k in range(n) if k != self.target_pot]
        np.random.shuffle(others)
        self.distractors = [self._put(pot, kinds[1 + i]) for i, pot in enumerate(others[:DISTRACTORS[self.bench_tier]])]
        add_plate(self, PLATE_XY, size=PLATE_SIZE)

    def _put(self, pot: int, kind: str):
        model, mid, scale = FOODS[kind].choose()
        return self.pots.put(pot, model, mid, scale=scale, at=tuple(np.random.uniform(-0.01, 0.01, 2)),
                             yaw=float(np.random.uniform(-np.pi, np.pi)))

    def task_instruction(self) -> str:
        return f"One of the pots has {FOODS[self.food_kind].a_name} in it. Put it on the plate."

    def key_entity_ids(self) -> list[int]:
        return [i for a in [self.food, *self.distractors] for i in self.entity_ids(a)]

    def passive_ok(self, px, pts_visible):
        ok, why = super().passive_ok(px, pts_visible)
        if not ok:
            return ok, why
        for k, pot in enumerate(self.pots.pots):
            if not pot.lid_on():
                return False, f"clue:lid_{k}_not_on"
        for a in [self.food, *self.distractors]:
            if self.pots.slot_of(a) is None:
                return False, "clue:food_outside"
        return True, "ok"

    def check_success(self) -> bool:
        return self.on_plate(self.food) and self.grippers_open()

    def oracle_info(self) -> dict:
        return {"target_pot": self.target_pot, "food_name": FOODS[self.food_kind].name,
                "food": footprint_of(self, self.food), "pots": self.pots.oracle_info(), "aside": self.aside,
                "plate": self.xyz(self.plate), "table_z": table_top(self)}
