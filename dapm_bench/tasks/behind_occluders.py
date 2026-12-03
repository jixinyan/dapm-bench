"""Information acquisition: a small item stands hidden right behind one of a row of tall books; find it and put it
on the plate.

The row is :class:`._occluders.OccluderRow` (RoboTwin's books stood on edge). Easy: three books with gaps a wrist
camera can look between (or over). Hard: four books almost touching, so looking between them is not possible: look
over the row, or lift a book away (one arm can, without disturbing its neighbours: the oracle does). The item is
flush against its book's back, so taking it needs that book moved too.

Randomness: the row (depth, book models and widths, gaps), which book hides the item, where along it, the item.
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from ._occluders import BOOKS, OccluderRow
from ._scene import MODEL_IDS, SMALL, footprint
from .base import BenchTask

ITEMS = {k: SMALL[k] for k in ("107_soap", "081_playingcards", "073_rubikscube", "112_tea-box", "006_hamburg")}


class behind_occluders(BenchTask, Base_Task):
    name = "behind_occluders"
    capability = "info_acquisition"
    goal = "on(item, plate) ∧ released"

    # -- the task's parameters (a generator varies these) ----------------------------------------------------
    N_BOOKS = {"easy": 3, "hard": 4}
    #: the gap between neighbouring books (m): wide enough to look between, or not
    GAP = {"easy": (0.06, 0.09), "hard": (0.008, 0.014)}
    REVEAL = {"easy": "look", "hard": "move"}
    WIDTH = (0.12, 0.15)
    #: the row's front face (y) and its centre (x)
    ROW_Y = (-0.08, -0.06)
    ROW_X = (-0.03, 0.03)
    PLATE = (0.0, -0.25)
    #: where a moved book is set down (x, each side; y): beside the plate, clear of the row
    PARK = (0.33, -0.17)

    def load_actors(self):
        tier = self.bench_tier
        n = self.N_BOOKS[tier]
        widths = np.random.uniform(*self.WIDTH, n)
        ids = np.random.choice(list(BOOKS), n)
        gap = float(np.random.uniform(*self.GAP[tier]))
        self.row = OccluderRow(self, n, float(np.random.uniform(*self.ROW_X)), float(np.random.uniform(*self.ROW_Y)),
                               gap, widths, ids, reveal=self.REVEAL[tier])
        for b in self.row.books:
            self.prohibit(b, padding=0.03)
        self.slot = int(np.random.randint(n))
        self.item_model = str(np.random.choice(list(ITEMS)))
        self.item_name = ITEMS[self.item_model]
        mid = int(np.random.choice(MODEL_IDS[self.item_model]))
        room = float(widths[self.slot]) / 2 - max(footprint(self.item_model, mid)[:2]) / 2 - 0.02
        self.item = self.row.put(self.slot, self.item_model, mid, dx=float(np.random.uniform(-1, 1) * max(room, 0.0)))
        lo = min(b["min"][0] for b in map(self.box, self.row.books))
        hi = max(b["max"][0] for b in map(self.box, self.row.books))
        front = min(b["min"][1] for b in map(self.box, self.row.books))
        # behind the row, where the item is, and in front of it, where books are set down and the arms work
        self.prohibited_area.append([lo - 0.03, front - 0.2, hi + 0.03, front + 0.2])
        for side in (-1, 1):
            self.prohibited_area.append([side * self.PARK[0] - 0.11, self.PARK[1] - 0.06,
                                         side * self.PARK[0] + 0.11, self.PARK[1] + 0.06])
        self.add_plate(self.PLATE)
        self._settled = False

    def on_step(self, sim_time: float, dt: float) -> None:
        if not self._settled:
            self.row.freeze_start()
            self._settled = True

    def task_instruction(self) -> str:
        return f"There is a {self.item_name} hidden behind one of the books. Put it on the plate."

    def key_entity_ids(self) -> list[int]:
        return self.entity_ids(self.item)

    def passive_ok(self, px, pts_visible):
        ok, why = super().passive_ok(px, pts_visible)
        if not ok:
            return ok, why
        for k in range(len(self.row.books)):
            if not self.row.standing(k):
                return False, f"clue:book {k} not standing"
        return True, "ok"

    # -- what the evaluator traces ----------------------------------------------------------------------
    def stages(self) -> dict[str, bool]:
        table = self.box(self.plate)["min"][2]
        return {"revealed": self.row.revealed(self.slot), "grasped": self.box(self.item)["min"][2] > table + 0.04,
                "placed": self.on_plate(self.item)}

    def key_positions(self) -> dict[str, list[float]]:
        return {"item": self.xyz(self.item)}

    def hider_states(self) -> dict[str, bool]:
        return {f"book {k}": self.row.revealed(k) for k in range(len(self.row.books))}

    def oracle_info(self) -> dict:
        return {**self.row.oracle(), "slot": self.slot, "item": self.box(self.item),
                "reveal": self.row.reveal_info(self.slot), "plate": self.box(self.plate),
                "park": [self.PARK[0], self.PARK[1]]}

    def check_success(self) -> bool:
        return self.on_plate(self.item) and self.grippers_open()
