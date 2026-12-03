"""C2 Objects and comparison: identical kitchen pots with their lids on each hold a different kind of thing; one more
thing stands on the table. Put it into the pot that holds the same kind of thing. The instruction does not name
it: the robot must see what it is, look into the pots (lift the lids) and compare. Hard: four pots of close kinds
(round fruits; the apple may be red or green), so telling the kinds apart needs a close look.

Built on :class:`._pots.LiddedPots` via :func:`._pots.pot_row` (the catalog's alternative, upside-down bowls, has
nothing to grasp on its upturned foot). The randomness: the pot model and places, the kinds in the pots and their
variants, which kind the loose thing is (another variant of it where there is one), where it stands.
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from . import V1
from ._hide import footprint_of, make_item, table_top
from ._pots import FOODS, GOOD_MODELS, THINGS, kinds_that_fit, pot_row, steady
from .base import BenchTask

N_POTS = {"easy": 3, "hard": 4}
#: easy: kinds far apart; hard: round fruits only
POOLS = {"easy": {"apple": FOODS["apple"], "bread": FOODS["bread"], **THINGS},
         "hard": {k: FOODS[k] for k in ("apple", "orange", "lemon", "peach", "pear")}}
#: the loose thing stands in front of the row's middle, where both arms reach it
LOOSE_X = (-0.04, 0.04)
LOOSE_Y = (-0.24, -0.21)


class match_category(BenchTask, Base_Task):
    name = "match_category"
    capability = V1["match_category"]
    #: what check_success checks (the design's predicate notation)
    goal = "inside(loose, pot[target_pot]) ∧ released(left) ∧ released(right)"

    def load_actors(self):
        n = N_POTS[self.bench_tier]
        pool = POOLS[self.bench_tier]
        self.pots, self.row_x, self.aside = pot_row(self, n, models=[m for m in GOOD_MODELS
                                                                    if len(kinds_that_fit(pool, m)) >= n])
        kinds = kinds_that_fit(pool, self.pots.pots[0].model_id)
        np.random.shuffle(kinds)
        self.kinds = kinds[:n]                      # pot k holds a thing of kinds[k]
        self.contents, used = [], []
        for k, kind in enumerate(self.kinds):
            variant = pool[kind].choose()
            used.append(variant)
            model, mid, scale = variant
            self.contents.append(self.pots.put(k, model, mid, scale=scale, at=tuple(np.random.uniform(-0.02, 0.02, 2)),
                                               yaw=float(np.random.uniform(-np.pi, np.pi))))
        self.target_pot = int(np.random.randint(n))
        self.kind = self.kinds[self.target_pot]
        model, mid, scale = pool[self.kind].choose(exclude=[used[self.target_pot]])
        xy = (float(np.random.uniform(*LOOSE_X)), float(np.random.uniform(*LOOSE_Y)))
        self.loose = make_item(self, model, mid, scale=scale, yaw=float(np.random.uniform(-np.pi, np.pi)), xy=xy,
                               lift=0.001)
        steady(self.loose, model)
        self.prohibit(self.loose, padding=0.04)

    def task_instruction(self) -> str:
        return ("Each pot holds a different kind of thing. Put the thing that stands on the table in front of the "
                "pots into the pot that holds the same kind of thing.")

    def key_entity_ids(self) -> list[int]:
        return [i for a in self.contents for i in self.entity_ids(a)]

    def passive_ok(self, px, pts_visible):
        ok, why = super().passive_ok(px, pts_visible)
        if not ok:
            return ok, why
        for k, pot in enumerate(self.pots.pots):
            if not pot.lid_on():
                return False, f"clue:lid_{k}_not_on"
        for a in self.contents:
            if self.pots.slot_of(a) is None:
                return False, "clue:content_outside"
        return True, "ok"

    def check_success(self) -> bool:
        return bool(self.pots.pots[self.target_pot].holds(self.loose, z_tol=0.03) and self.grippers_open())

    def oracle_info(self) -> dict:
        return {"target_pot": self.target_pot, "kind": self.kind, "kinds": list(self.kinds),
                "loose": footprint_of(self, self.loose), "pots": self.pots.oracle_info(), "aside": self.aside,
                "table_z": table_top(self)}
