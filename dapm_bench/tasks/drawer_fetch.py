"""C1 information acquisition: the named item is in one of the cabinet's closed drawers; open drawers until it is
found, take it out and put it on the plate.

RoboTwin's 036_cabinet (three drawers; :class:`._cabinet.Cabinet`) at 0.7 of its size, so that an arm reaches into
its top drawer from above. Easy: one cabinet (3 drawers), the other drawers empty. Hard: two cabinets side by
side (6 drawers), two other drawers holding items of other kinds. The item's drawer is uniform: no drawer is a
likelier place for any of the items.
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from . import V1
from ._cabinet import CabinetTask, make_upright, rel_scale
from .base import BenchTask

#: items: model -> (how the instruction calls it, model ids, size relative to the model_data's, standing upright
#: (else lying flat), both with their long side along the pull). Remotes 0, 1, 3, 4 are too thin (1.4 cm once
#: shrunk) to grasp lying in a drawer, glue 0-2 and 4 too thick; remotes and glue are shrunk to fit a drawer
#: (13.8 cm inside); batteries have no scale in their model_data (their raw mesh is 1.9 m long)
ITEMS = {
    "048_stapler": ("stapler", (0, 1, 2, 3, 4, 5, 6), 1.0, True),
    "079_remotecontrol": ("remote control", (2, 5, 6), 0.6, False),
    "095_glue": ("glue stick", (5, 6), 0.7, False),
    "061_battery": ("battery", (0, 1, 3, 5), 0.036, False),
}
#: where in a drawer an item lies (fractions of the inside's x and y extent; low y = the front)
#: (the middle across: the fingers need the room on both sides)
AT_X, AT_Y = (0.47, 0.53), (0.1, 0.4)
N_OTHERS = {"easy": 0, "hard": 2}


class drawer_fetch(CabinetTask, BenchTask, Base_Task):
    name = "drawer_fetch"
    capability = V1["drawer_fetch"]
    goal = "on(item, plate) ∧ released"

    def load_actors(self):
        self.build_cabinets((-1.0, 1.0) if self.hard else (float(np.random.choice([-1.0, 1.0])),))
        places = self.places()
        order = np.random.permutation(len(places))
        names = list(ITEMS)
        self.item_model = str(np.random.choice(names))
        self.item_name = ITEMS[self.item_model][0]
        self.target = places[int(order[0])]
        self.item = self._put(self.target, self.item_model)
        rest = [m for m in names if m != self.item_model]
        self.others = [self._put(places[int(k)], rest[int(m)])
                       for k, m in zip(order[1:1 + N_OTHERS[self.bench_tier]], np.random.permutation(len(rest)))]
        self.add_front_plate()

    def _put(self, place, model: str):
        _, ids, k, upright = ITEMS[model]
        mid = int(np.random.choice(ids))
        at = (float(np.random.uniform(*AT_X)), float(np.random.uniform(*AT_Y)))
        # RoboTwin stands a stapler with its length along model z: a quarter turn lays that along the pull (y)
        make = make_upright(self, model, mid, scale=rel_scale(model, mid, k), yaw=np.pi / 2) if upright else None
        return self.put_in(place, model, mid, k, at, make=make)

    def task_instruction(self) -> str:
        where = "one of the cabinets" if len(self.cabinets) > 1 else "the cabinet"
        return f"Take the {self.item_name} out of {where} and put it on the plate."

    def key_entity_ids(self) -> list[int]:
        return [i for a in [self.item, *self.others] for i in self.entity_ids(a)]

    def check_success(self) -> bool:
        return self.on_plate(self.item) and self.grippers_open()

    def stages(self) -> dict[str, bool]:
        cab, d = self.cabinets[self.target[0]], self.target[1]
        return {"revealed": cab.revealed(d), "taken_out": self.where(self.item) is None, "placed": self.on_plate(self.item)}

    def key_positions(self) -> dict[str, list[float]]:
        return {"item": self.xyz(self.item)}

    def oracle_info(self) -> dict:
        return {**self.cabinets_info(), "target": list(self.target), "item_model": self.item_model,
                "item": self.box(self.item)}
