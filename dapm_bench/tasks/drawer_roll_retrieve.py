"""C5 dynamic occlusion and change of state: a round item lies in a closed drawer; pulling the drawer makes it
roll, and it comes to rest somewhere unknown, seen only by looking into the drawer from above.

RoboTwin's 036_cabinet at 0.9 of its size (:class:`._cabinet.CabinetTask`; 18 cm wide drawers with 9 cm walls, so
that a gripper straddles a round item that rolled anywhere along the middle), the item in the middle or the bottom
drawer (the top one is out of reach from above). The item (an apple 035 or a table-tennis ball 027, with a sphere for
its collision shape so that it rolls) lies in the back half of the closed drawer; a pull leaves it behind (it rolls
to the back wall) and the stop sends it rolling forward. Easy: the instruction names the drawer. Hard: the other
drawer holds a look-alike (the other apple, the other ball), only the description tells which, and the
instruction names no drawer: open one, look, and if it holds the look-alike, shut it and open the other (two
round items in one drawer leave no room for the robot's fingers, 3.7 cm thick each, between them or beside a
wall).
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from . import V1
from ._cabinet import MODEL_TRAVEL, REVEALED_FRACTION, CabinetTask, make_round, rel_scale
from .base import BenchTask

#: round items: (model, id, size relative to the model_data's, name alone, name beside its look-alike). The
#: table-tennis balls have no scale in their model_data (2.2 m raw): 0.019 makes them 4 cm
ROUND = (("035_apple", 0, 0.8, "apple", "bigger apple"), ("035_apple", 1, 0.8, "apple", "smaller apple"),
         ("027_table-tennis", 0, 0.019, "table-tennis ball", "gray ball"),
         ("027_table-tennis", 1, 0.019, "table-tennis ball", "orange ball"))
#: where the item starts (fractions of the inside's x and y extent): the back half, along the middle across, where
#: the gripper's palm (17.4 cm wide) fits between the drawer's side walls when it reaches down to the item
AT_X, AT_Y = (0.46, 0.54), (0.65, 0.95)
DRAWERS = (1, 2)


class drawer_roll_retrieve(CabinetTask, BenchTask, Base_Task):
    name = "drawer_roll_retrieve"
    capability = V1["drawer_roll_retrieve"]
    goal = "on(item, plate) ∧ released"
    #: 9/10 of its own size: the drawers' side walls (9 cm) stay below the palm of a gripper reaching down to a
    #: round item, and the middle drawer's front panel low enough to reach over from above
    CABINET_SIZE = 0.9
    #: the model's own slide: further out, a drawer this size would reach the arm's gripper at home
    CABINET_TRAVEL = MODEL_TRAVEL
    CABINET_X = (0.15, 0.17)
    CABINET_Y = (0.08, 0.10)
    #: the plate (16.5 cm) off the drawer's pull-out lane, which comes out to y ~ -0.2
    PLATE_SIDE_X, PLATE_Y, PLATE_SCALE = (0.03, 0.07), -0.265, 0.018

    def load_actors(self):
        self.build_cabinets((float(np.random.choice([-1.0, 1.0])),))
        drawers = [int(d) for d in np.random.permutation(DRAWERS)]
        self.target = (0, drawers[0])
        k = int(np.random.randint(len(ROUND)))
        self.item_key = ROUND[k]
        self.item_name = ROUND[k][4] if self.hard else ROUND[k][3]
        self.item = self._put(self.target, ROUND[k])
        self.others = []
        if self.hard:
            mate = [r for r in ROUND if r[0] == ROUND[k][0] and r != ROUND[k]][0]
            self.others.append(self._put((0, drawers[1]), mate))
        self.add_front_plate()
        self._holding = drawers if self.hard else drawers[:1]
        self._pulled: set[int] = set()
        self._rolled = False

    def _put(self, place, key):
        model, mid, k = key[:3]
        at = (float(np.random.uniform(*AT_X)), float(np.random.uniform(*AT_Y)))
        return self.put_in(place, model, mid, make=make_round(self, model, mid, rel_scale(model, mid, k)), at=at)

    def on_step(self, sim_time: float, dt: float) -> None:
        # a pulled drawer that holds a round item: the item rolled (a change the robot caused, out of sight)
        for d in self._holding:
            if d not in self._pulled and self.cabinets[0].open_fraction(d) > REVEALED_FRACTION:
                self._pulled.add(d)
                self.note_change("drawer_pulled", place=[0, d])
        self._rolled = self.target[1] in self._pulled

    def task_instruction(self) -> str:
        where = "the cabinet" if self.hard else f"the {self.place_name(self.target)}"
        return f"Take the {self.item_name} out of {where} and put it on the plate."

    def key_entity_ids(self) -> list[int]:
        return [i for a in [self.item, *self.others] for i in self.entity_ids(a)]

    def check_success(self) -> bool:
        return self.on_plate(self.item) and self.grippers_open()

    def stages(self) -> dict[str, bool]:
        return {"revealed": self.cabinets[0].revealed(self.target[1]), "taken_out": self.where(self.item) is None,
                "placed": self.on_plate(self.item)}

    def key_positions(self) -> dict[str, list[float]]:
        return {"item": self.xyz(self.item)}

    def oracle_info(self) -> dict:
        return {**self.cabinets_info(), "target": list(self.target), "item": self.box(self.item),
                "others": [self.box(a) for a in self.others]}
