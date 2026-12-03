"""C7 spatial coordination of the two arms: two drawers stand open, one in a cabinet on each side, with batteries
of different kinds lying in both; take out the one the instruction describes. It lies in one drawer only, and the two
drawers look alike from the head camera (pulled out to the same stop, their insides hidden by their high front
panels), so nothing at the start says which drawer holds it (demo v0.2: in v0.1 a single drawer stood open, which
pointed at the batteries). The insides are seen only from close above, and the arm reaching in hides its drawer from
its own wrist camera, so the other arm must look in from above while the first reaches, without getting in its way.

RoboTwin's 036_cabinet at its own size (:class:`._cabinet.CabinetTask`), one cabinet on each side of the table, the
middle drawer of each pulled out to its stop; the batteries (RoboTwin's 061_battery, five models that look different)
lie close behind each drawer's front panel, which hides them from the head camera. Each drawer holds three: one
across its middle, 5.3 cm behind the front panel (a gripper taking a battery from the side of this drawer would land
its 17 cm wide palm on the drawer's 10 cm high side wall; a second one further back, as in v0.1, shows over the front
panel in most layouts), and one along each side wall. The described battery is the middle one of its drawer; the
other drawer holds batteries of the other kinds only. Easy: the other drawer's middle battery looks clearly
different; hard: it is the target's look-alike (the two black-and-yellow ones, yellow tip or yellow bands).
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from . import V1
from ._cabinet import MODEL_TRAVEL, CabinetTask
from .base import BenchTask

BATTERY = "061_battery"
#: battery models -> what tells each from the others (RoboTwin's descriptions of the models)
LOOKS = {0: "black battery with the yellow tip", 1: "blue battery", 2: "yellow and green battery",
         3: "black battery with the yellow bands", 5: "yellow battery with the white label"}
#: their raw mesh is 1.9 m long (no scale in the model_data): 0.026 makes them 5 cm (2.2 cm across)
BATTERY_K = 0.026
#: where they lie (fractions of the inside's x and y extent; low y = the front). One across the drawer's middle
#: (a gripper closes on a battery's ends there, its palm between the side walls), 5.3 cm behind the front panel (a
#: gripper tilted to reach over the panel leans towards it); the others along a side wall, clear of the fingers.
#: All close enough behind the front panel that it hides them from the head camera (v0.1's second middle battery,
#: 4.9 cm further back at 0.52, showed over the panel in most two-drawer layouts: 2 of 80 easy seeds passed)
MIDDLE = (0.5, 0.27)
SIDES = (0.08, 0.92)
SIDE_Y = (0.15, 0.35)
#: the look-alike pair: black with the yellow tip, black with the yellow bands
LOOKALIKE = {0: 3, 3: 0}
JITTER = 0.01
DRAWER = 1                                   # the middle one


class in_drawer_pick(CabinetTask, BenchTask, Base_Task):
    name = "in_drawer_pick"
    capability = V1["in_drawer_pick"]
    goal = "on(target, plate) ∧ inside(others, their drawers) ∧ released"
    CABINET_SIZE = 1.0
    #: the model's own slide: further out, the drawer would reach the arm's gripper at home
    CABINET_TRAVEL = MODEL_TRAVEL
    CABINET_X = (0.22, 0.24)
    CABINET_Y = (0.15, 0.17)

    def load_actors(self):
        self.build_cabinets((-1.0, 1.0))
        self.drawers = [(0, DRAWER), (1, DRAWER)]
        for place in self.drawers:
            self.open_drawer(place)
        self.drawer = self.drawers[int(np.random.randint(2))]
        other = next(p for p in self.drawers if p != self.drawer)
        if self.hard:
            self.target_id = int(np.random.choice(list(LOOKALIKE)))
            rival = LOOKALIKE[self.target_id]
        else:
            self.target_id = int(np.random.choice(list(LOOKS)))
            rival = int(np.random.choice([i for i in LOOKS if i not in (self.target_id, LOOKALIKE.get(self.target_id))]))
        mine = [self.target_id] + [int(i) for i in np.random.permutation([i for i in LOOKS if i != self.target_id])[:2]]
        theirs = [rival] + [int(i) for i in np.random.permutation([i for i in LOOKS if i not in (self.target_id, rival)])[:2]]
        self.batteries, self.ids, self.battery_places = [], [], []
        self.target = self._lay_out(self.drawer, mine)[0]
        self._lay_out(other, theirs)
        self.add_front_plate()

    def _lay_out(self, place, ids) -> list:
        """Batteries of kinds ``ids`` in drawer ``place``: the first across its middle, the others along its side
        walls."""
        sides = [SIDES[int(i)] for i in np.random.permutation(2)]
        spots = [MIDDLE] + [(sides[k], float(np.random.uniform(*SIDE_Y))) for k in range(len(ids) - 1)]
        laid = []
        for i, (mid, spot) in enumerate(zip(ids, spots)):
            at = (spot[0] + float(np.random.uniform(-JITTER, JITTER)), spot[1] + float(np.random.uniform(-JITTER, JITTER)))
            laid.append(self.put_in(place, BATTERY, mid, BATTERY_K, at, long_along="x" if i == 0 else "y"))
        self.batteries += laid
        self.ids += list(ids)
        self.battery_places += [place] * len(ids)
        return laid

    def task_instruction(self) -> str:
        return (f"Take the {LOOKS[self.target_id]} out of the drawers and put it on the plate. Leave the other "
                f"batteries in their drawers.")

    def key_entity_ids(self) -> list[int]:
        return [i for b in self.batteries for i in self.entity_ids(b)]

    def check_success(self) -> bool:
        others_home = all(self.where(b) == p for b, p in zip(self.batteries, self.battery_places) if b is not self.target)
        return self.on_plate(self.target) and others_home and self.grippers_open()

    def stages(self) -> dict[str, bool]:
        return {"taken_out": self.where(self.target) is None, "placed": self.on_plate(self.target)}

    def key_positions(self) -> dict[str, list[float]]:
        return {"target": self.xyz(self.target)}

    def oracle_info(self) -> dict:
        return {**self.cabinets_info(), "drawer": list(self.drawer), "drawers": [list(p) for p in self.drawers],
                "target": self.box(self.target),
                "batteries": [self.box(b) for b in self.batteries], "target_index": self.batteries.index(self.target)}
