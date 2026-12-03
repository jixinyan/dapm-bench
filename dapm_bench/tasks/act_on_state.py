"""P2 act to perceive, F2.2 Reveal-and-judge (T19 ``act_on_state``): what to do with an item depends on the state of
a lidded pot, and only lifting the lid shows it. The pot is empty or holds a small item (50 / 50). If it is empty,
the item goes into it and the lid back on; otherwise the item goes on the plate and what the pot holds stays in it.

Easy: one pot (left or right of the middle), the occupant a small everyday item (:data:`._scene.SMALL`). Hard: two
identical pots side by side, the target named by its place ("the left pot", from the robot's side); the occupant is
a look-alike of the item (another apple), and the other pot is always in the other state, so a look into the wrong
pot leads to the wrong action.

Built on :class:`._pots.LiddedPots` (RoboTwin's ``060_kitchenpot``, hollow, free lids). The item is RoboTwin's
``035_apple``: the pot models are those whose free height (:meth:`._pots.Pot.free_height`) holds it lying any way up
under the closed lid (:data:`ROOM` to spare) and whose knob a gripper holds (:data:`SLIPPERY_KNOBS`: that leaves the
stock pot, model 4). The item and the plate stand in front of the row's middle, where both arms reach them; a lid
taken off can be put down beside its pot (``aside``). The randomness: the places, the row's depth and jitter, the
pots' turn, which pot (hard), the hidden state, the item's variant and spot, the occupant (kind, variant, spot in the
pot), which side of the middle the item and the plate take.
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from . import V1
from ._hide import add_plate, footprint_of, make_item, table_top
from ._pots import FOODS, GOOD_MODELS, MODELS, ROW_X, ROW_Y, LiddedPots, steady
from ._scene import MODEL_IDS, SMALL, footprint, model_size
from .base import BenchTask

#: the item to place: RoboTwin's apple (both models), what the instruction calls it
ITEM = "035_apple"
ITEM_IDS = (0, 1)
ITEM_NAME = "apple"
#: free height kept above the item's largest extent under the closed lid (it may land any way up when put in)
ROOM = 0.015
#: the pots' places: the two inner ones of _pots.ROW_X (easy one of them, hard both). Each arm reaches its pot's knob
#: straight down there, and the other arm reaches over the pot to look in (at an outer place the near arm had to look
#: in itself from the edge of its reach, and could not carry the item there at every grasp yaw)
PLACES = (ROW_X[1], ROW_X[2])
#: where a lid taken off goes down: beside its pot, on the outer side (the front row holds the item and the plate)
ASIDE = {ROW_X[1]: (-0.34, -0.06), ROW_X[2]: (0.34, -0.06)}
#: the item and the plate (0.72 of RoboTwin's 23 cm plate) side by side in front of the row's middle, either way
ITEM_DX = (0.065, 0.085)
ITEM_Y = (-0.26, -0.235)
PLATE_DX = 0.09
PLATE_Y = -0.255
PLATE_SIZE = 0.72
#: the gaps kept round an occupant in a pot: under the lid, and to the wall
OCCUPANT_ROOM = (0.01, 0.008)


def item_extent() -> float:
    """The item's largest extent (m) over its models."""
    return float(max(model_size(ITEM, mid).max() for mid in ITEM_IDS))


#: pot models left out although the item fits: 1's knob is a low dome, and a straight-down grasp of it (the pads
#: 1 mm under its top) missed or slipped as the lid rose in 3 of 5 tries by the right arm (the task would test the
#: grasp, not what is seen)
SLIPPERY_KNOBS = (1,)


def fitting_models() -> list[int]:
    """The pot models whose closed lid leaves the item ROOM under it, lying any way up, and whose knob holds."""
    need = item_extent() + ROOM
    return [m for m in GOOD_MODELS if MODELS[m].lid_bottom - MODELS[m].floor >= need and m not in SLIPPERY_KNOBS]


class act_on_state(BenchTask, Base_Task):
    name = "act_on_state"
    capability = V1["act_on_state"]
    #: what check_success checks (the design's predicate notation)
    goal = ("(empty ∧ inside(item, pot) ∧ covered(pot) ∨ occupied ∧ on(item, plate) ∧ untouched(contents)) "
            "∧ released(left) ∧ released(right)")

    def load_actors(self):
        places = list(PLACES)
        if not self.hard:
            places = [places[int(np.random.randint(len(places)))]]
        y0 = float(np.random.uniform(*ROW_Y))
        spots = [(x + float(np.random.uniform(-0.01, 0.01)), y0 + float(np.random.uniform(-0.01, 0.01)))
                 for x in places]
        models = fitting_models()
        mid = int(np.random.choice(models))
        yaws = np.radians(np.random.uniform(-12.0, 12.0, len(spots)))
        self.pots = LiddedPots(self, spots, mid, yaws)
        self.aside = [list(ASIDE[x]) for x in places]
        for pot, (ax, ay) in zip(self.pots.pots, self.aside):
            r = pot.m.lid_r * pot.size + 0.02
            self.prohibited_area.append([ax - r, ay - r, ax + r, ay + r])
        # the hidden state, and which pot it is about
        self.occupied = bool(np.random.randint(2))
        self.target_pot = int(np.random.randint(len(spots)))
        self.side = None if not self.hard else ("left" if self.target_pot == 0 else "right")
        # the item, then what the pots hold (hard: the other pot in the other state)
        item_mid = int(np.random.choice(ITEM_IDS))
        pot = self.pots.pots[self.target_pot]
        assert pot.free_height() >= item_extent() + ROOM, "the item must fit under the closed lid"
        self.contents, self.other_contents = [], []
        if self.occupied:
            self.contents.append(self._occupy(self.target_pot, (ITEM, item_mid, None)))
        elif self.hard:
            self.other_contents.append(self._occupy(1 - self.target_pot, (ITEM, item_mid, None)))
        s = 1.0 if np.random.randint(2) else -1.0
        xy = (s * float(np.random.uniform(*ITEM_DX)), float(np.random.uniform(*ITEM_Y)))
        self.item = make_item(self, ITEM, item_mid, yaw=float(np.random.uniform(-np.pi, np.pi)), xy=xy, lift=0.001)
        steady(self.item, ITEM)
        self.prohibit(self.item, padding=0.04)
        add_plate(self, (-s * PLATE_DX + float(np.random.uniform(-0.01, 0.01)), PLATE_Y), size=PLATE_SIZE)

    def _occupy(self, k: int, item_variant: tuple):
        """Put the occupant in pot ``k``: easy, a small everyday item that fits; hard, a look-alike of the item (another
        apple model)."""
        pot = self.pots.pots[k]
        if self.hard:
            model, mid, scale = FOODS["apple"].choose(exclude=[item_variant])
        else:
            fits = []
            for name in SMALL:
                for m in MODEL_IDS[name]:
                    wx, wy, h = footprint(name, m)
                    if (h <= pot.free_height() - OCCUPANT_ROOM[0]
                            and np.hypot(wx, wy) / 2 <= pot.inner_r() - OCCUPANT_ROOM[1]):
                        fits.append((name, m))
            model, mid = fits[int(np.random.randint(len(fits)))]
            scale = None
        return self.pots.put(k, model, mid, scale=scale, at=tuple(np.random.uniform(-0.01, 0.01, 2)),
                             yaw=float(np.random.uniform(-np.pi, np.pi)))

    # -- what the benchmark asks of each task ---------------------------------------------------------------------
    def task_instruction(self) -> str:
        pot = "the pot" if self.side is None else f"the {self.side} pot"
        # "from the table": on hard the occupant is an apple too; leaving the contents is part of the goal
        return (f"If {pot} is empty, put the {ITEM_NAME} from the table in it and put the lid back on; otherwise "
                f"put the {ITEM_NAME} from the table on the plate and leave what {pot} holds in it.")

    def key_entity_ids(self) -> list[int]:
        """Occupied: what the target pot holds."""
        return [i for a in self.contents for i in self.entity_ids(a)]

    def key_points(self) -> list[np.ndarray]:
        """Empty: the middle of the target pot's floor (seen only with the lid off)."""
        if self.occupied:
            return []
        pot = self.pots.pots[self.target_pot]
        c = pot.center()
        return [np.array([c[0], c[1], pot.floor_z() + 0.005])]

    def passive_ok(self, px, pts_visible):
        ok, why = super().passive_ok(px, pts_visible)
        if not ok:
            return ok, why
        for k, pot in enumerate(self.pots.pots):
            if not pot.lid_on():
                return False, f"clue:lid_{k}_not_on"
        for a in [*self.contents, *self.other_contents]:
            if self.pots.slot_of(a) is None:
                return False, "clue:content_outside"
        if self.pots.slot_of(self.item) is not None or self.on_plate(self.item):
            return False, "clue:item_misplaced"
        return True, "ok"

    # -- success --------------------------------------------------------------------------------------------------
    def inside(self) -> bool:
        """inside(item, pot): the item is in the target pot."""
        return self.pots.pots[self.target_pot].holds(self.item)

    def covered(self) -> bool:
        """covered(pot): the target pot's lid is fully on."""
        return self.pots.pots[self.target_pot].lid_on()

    def untouched(self) -> bool:
        """untouched(contents): what the target pot held is still in it."""
        pot = self.pots.pots[self.target_pot]
        return all(pot.holds(a) for a in self.contents)

    def placed(self) -> bool:
        """The item where the pot's state sends it: in the pot (empty), on the plate (occupied)."""
        return self.on_plate(self.item) if self.occupied else self.inside()

    def check_success(self) -> bool:
        """(empty ∧ inside(item, pot) ∧ covered(pot) ∨ occupied ∧ on(item, plate) ∧ untouched(contents)) ∧ released"""
        if self.occupied:
            done = self.on_plate(self.item) and self.untouched()
        else:
            done = self.inside() and self.covered()
        return bool(done and self.grippers_open())

    # -- what the evaluator traces --------------------------------------------------------------------------------
    def stages(self) -> dict[str, bool]:
        """revealed: the target pot's lid is off; placed: the item where the state sends it; covered: that branch is
        complete (empty: the lid back on over the item; occupied, where the lid is not asked for: the contents still
        in the pot)."""
        placed = self.placed()
        return {"revealed": self.pots.revealed(self.target_pot), "placed": placed,
                "covered": placed and (self.untouched() if self.occupied else self.covered())}

    def key_positions(self) -> dict[str, list[float]]:
        out = {"item": self.xyz(self.item), "lid": self.xyz(self.pots.pots[self.target_pot].lid)}
        for i, a in enumerate(self.contents):
            out[f"contents {i}"] = self.xyz(a)
        return out

    def hider_states(self) -> dict[str, bool]:
        return {f"pot {k}": self.pots.revealed(k) for k in range(len(self.pots.pots))}

    def oracle_info(self) -> dict:
        pots = []
        for pot in self.pots.pots:
            d = pot.oracle_info()
            m = pot.m
            # where the knob is when the lid sits on the pot (the body's frame, not the lid's)
            d["seat_knob"] = [float(v) for v in pot.to_world([m.knob_xy[0], m.knob_xy[1], m.knob_z])]
            pots.append(d)
        t = self.target_pot
        return {"target_pot": t, "side": self.side, "occupied": self.occupied, "item": footprint_of(self, self.item),
                "contents": [footprint_of(self, a) for a in self.contents], "pots": pots, "aside": self.aside,
                "plate": self.xyz(self.plate), "table_z": table_top(self), "inside": self.inside(),
                "covered": self.covered(), "on_plate": self.on_plate(self.item), "untouched": self.untouched()}
