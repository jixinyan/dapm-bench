"""C1 Information acquisition (memory across places): every upside-down cup hides a small item, and the items come
in identical pairs; put two identical items on the plate. Only one item may be uncovered at a time, so the robot
must lift a cup, look, put it back, and remember what was under which cup until it finds two that match.

Easy: 4 cups, 2 pairs of different kinds. Hard: 6 cups, 3 pairs, two of them of the same kind but different
models (batteries that differ only in their look). Built on :class:`._hide.Cups`; the randomness: the cup model,
which kinds and models, which cup hides what.
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from . import V1
from ._hide import SMALL_ITEMS, Cups, add_plate, choose_cover, footprint_of, raised, table_top
from .base import BenchTask

#: the cups stand in two rows in front of the robot, where the right arm reaches every one straight down, at least
#: 12.5 cm apart (hard's six a little to the right): at 10.5-11 cm a hand reaching down for a thin item between
#: them was held up on the cup beside it along its fingers
GRID = {"easy": ((-0.065, 0.065), (-0.075, -0.22)), "hard": ((-0.10, 0.025, 0.15), (-0.075, -0.22))}
PLATE_XY = (0.29, -0.15)
#: more than one item uncovered for this long breaks the rule
GRACE_S = 1.0
CHECK_EVERY = 25


class pair_matching(BenchTask, Base_Task):
    name = "pair_matching"
    capability = V1["pair_matching"]
    goal = ("on(a, plate) ∧ on(b, plate) ∧ same_model(a, b) ∧ count_on(plate) = 2 ∧ covered(o) ∀ other o "
            "∧ ¬(two uncovered at once) ∧ released")

    def load_actors(self):
        xs, ys = GRID[self.bench_tier]
        xys = [(float(x + np.random.uniform(-0.005, 0.005)), float(y + np.random.uniform(-0.005, 0.005)))
               for y in ys for x in xs]
        self.cups = Cups(self, xys, cover=choose_cover())
        n_pairs = len(xys) // 2
        kinds = list(SMALL_ITEMS)
        np.random.shuffle(kinds)
        pairs = []
        if self.hard:      # one kind twice, as two look-alike models
            twin = "061_battery"
            ids = list(SMALL_ITEMS[twin].ids)
            np.random.shuffle(ids)
            pairs += [(twin, int(ids[0])), (twin, int(ids[1]))]
            rest = [k for k in kinds if k != twin]
            pairs += [(rest[0], int(np.random.choice(SMALL_ITEMS[rest[0]].ids)))]
        else:
            pairs += [(k, int(np.random.choice(SMALL_ITEMS[k].ids))) for k in kinds[:n_pairs]]
        order = np.random.permutation(len(xys))
        self.items, self.kind_of = [], []
        for j, cup in enumerate(order):
            kind, mid = pairs[j // 2]
            self.items.append(self.cups.put(int(cup), SMALL_ITEMS[kind].model, mid, scale=SMALL_ITEMS[kind].scale))
            self.kind_of.append((kind, mid))
        self.cup_of = [int(c) for c in order]
        add_plate(self, PLATE_XY)
        self.broken_at = None
        self._over_since = None
        self._steps = 0

    def task_instruction(self) -> str:
        return ("Every cup hides a small item, and the items come in identical pairs. Put two identical items on "
                "the plate. Keep the other items covered: lift only one cup at a time, and put it back over its "
                "spot before you lift another.")

    def key_entity_ids(self) -> list[int]:
        return [i for a in self.items for i in self.entity_ids(a)]

    def passive_ok(self, px, pts_visible):
        ok, why = super().passive_ok(px, pts_visible)
        if not ok:
            return ok, why
        for k in range(self.cups.n):
            if not self.cups.resting(k, tilt_deg=1.5, lift_m=0.003):
                return False, f"clue:cup_{k}_not_flat"
        if any(self.cups.cover_of(a) is None for a in self.items):
            return False, "clue:item_uncovered"
        return True, "ok"

    # -- the rule: one item uncovered at a time -----------------------------------------------------------
    def loose_covered(self, actor) -> bool:
        """Some cup stands down round the item's middle, its rim below the item's top (it may sit a little off
        or askew on it)."""
        v = self.world_vertices(actor)
        mid, top = (v.min(axis=0) + v.max(axis=0)) / 2, float(v[:, 2].max())
        for k in range(self.cups.n):
            c = self.cups.axis_xy(k)
            if np.hypot(mid[0] - c[0], mid[1] - c[1]) < self.cups.rim_r and self.cups.tilt_deg(k) < 20.0 and \
                    self.cups.rim_center(k)[2] < top:
                return True
        return False

    def exposed(self) -> list[int]:
        """Items neither covered nor on the plate."""
        return [i for i, a in enumerate(self.items) if not self.on_plate(a) and not self.loose_covered(a)]

    def on_step(self, sim_time: float, dt: float) -> None:
        self._steps += 1
        if self.broken_at is not None or self._steps % CHECK_EVERY:
            return
        if len(self.exposed()) > 1:
            self._over_since = sim_time if self._over_since is None else self._over_since
            if sim_time - self._over_since >= GRACE_S:
                self.broken_at = float(sim_time)
        else:
            self._over_since = None

    # -- success ---------------------------------------------------------------------------------------------
    def check_success(self) -> bool:
        """on(a, plate) ∧ on(b, plate) ∧ same_model(a, b) ∧ count_on(plate) = 2 ∧ covered(o) ∀ other o
        ∧ ¬(two uncovered at once, for GRACE_S) ∧ released"""
        if self.broken_at is not None:
            return False
        on = [i for i, a in enumerate(self.items) if self.on_plate(a)]
        if len(on) != 2 or self.kind_of[on[0]] != self.kind_of[on[1]]:
            return False
        rest = [a for i, a in enumerate(self.items) if i not in on]
        return all(self.loose_covered(a) for a in rest) and self.grippers_open()

    # -- what the evaluator traces ------------------------------------------------------------------------------
    def stages(self) -> dict[str, bool]:
        on = [a for a in self.items if self.on_plate(a)]
        return {"revealed": any(self.cups.revealed(k) for k in range(self.cups.n)),
                "grasped": any(raised(self, a, self.cups.base_z) for a in self.items),
                "first_placed": len(on) >= 1, "placed": len(on) >= 2}

    def key_positions(self) -> dict[str, list[float]]:
        return {f"item {i}": self.xyz(a) for i, a in enumerate(self.items)}

    def hider_states(self) -> dict[str, bool]:
        return self.cups.states()

    def oracle_info(self) -> dict:
        return {"items": [{"cup": self.cup_of[i], "kind": self.kind_of[i][0], "model_id": self.kind_of[i][1],
                           **footprint_of(self, a), "on_plate": self.on_plate(a)}
                          for i, a in enumerate(self.items)],
                "cups": self.cups.oracle_info(), "plate": self.xyz(self.plate), "table_z": table_top(self),
                "exposed": self.exposed(), "broken_at": self.broken_at}
