"""C5 Dynamic change: the shell game. Three identical upside-down cups; at the start the one over a small item is
held up so the item shows. At ``T_LOWER`` it comes down over the item, and from ``T_SHUFFLE`` the cups trade places
in scripted swaps (kinematic, each carrying what it hides; nobody can move them meanwhile). Then: put the item on
the plate, lifting no other cup (one guess, as in the game). Easy: 2 slow swaps; hard: 4 faster swaps whose paths
pass close in front of each other along the head camera's line of sight.

The world starts about 20 s before an agent's first cell runs, so the item shows until 40 s and the swaps start at
45 s (the instruction says so). Built on :class:`._hide.Cups` and :class:`._hide.Shuffle`; the randomness: the
cup model, the row's depth, which cup, the item, the swaps (which neighbours, in which order).
"""

from __future__ import annotations

import numpy as np
import sapien
from robotwin.envs._base_task import Base_Task

from . import V1
from ._hide import SMALL_ITEMS, Cups, Shuffle, Swap, add_plate, choose_cover, drive_to, footprint_of, raised, \
    set_kinematic, table_top
from .base import BenchTask

ROW_X = (-0.15, 0.0, 0.15)
ROW_Y = (-0.05, -0.03)
#: the timeline (s of simulated time)
T_LOWER = 40.0          # the raised cup starts coming down
LOWER_S = 1.5
T_SHUFFLE = 45.0
RAISE_M = 0.12
#: per tier: swaps, each swap's duration, the pause between swaps, how far the cups pass beyond / in front of the
#: line between their places, and at least how many swaps move the item's cup
SWAPS = {"easy": dict(n=2, dur=3.5, gap=1.5, far=0.09, near=0.035, involve=1),
         "hard": dict(n=4, dur=2.0, gap=0.6, far=0.06, near=0.028, involve=2)}
PLATE_XY = (0.0, -0.21)
ASIDE = {"left": (-0.24, -0.16), "right": (0.24, -0.16)}
#: a cup lifted this far (its rim above the table) counts as a guess
GUESS_M = 0.03
CHECK_EVERY = 25


def plan_swaps(rng_choice, n: int, involve: int, target_place: int, t0: float, dur: float, gap: float, far: float,
               near: float, tries: int = 500) -> list[Swap]:
    """``n`` swaps of neighbouring places (0-1 or 1-2) starting at ``t0``, at least ``involve`` of them moving
    the cup that starts at ``target_place``, which ends at another place (so that where it was says nothing)."""
    for _ in range(tries):
        pairs = [((0, 1), (1, 2))[int(rng_choice(2))] for _ in range(n)]
        at, moved = target_place, 0
        for a, b in pairs:
            if at in (a, b):
                moved += 1
                at = b if at == a else a
        if moved >= involve and at != target_place:
            break
    return [Swap(a, b, t0 + i * (dur + gap), dur, far, near) for i, (a, b) in enumerate(pairs)]


class shell_game(BenchTask, Base_Task):
    name = "shell_game"
    capability = V1["shell_game"]
    passive_check = False
    goal = "on(item, plate) ∧ ¬lifted(c) ∀ c ≠ cover(item) ∧ released"

    def load_actors(self):
        y0 = float(np.random.uniform(*ROW_Y))
        xys = [(float(x + np.random.uniform(-0.005, 0.005)), y0) for x in ROW_X]
        self.cups = Cups(self, xys, cover=choose_cover(), body="kinematic")
        kinds = list(SMALL_ITEMS)
        self.item_kind = kinds[int(np.random.randint(len(kinds)))]
        self.target_cup = int(np.random.randint(3))
        spec = SMALL_ITEMS[self.item_kind]
        self.item = self.cups.put(self.target_cup, spec.model, int(np.random.choice(spec.ids)), scale=spec.scale)
        set_kinematic(self.item, True)
        p = SWAPS[self.bench_tier]
        swaps = plan_swaps(np.random.randint, p["n"], p["involve"], self.target_cup, T_SHUFFLE, p["dur"], p["gap"],
                           p["far"], p["near"])
        self.shuffle = Shuffle(self.cups, swaps)
        x0, y0_, x1, y1 = self.shuffle.swept(pad=0.02)
        self.prohibited_area.append([x0, y0_, x1, y1])
        # the target cup starts held up over its item
        cup = self.cups.cups[self.target_cup]
        self._rest = cup.actor.get_pose()
        cup.actor.set_pose(self._raised(1.0))
        add_plate(self, PLATE_XY, size=0.7)
        self.freed = False
        self.guessed: list[int] = []
        self._steps = 0

    def _raised(self, frac: float) -> sapien.Pose:
        p = np.asarray(self._rest.p, float) + [0.0, 0.0, RAISE_M * float(np.clip(frac, 0.0, 1.0))]
        return sapien.Pose([float(v) for v in p], list(self._rest.q))

    @property
    def shuffle_end(self) -> float:
        return self.shuffle.end

    def on_step(self, sim_time: float, dt: float) -> None:
        self._steps += 1
        t = sim_time + dt
        if self.freed:
            if self._steps % CHECK_EVERY == 0:
                for k in range(self.cups.n):
                    if k != self.target_cup and k not in self.guessed and self.cups.rim_lift(k) > GUESS_M:
                        self.guessed.append(k)
            return
        cup = self.cups.cups[self.target_cup]
        if t < T_LOWER:
            drive_to(cup, self._raised(1.0))
        elif t < T_LOWER + LOWER_S:
            s = (t - T_LOWER) / LOWER_S
            drive_to(cup, self._raised(0.5 + 0.5 * np.cos(np.pi * s)))
        elif t < T_SHUFFLE:
            drive_to(cup, self._raised(0.0))
        elif t <= self.shuffle_end + 0.2:
            self.shuffle.drive(t)
        else:
            self.cups.set_body(False)
            set_kinematic(self.item, False)
            self.freed = True

    def task_instruction(self) -> str:
        name = SMALL_ITEMS[self.item_kind].name
        return (f"Shell game: the {name} is under one of the three cups. Until {T_LOWER:.0f} s after the start, "
                f"that cup is held up so you can see the {name}; from {T_SHUFFLE:.0f} s to about "
                f"{np.ceil(self.shuffle_end):.0f} s the cups swap places, and nothing can be moved before that. "
                f"Then put the {name} on the plate. You get one guess: lifting a cup that does not hide the {name} "
                f"fails the task.")

    def key_entity_ids(self) -> list[int]:
        return self.entity_ids(self.item)

    def check_success(self) -> bool:
        """on(item, plate) ∧ ¬lifted(c) ∀ c ≠ cover(item) ∧ released (a cup counts as lifted once its rim rose
        GUESS_M after the shuffle)"""
        return not self.guessed and self.on_plate(self.item) and self.grippers_open()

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
                "shuffle_start": T_SHUFFLE, "shuffle_end": self.shuffle_end, "freed": self.freed,
                "guessed": list(self.guessed), "plate": self.xyz(self.plate), "table_z": table_top(self),
                "aside": {arm: list(xy) for arm, xy in ASIDE.items()},
                "swaps": [[s.a, s.b, s.t0, s.dur] for s in self.shuffle.swaps]}
