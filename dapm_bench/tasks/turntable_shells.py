"""C6 Concurrency: three identical upside-down cups ride a turning turntable; one hides a small item. Find it and
put it on the plate. A cup can be lifted only while it passes the near side, and a revealed item keeps riding the
turntable out of reach: finding it and taking it must overlap (one arm reveals while the other is ready to
catch), and keeping track of which identical cup was already looked under needs the turn's speed or a continuous
view. Easy 3 deg/s, hard 8 deg/s.

The turntable is turntable_pick's (RoboTwin's plate, kinematic, turned in ``on_step``), here as
:class:`._hide.Turntable`: nearer the robot so the arms reach its near half, wider and flat so cups stand level on
it. Unlike the catalog entry there is no screen: one tall enough to hide upside-down cups from the head camera
(>= 24 cm, right in front of the turntable) stands where the arms rest and reach (a 1.3x 097 screen there pinched
the left gripper at its home pose). The randomness: the cup model, the cups' phase, the turn's direction, which
cup, the item.
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from . import V1
from ._hide import SMALL_ITEMS, Cups, Turntable, add_plate, choose_cover, footprint_of, raised, table_top
from .base import BenchTask

#: the turntable: 40 cm wide and an eighth as high as turntable_pick's (a flat disc: the dish's convex collision
#: pieces would tilt cups standing near its rim)
CENTER = (0.0, 0.02)
RADIUS = 0.20
HEIGHT = 0.003
LIFT = 0.006
RING = 0.075
DEG_PER_S = {"easy": 3.0, "hard": 8.0}
#: it turns in runs and stands still in between (s), from the first pause on: what it shows at one moment does not
#: tell where the cups will be a run later
FIRST_PAUSE_S = (3.0, 8.0)
RUN_S = (4.0, 10.0)
PAUSE_S = (3.0, 6.0)
PLATE_XY = (0.32, -0.17)


def stop_and_go(first=FIRST_PAUSE_S, run=RUN_S, pause=PAUSE_S, until: float = 700.0) -> list[tuple[float, float]]:
    """Random pauses (numpy's global generator) from ``first`` on, ``run`` seconds of turning between them."""
    out, t = [], float(np.random.uniform(*first))
    while t < until:
        b = t + float(np.random.uniform(*pause))
        out.append((t, b))
        t = b + float(np.random.uniform(*run))
    return out


class turntable_shells(BenchTask, Base_Task):
    name = "turntable_shells"
    capability = V1["turntable_shells"]
    goal = "on(item, plate) ∧ released"

    def load_actors(self):
        sign = 1.0 if np.random.rand() < 0.5 else -1.0
        self.turntable = Turntable(self, CENTER, RADIUS, DEG_PER_S[self.bench_tier] * sign,
                                   phase0=float(np.random.uniform(0, 2 * np.pi)), height=HEIGHT,
                                   lift=LIFT, pauses=stop_and_go())
        self._t = 0.0
        self.prohibit(self.turntable.actor, padding=0.03)
        a0 = float(np.random.uniform(0, 2 * np.pi))
        xys = [self.turntable.ring_xy(RING, a0 + 2 * np.pi * k / 3) for k in range(3)]
        cover = choose_cover()
        assert RING + cover.rim_r <= self.turntable.flat_radius() + 0.002, "cups off the turntable's flat floor"
        base = self.turntable.surface_z(RING, band=cover.rim_r)
        self.cups = Cups(self, xys, cover=cover, base_z=base, prohibit_padding=None)
        kinds = list(SMALL_ITEMS)
        self.item_kind = kinds[int(np.random.randint(len(kinds)))]
        self.target_cup = int(np.random.randint(3))
        spec = SMALL_ITEMS[self.item_kind]
        self.item = self.cups.put(self.target_cup, spec.model, int(np.random.choice(spec.ids)), scale=spec.scale)
        add_plate(self, PLATE_XY)

    def on_step(self, sim_time: float, dt: float) -> None:
        self._t = sim_time
        self.turntable.drive(sim_time + dt)
    def task_instruction(self) -> str:
        name = SMALL_ITEMS[self.item_kind].name
        return (f"The {name} is under one of the cups on the turntable, which turns with stops and starts. Put it on "
                f"the plate.")

    def key_entity_ids(self) -> list[int]:
        return self.entity_ids(self.item)

    def passive_ok(self, px, pts_visible):
        ok, why = super().passive_ok(px, pts_visible)
        if not ok:
            return ok, why
        for k in range(self.cups.n):
            if not self.cups.resting(k, tilt_deg=1.5, lift_m=0.004):
                return False, f"clue:cup_{k}_not_flat"
        if self.cups.cover_of(self.item) is None:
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
        tt = self.turntable
        return {"target_cup": self.target_cup, "item_name": SMALL_ITEMS[self.item_kind].name,
                "item": footprint_of(self, self.item), "cups": self.cups.oracle_info(),
                "center": list(tt.center), "deg_per_s": float(np.degrees(tt.omega)), "ring": RING,
                # the turn when these facts were taken (``observed_at``, s): its speed (deg/s, signed) and until when
                # it stays so (running or standing)
                "observed_at": float(self._t),
                "deg_per_s_now": float(np.degrees(tt.omega) * tt.speed(self._t)),
                "steady_until": float(min(tt.steady_until(self._t), 1e6)),
                "plate": self.xyz(self.plate), "table_z": table_top(self), "surface_z": self.cups.base_z}
