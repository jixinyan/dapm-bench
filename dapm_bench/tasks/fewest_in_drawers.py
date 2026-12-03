"""C2 objects and spatial relations: every drawer holds a few blocks; put the block that stands on the table into
the drawer that holds the fewest. The counts are seen only by opening the drawers one by one and remembering them.

Rework of ``fewest_items_bin`` (bins replaced by RoboTwin's 036_cabinet at 0.7 of its size, :class:`._cabinet.
CabinetTask`). The blocks are RoboTwin's 108_block (one model per scene, standing, 4.8 cm tall). Easy: one cabinet
(3 drawers), the fewest has at least 2 blocks less than any other. Hard: two cabinets (6 drawers), counts differing
by one, the blocks of a drawer close together so that from most views some hide others. Done when the block is in
that drawer, every other block still in its own, and every drawer closed again.
"""

from __future__ import annotations

import numpy as np
import sapien
from robotwin.envs._base_task import Base_Task

from . import V1
from ._cabinet import CabinetTask, make_upright, rel_scale
from .base import TABLE_Z, BenchTask

BLOCK = "108_block"
BLOCK_IDS = (0, 1, 2, 3, 4, 5, 6)
#: its raw mesh is 1.9 m tall (no scale in its model_data): 0.025 makes it 4.8 cm tall, 3-3.8 cm round
BLOCK_SCALE = 0.025
#: where the blocks of a drawer stand (fractions of the inside's x and y extent): a 2 x 2 grid apart (easy), a
#: tight cluster (hard); the first spots are filled first, the rest stay free for the block brought in
SPOTS = {"easy": ((0.27, 0.3), (0.73, 0.3), (0.27, 0.75), (0.73, 0.75), (0.5, 0.52)),
         "hard": ((0.38, 0.3), (0.62, 0.3), (0.38, 0.58), (0.62, 0.58), (0.5, 0.8))}
JITTER = 0.03
#: where the loose block stands on the table: in front of the cabinets, where either arm takes it from above; in
#: the hard tier further towards the robot, where the gripper's 17 cm wide palm clears the drawers pulled out of
#: the two cabinets on either side
LOOSE_X, LOOSE_Y = (-0.04, 0.04), {"easy": (-0.24, -0.20), "hard": (-0.29, -0.26)}


def draw_counts(n: int, hard: bool) -> list[int]:
    """Blocks per drawer, 1-4 each, with one unique fewest (1 or 2): easy, every other at least 2 more; hard,
    every other 1 or 2 more, at least one exactly 1 more."""
    while True:
        low = int(np.random.randint(1, 3))
        others = [int(c) for c in np.random.randint(low + 1, low + 3, size=n - 1)] if hard else \
            [int(c) for c in np.random.randint(low + 2, 5, size=n - 1)]
        if hard and low + 1 not in others:
            continue
        return [int(c) for c in np.random.permutation(others + [low])]


class fewest_in_drawers(CabinetTask, BenchTask, Base_Task):
    name = "fewest_in_drawers"
    capability = V1["fewest_in_drawers"]
    goal = "inside(block, argmin_count) ∧ inside(others, start_drawer) ∧ closed(all) ∧ released"

    def load_actors(self):
        self.build_cabinets((-1.0, 1.0) if self.hard else (float(np.random.choice([-1.0, 1.0])),))
        places = self.places()
        self.block_id = int(np.random.choice(BLOCK_IDS))
        self.scale = rel_scale(BLOCK, self.block_id, BLOCK_SCALE)
        self.start_counts = draw_counts(len(places), self.hard)
        self.fewest = places[int(np.argmin(self.start_counts))]
        self.blocks: dict[tuple[int, int], list] = {}
        spots = SPOTS[self.bench_tier]
        for place, count in zip(places, self.start_counts):
            chosen = np.random.permutation(4)[:count]
            self.blocks[place] = [self._block(place, spots[int(i)]) for i in chosen]
        x, y = float(np.random.uniform(*LOOSE_X)), float(np.random.uniform(*LOOSE_Y[self.bench_tier]))
        self.loose = make_upright(self, BLOCK, self.block_id, scale=self.scale,
                                  yaw=float(np.random.uniform(-np.pi, np.pi)))(sapien.Pose([x, y, TABLE_Z], [1, 0, 0, 0]))
        self.prohibit(self.loose, padding=0.04)

    def _block(self, place, spot):
        at = (spot[0] + float(np.random.uniform(-JITTER, JITTER)), spot[1] + float(np.random.uniform(-JITTER, JITTER)))
        make = make_upright(self, BLOCK, self.block_id, scale=self.scale, yaw=float(np.random.uniform(-np.pi, np.pi)))
        return self.put_in(place, BLOCK, self.block_id, make=make, at=at)

    def task_instruction(self) -> str:
        where = "the two cabinets" if len(self.cabinets) > 1 else "the cabinet"
        return (f"Put the block that is on the table into the drawer of {where} that holds the fewest blocks, "
                "then close every drawer. Leave the other blocks where they are.")

    def key_entity_ids(self) -> list[int]:
        return [i for blocks in self.blocks.values() for b in blocks for i in self.entity_ids(b)]

    def free_spot(self, place) -> list[float]:
        """A point on the drawer's floor (world, now) farthest from the blocks in it, for a solver."""
        cab, d = self.cabinets[place[0]], place[1]
        box = cab.inside_box(d, margin=0.025)
        lo, hi = np.asarray(box["min"]), np.asarray(box["max"])
        taken = [np.asarray(self.box(b)["center"][:2]) for b in self.blocks[place]]
        best, score = None, -1.0
        for fx in np.linspace(0.0, 1.0, 7):
            for fy in np.linspace(0.0, 0.8, 7):
                p = lo[:2] + np.array([fx, fy]) * (hi[:2] - lo[:2])
                s = min((float(np.linalg.norm(p - t)) for t in taken), default=1.0)
                if s > score:
                    best, score = p, s
        return [float(best[0]), float(best[1]), float(lo[2])]

    def counts_now(self) -> dict:
        out = {place: 0 for place in self.places()}
        for blocks in self.blocks.values():
            for b in blocks:
                where = self.where(b)
                if where is not None:
                    out[where] += 1
        return out

    def check_success(self) -> bool:
        if self.where(self.loose) != self.fewest or not self.grippers_open():
            return False
        if not all(cab.all_closed() for cab in self.cabinets):
            return False
        return all(self.where(b) == place for place, blocks in self.blocks.items() for b in blocks)

    def stages(self) -> dict[str, bool]:
        return {"revealed": all(self.cabinets[c].revealed(d) for c, d in self.places()),
                "placed": self.where(self.loose) == self.fewest,
                "closed": self.where(self.loose) == self.fewest and all(c.all_closed() for c in self.cabinets)}

    def key_positions(self) -> dict[str, list[float]]:
        return {"loose": self.xyz(self.loose)}

    def oracle_info(self) -> dict:
        return {**self.cabinets_info(), "fewest": list(self.fewest), "counts": self.start_counts,
                "loose": self.box(self.loose), "free_spot": self.free_spot(self.fewest)}
