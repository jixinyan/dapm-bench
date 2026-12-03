"""⑦ Multi-view memory: add the loose block to the bin that holds the fewest blocks."""

from __future__ import annotations

import numpy as np
import sapien
from robotwin.envs._base_task import Base_Task
from robotwin.envs.utils import create_actor

from ._scene import bins_in_a_row, drop_in, inside_xy
from .base import TABLE_Z, UPRIGHT, BenchTask

BLOCK, BLOCK_ID = "107_soap", 0   # the thinnest bar (2 cm tall): three stack well below a bin rim
#: the bars of a bin lie stacked against its near wall (the head camera sees the back half of a bin's floor),
#: at these heights of drop above the bin floor
LAYER_DZ = (0.015, 0.04, 0.065)


class fewest_items_bin(BenchTask, Base_Task):
    name = "fewest_items_bin"
    capability = "multi_view_memory"

    def load_actors(self):
        self.bins = bins_in_a_row(self, 3, span=0.25)
        counts = np.random.permutation([1, 2, 3] if self.hard else [0, 2, 3])
        self.start_counts = [int(c) for c in counts]
        self.fewest = int(np.argmin(counts))
        self.in_bins = []
        for b, c in zip(self.bins, counts):
            for dz in LAYER_DZ[:c]:
                self.in_bins.append(drop_in(self, b, BLOCK, dz=dz, mid=BLOCK_ID, near_wall=True))
        x = float(np.random.uniform(-0.12, 0.12))
        self.loose = create_actor(self, pose=sapien.Pose([x, -0.2, TABLE_Z], UPRIGHT), modelname=BLOCK,
                                  convex=True, model_id=0)
        self.prohibit(self.loose, padding=0.03)

    def task_instruction(self) -> str:
        return "Put the bar of soap that is on the table into the bin that holds the fewest bars of soap."

    def key_entity_ids(self) -> list[int]:
        return [i for block in self.in_bins for i in self.entity_ids(block)]

    def counts(self) -> list[int]:
        blocks = self.in_bins + [self.loose]
        return [sum(inside_xy(k, b) and k.get_pose().p[2] < b.get_pose().p[2] + 0.12 for k in blocks)
                for b in self.bins]

    def check_success(self) -> bool:
        want = list(self.start_counts)
        want[self.fewest] += 1
        return (inside_xy(self.loose, self.bins[self.fewest]) and self.counts() == want and self.grippers_open())
