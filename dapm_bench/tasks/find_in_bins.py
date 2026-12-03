"""① Occluded search: the target lies in one of several identical high-walled bins; bring it to the plate."""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from ._scene import FLAT, SMALL, bins_in_a_row, drop_in
from .base import BenchTask


class find_in_bins(BenchTask, Base_Task):
    name = "find_in_bins"
    capability = "occluded_search"

    def load_actors(self):
        n = 4 if self.hard else 3
        self.bins = bins_in_a_row(self, n, span=0.3 if self.hard else 0.25)
        names = list(FLAT)
        self.target_model = str(np.random.choice(names))
        self.target_bin = int(np.random.randint(n))
        self.target = drop_in(self, self.bins[self.target_bin], self.target_model, near_wall=True)
        others = [m for m in names if m != self.target_model]
        self.distractors = []
        for i, b in enumerate(self.bins):
            if i == self.target_bin:
                continue
            self.distractors.append(drop_in(self, b, str(np.random.choice(others)), near_wall=True))
        self.add_plate()

    def task_instruction(self) -> str:
        return f"One of the bins holds a {SMALL[self.target_model]}. Find it and put it on the plate."

    def key_entity_ids(self) -> list[int]:
        return self.entity_ids(self.target)

    def check_success(self) -> bool:
        return self.on_plate(self.target) and self.grippers_open()
