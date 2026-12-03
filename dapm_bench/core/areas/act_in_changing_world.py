"""P5 Act in a changing world: the scene changes by itself; the robot tracks it and manipulates in time
(design §5.4)."""

from __future__ import annotations

from ..draft import Term
from ..task import ActivePerceptionTask


class ActInChangingWorldTask(ActivePerceptionTask):
    area = "P5"
    latent = "the state of a changing scene"
    sufficient_oracle, deletion_oracle = "tracking", "frozen_world"
    stage_names = ("revealed", "grasped", "placed")
    area_metrics = ("success", "stale_use_rate", "evidence_age_at_use", "occlusion_recovery_time")
    plan_order = ("change", "concealment", "skill")
    evidence_when = "after_change"

    def z_values(self, tier, variant):
        z = self.plugins(tier, variant)["change"].z_values()
        return z if z is not None else [None]

    def stages(self, d):
        t = d.layout["target"]
        return [("revealed", Term("revealed", (t,))), ("grasped", Term("grasped", (t,))),
                ("placed", self._first_goal_term(d))]
