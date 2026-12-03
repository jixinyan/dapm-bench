"""P3 Perceive while acting: Z (the hand-object-target relation) arises during the manipulation's critical
phases and only a view kept on them shows it (design §5.4)."""

from __future__ import annotations

from ..draft import Term
from ..task import ActivePerceptionTask


class PerceiveWhileActingTask(ActivePerceptionTask):
    area = "P3"
    latent = "the hand-object-target relation, progress or clearance during the critical phases"
    sufficient_oracle, deletion_oracle = "closed_loop", "open_loop"
    stage_names = ("grasped", "inserted")
    area_metrics = ("success", "critical_phase_monitoring", "viewpoint_adequacy")
    plan_order = ("skill",)
    evidence_when = "during_critical"

    def critical_events(self, d):
        return ["grasp", "insert", "release"]

    def stages(self, d):
        t = d.layout["target"]
        return [("grasped", Term("grasped", (t,))), ("inserted", self._first_goal_term(d))]
