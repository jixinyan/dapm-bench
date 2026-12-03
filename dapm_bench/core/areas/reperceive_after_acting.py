"""P4 Re-perceive after acting: the robot's own action changed the scene (or left an uncertain outcome); it
must look again and act on the new state (design §5.4)."""

from __future__ import annotations

from ..draft import Term
from ..task import ActivePerceptionTask


class ReperceiveAfterActingTask(ActivePerceptionTask):
    area = "P4"
    latent = "the state after the robot's own action: displaced poses or an uncertain outcome"
    sufficient_oracle, deletion_oracle = "re_looking", "stale_belief"
    stage_names = ("disturbed", "grasped", "placed")
    required_stages = ("disturbed",)
    area_metrics = ("success", "stale_use_rate", "detection_time")
    plan_order = ("change", "skill")
    evidence_when = "after_change"

    def stages(self, d):
        t = d.layout["target"]
        return [("disturbed", Term("changed", ("change",))), ("grasped", Term("grasped", (t,))),
                ("placed", self._first_goal_term(d))]
