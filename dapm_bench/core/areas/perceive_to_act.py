"""P1 Perceive to act: Z is static and camera moves alone obtain it; then the robot manipulates (design §5.4)."""

from __future__ import annotations

from ..draft import Term
from ..task import ActivePerceptionTask


class PerceiveToActTask(ActivePerceptionTask):
    area = "P1"
    latent = "location, identity, attribute, state or geometry, all static"
    deletion_test, passive_check = "passive", True
    sufficient_oracle, deletion_oracle = "camera_only", "start_views_only"
    stage_names = ("taken_out", "placed")
    area_metrics = ("informed_success", "viewing_distance_and_angle", "acquisition_time_and_cost")
    plan_order = ("concealment", "skill")
    evidence_when = "before_commit"

    def z_values(self, tier, variant):
        plugins = self.plugins(tier, variant)
        for kind in ("concealment", "decision"):
            if kind in plugins and plugins[kind].z_values() is not None:
                return plugins[kind].z_values()
        raise ValueError(f"{self.task}: no plugin defines Z")

    def chance(self, d):
        return 1.0 / len(self.hypothesis_space(d))

    def stages(self, d):
        t = d.layout["target"]
        return [("taken_out", Term("taken_out", (t,))), ("placed", self._first_goal_term(d))]
