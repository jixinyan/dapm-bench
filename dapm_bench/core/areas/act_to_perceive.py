"""P2 Act to perceive: a physical reveal (open, lift, move, turn, unpile) obtains Z; then the robot manipulates
with it (design §5.4)."""

from __future__ import annotations

from ..draft import Term
from ..task import ActivePerceptionTask


class ActToPerceiveTask(ActivePerceptionTask):
    area = "P2"
    latent = "location, identity, attribute, state, quantity or presence, static after the reveal"
    deletion_test, passive_check = "passive", True
    sufficient_oracle, deletion_oracle = "revealing", "camera_only"
    stage_names = ("revealed", "taken_out", "placed")
    area_metrics = ("informed_success", "reveal_efficiency", "redundant_reveals", "premature_commits")
    plan_order = ("concealment", "skill")
    evidence_when = "after_reveal"

    def z_values(self, tier, variant):
        z = self.plugins(tier, variant)["concealment"].z_values()
        if z is None:
            raise ValueError(f"{self.task}: its concealment defines no places")
        return z

    def chance(self, d):
        return 1.0 / len(self.hypothesis_space(d))

    def stages(self, d):
        t = d.layout["target"]
        return [("revealed", Term("revealed", (t,))), ("taken_out", Term("taken_out", (t,))),
                ("placed", self._first_goal_term(d))]
