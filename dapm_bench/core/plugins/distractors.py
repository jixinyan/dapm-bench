"""Distractors (design §5.1): what else fills the hypotheses that do not hold Z."""

from __future__ import annotations

from ..assets import pool
from . import Plugin, register


@register
class NoDistractors(Plugin):
    kind, type = "distractors", "NoDistractors"


@register
class OtherCategory(Plugin):
    """Items of other categories from the item's pool in other places (tasks/drawer_fetch.py hard tier)."""
    kind, type = "distractors", "OtherCategory"

    def sample(self, d, rng) -> None:
        n = int(self.get("n", 0))
        if n <= 0:
            return
        item = d.roles["item"]
        others = [s for s in pool(item["pool"]) if s.model != item["model"]]
        picks = [others[k] for k in rng.permutation(len(others))][:n]
        for k, s in enumerate(picks):
            d.roles[f"decoy_{k}"] = {"model": s.model, "id": int(s.ids[rng.integers(len(s.ids))]), "noun": s.noun,
                                     "scale": s.scale, "absolute": s.absolute, "upright": s.upright}
        free = [p for p in range(int(d.layout["n_places"])) if p != d.stratum.z]
        order = rng.permutation(len(free))
        d.hidden["decoy_places"] = [free[order[k]] for k in range(len(picks))]
