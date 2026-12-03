"""Destinations (design §5.1): where the target goes, with its manipulation strength (§4.5)."""

from __future__ import annotations

from ..assets import DESTINATIONS
from ..draft import Term
from . import Plugin, box, register


class _Destination(Plugin):
    kind = "destination"
    facts = ("destination",)
    phrase = ""

    @property
    def role(self) -> str:
        return self.type.lower()

    def sample(self, d, rng) -> None:
        d.roles[self.role] = {"model": DESTINATIONS[self.type], "noun": self.role}
        lo, hi = self.get("x", (0.0, 1.0))     # where along the front strip's x range (1: the far end)
        d.u["dest.x"] = lo + rng.random() * (hi - lo)
        d.u["dest.id"] = rng.random()           # which of the model's ids (realizer)

    def public(self, d) -> dict:
        return {"dest": self.phrase}

    def goal_terms(self, d) -> list[Term]:
        return [Term("on", (d.layout["target"], self.role))]

    def fake_facts(self, d, changed) -> dict:
        return {"destination": {"place_at": [0.0, -0.2, 0.76], "box": box([0.0, -0.2, 0.75], (0.08, 0.08, 0.01))}}


@register
class Plate(_Destination):
    type, strength, phrase = "Plate", "M0", "onto the plate"


@register
class Basket(_Destination):
    type, strength, phrase = "Basket", "M1", "into the basket"

    def goal_terms(self, d) -> list[Term]:
        return [Term("inside", (d.layout["target"], self.role))]


@register
class Box(_Destination):
    type, strength, phrase = "Box", "M1", "into the box"

    def goal_terms(self, d) -> list[Term]:
        return [Term("inside", (d.layout["target"], self.role))]


@register
class Coaster(_Destination):
    type, strength, phrase = "Coaster", "M1", "onto the coaster, standing upright"

    def goal_terms(self, d) -> list[Term]:
        t = d.layout["target"]
        return [Term("on", (t, self.role)), Term("upright", (t,))]
