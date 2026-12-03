"""Skills: the manipulation that follows (design §6.1)."""

from __future__ import annotations

from ..draft import Step, Term
from . import Plugin, box, register, side_sign


@register
class PickPlace(Plugin):
    kind, type = "skill", "PickPlace"

    def steps(self, facts, d) -> list[Step]:
        return [Step("pick", {"object": facts["target"], "how": facts["target_grasp"]}),
                Step("place", {"at": facts["destination"]["place_at"], "how": "top"})]


#: receptacle kind -> (model, id, noun); tasks/pen_into_cup.py CUP
RECEPTACLES = {"cup": ("021_cup", 0, "cup"), "pencup": ("059_pencup", 1, "pen cup")}


@register
class Insert(Plugin):
    """Insert the held item into a receptacle (tasks/pen_into_cup.py): the critical phases read the item as it is
    held now, which only a look at the hand shows."""
    kind, type, strength = "skill", "Insert", "M2"
    primitives = ("insert",)
    facts = ("receptacle",)

    def sample(self, d, rng) -> None:
        model, mid, noun = RECEPTACLES[self.get("receptacle", "cup")]
        d.roles["receptacle"] = {"model": model, "id": mid, "noun": noun}
        width = self.get("receptacle_width")
        if width is not None:          # the receptacle narrowed (its width only): a smaller mouth, a tighter fit
            d.roles["receptacle"]["width_scale"] = float(width)
        d.layout["item_side"] = side_sign(d)
        for key in ("item.x", "item.y", "item.yaw", "receptacle.x", "receptacle.y"):
            d.u[key] = rng.random()

    def public(self, d) -> dict:
        return {"dest": f"into the {d.roles['receptacle']['noun']} so that it stands in it"}

    def goal_terms(self, d) -> list[Term]:
        """In at least ``depth_m`` below the rim, within ``max_tilt_deg`` of vertical (tasks/pen_into_cup.py)."""
        target = d.layout["target"]
        return [Term("inserted", (target, "receptacle", float(self.get("depth_m", 0.02)))),
                Term("upright", (target, float(self.get("max_tilt_deg", 50.0))))]

    def steps(self, facts, d) -> list[Step]:
        return [Step("pick", {"object": facts["target"], "how": "across"}),
                Step("observe_held", {}, "critical"),
                Step("insert", {"held": facts.get("held"), "mouth": facts["receptacle"]["mouth"]}, "critical")]

    def fake_facts(self, d, changed) -> dict:
        return {"receptacle": {"mouth": [-0.17, -0.02, 0.83], "box": box([-0.17, -0.02, 0.79], (0.043, 0.043, 0.045))}}
