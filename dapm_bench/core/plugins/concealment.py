"""Concealments: what hides Z at the start (design §5.1). Physical (ClosedPlace, Cover) for P2 and P5, by view
(InsideTall) for P1. A slot's ``reveal`` fact is an ordered list of oracle steps; ``steps`` splices it in as is."""

from __future__ import annotations

from ..draft import Step, Term
from . import Plugin, box, register, side_sign


@register
class ClosedPlace(Plugin):
    """Places closed at the start (here: a cabinet's drawers); Z is the place that holds the item."""
    kind, type, means = "concealment", "ClosedPlace", "open"
    primitives = ("drawer",)
    facts = ("places", "target_place")

    def n_places(self) -> int:
        return 3 * int(self.get("cabinets", 1))

    def z_values(self) -> list:
        return list(range(self.n_places()))

    def place_states(self, d) -> list[str]:
        return ["closed"] * self.n_places()

    def sample(self, d, rng) -> None:
        cabinets = int(self.get("cabinets", 1))
        d.layout["cabinet_sides"] = [side_sign(d)] if cabinets == 1 else [-1.0, 1.0]
        d.layout["n_places"] = self.n_places()
        for key in ("cabinet.x", "cabinet.y", "item.at_x", "item.at_y"):
            d.u[key] = rng.random()
        d.hidden["place"] = d.stratum.z

    def public(self, d) -> dict:
        two = len(d.layout.get("cabinet_sides", ())) > 1
        return {"where": "in a drawer of one of the two cabinets" if two else "in one of the cabinet's drawers"}

    def steps(self, facts, d) -> list[Step]:
        place = facts["places"][facts["target_place"]]
        return [Step(r["op"], r["args"], "reveal") for r in place["reveal"]] + \
            [Step("look", {"at": place["inside"]["centre"]}, "look")]

    def fake_facts(self, d, changed) -> dict:
        places = [{"reveal": [{"op": "open_drawer", "args": {"place": k, "handle": [0.2, -0.05, 0.85 - 0.08 * k],
                                                               "motion": [0.0, -0.15, 0.0]}}],
                   "inside": {"centre": [0.2, 0.05, 0.83 - 0.08 * k]}} for k in range(self.n_places())]
        return {"places": places, "target_place": d.hidden["place"]}


@register
class InsideTall(Plugin):
    """Inside something that only a camera close above sees into (here: an open drawer behind its high front
    panel). Z is which of the middle spots holds the described item. With ``cabinets: 2`` (demo v0.2
    in_drawer_pick), one cabinet on each side with the same drawer pulled out alike in both; the target's drawer is
    on the stratum's side (balanced by the quotas), the decision's ``place_slots`` lie in the two drawers."""
    kind, type, means = "concealment", "InsideTall", "come_close"
    primitives = ("drawer",)
    facts = ("inside", "target_slot")

    def n_cabinets(self) -> int:
        return int(self.get("cabinets", 1))

    def z_values(self) -> list:
        return list(range(len(self.get("middle", [[0.5, 0.27], [0.5, 0.52]]))))

    def place_states(self, d) -> list[str]:
        """Every cabinet's three drawers: ``drawer`` open in each, the others closed."""
        return ["open" if k == int(self.get("drawer", 1)) else "closed" for _ in range(self.n_cabinets())
                for k in range(3)]

    def sample(self, d, rng) -> None:
        if self.n_cabinets() == 2:
            d.layout["cabinet_sides"] = [-1.0, 1.0]
            d.hidden["target_place"] = d.layout["cabinet_sides"].index(side_sign(d))
            for c in range(2):
                for i in range(6):
                    d.u[f"spot.{c}.{i}.x"], d.u[f"spot.{c}.{i}.y"] = rng.random(), rng.random()
                for key in ("x", "y", "flip"):
                    d.u[f"cabinet.{c}.{key}"] = rng.random()
        else:
            d.layout["cabinet_side"] = side_sign(d)
            for i in range(6):
                d.u[f"spot.{i}.x"], d.u[f"spot.{i}.y"] = rng.random(), rng.random()
            for key in ("cabinet.x", "cabinet.y", "sides.flip"):
                d.u[key] = rng.random()
        d.hidden["target_slot"] = d.stratum.z

    def public(self, d) -> dict:
        two = self.n_cabinets() == 2
        out = {"where": "out of the drawers" if two else "in the open drawer"}
        if self.get("others_stay"):
            # the goal keeps the others where they lie: the instruction says so (rule 2026-11-24)
            kind = str(d.roles.get(d.layout.get("target"), {}).get("pool", ""))
            others = f"other {kind}" if kind.isalpha() else "others"
            out["rule"] = f"leave the {others} in their drawers" if two else f"leave the {others} in the drawer"
        return out

    def goal_terms(self, d) -> list[Term]:
        stay = self.get("others_stay")
        return [Term("inside", ("others", stay))] if stay else []

    def steps(self, facts, d) -> list[Step]:
        return [Step("look", {"at": facts["inside"]["centre"], "from": "above"}, "look")]

    def fake_facts(self, d, changed) -> dict:
        return {"inside": {"centre": [0.23, 0.12, 0.8]}, "target_slot": d.hidden["target_slot"]}


COVER_IDS = (0, 1, 2, 3)          # tasks/_hide.py COVERS: 021_cup 0-3 stand flat upside down and are hollow


@register
class Cover(Plugin):
    """Upturned covers (cups) over the places; Z is the cover over the item (P2), or where the item ends after the
    world moved the covers (P5, the change plugin's ``final_place``)."""
    kind, type, means = "concealment", "Cover", "lift"
    primitives = ("cups",)
    facts = ("covers", "cover_of_item")

    def z_values(self) -> list:
        return list(range(int(self.get("n", 3))))

    def place_states(self, d) -> list[str]:
        return ["down"] * int(self.get("n", 3))

    def sample(self, d, rng) -> None:
        d.layout["n_places"] = int(self.get("n", 3))
        d.layout["family"] = self.get("layout_family", "row")
        d.roles["covers"] = {"model": "021_cup", "id": int(COVER_IDS[rng.integers(len(COVER_IDS))]), "noun": "cup"}
        d.u["row.y"] = rng.random()
        for k in range(d.layout["n_places"]):
            d.u[f"cover.{k}.dx"] = rng.random()
            d.u[f"cover.{k}.yaw"] = rng.random()
        d.u["item.yaw"] = rng.random()
        if "start_place" not in d.hidden:            # no change moves the covers: Z is where the item is
            d.hidden["place"] = d.stratum.z

    def public(self, d) -> dict:
        out = {"where": "under one of the cups"}
        if self.get("one_guess"):
            out["rule"] = "lifting a cup that does not hide it fails"
        return out

    def goal_terms(self, d) -> list[Term]:
        return [Term("not_lifted", ("other_covers",))] if self.get("one_guess") else []

    def steps(self, facts, d) -> list[Step]:
        return [Step(r["op"], r["args"], "reveal") for r in facts["covers"][facts["cover_of_item"]]["reveal"]]

    def fake_facts(self, d, changed) -> dict:
        n = int(self.get("n", 3))
        covers = [{"axis": [-0.15 + 0.15 * k, -0.04, 0.74],
                   "reveal": [{"op": "lift_cover", "args": {"cover": k, "grasp": [-0.15 + 0.15 * k, -0.04, 0.82],
                                                            "lift": 0.12}},
                              {"op": "set_aside", "args": {"cover": k, "xy": [0.24, -0.16]}}]} for k in range(n)]
        h = d.hidden
        where = h["final_place"] if changed and "final_place" in h else h.get("start_place", h.get("place"))
        return {"covers": covers, "cover_of_item": where}
