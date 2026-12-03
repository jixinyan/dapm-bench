"""Decisions: what is done with Z (design §6.1). Each names the target role (``d.layout["target"]``)."""

from __future__ import annotations

from ..assets import pool
from . import Plugin, box, register


@register
class Fetch(Plugin):
    kind, type = "decision", "Fetch"
    facts = ("target", "target_grasp")

    def sample(self, d, rng) -> None:
        d.layout["target"] = "item"

    def fake_facts(self, d, changed) -> dict:
        return {"target": box([0.15, 0.05, 0.76]), "target_grasp": "top"}


@register
class PlacePrecisely(Plugin):
    kind, type = "decision", "PlacePrecisely"
    facts = ("target", "target_grasp")

    def sample(self, d, rng) -> None:
        d.layout["target"] = "item"

    def fake_facts(self, d, changed) -> dict:
        return {"target": box([0.17, -0.03, 0.75], (0.1, 0.01, 0.01)), "target_grasp": "across"}


@register
class ChooseByProperty(Plugin):
    """Look-alike candidates; the instruction describes one by a property (its marking), and Z is where it lies.
    With ``lookalike_pair`` the two most alike are always there and the target is one of them
    (tasks/in_drawer_pick.py); ``hidden["slots"]`` lists the role in each slot (the first ones are the middle)."""
    kind, type = "decision", "ChooseByProperty"
    facts = ("target", "target_grasp")

    def sample(self, d, rng) -> None:
        if int(self.get("places", 1)) == 2:
            return self._sample_two_places(d, rng)
        specs = {s.ids[0]: s for s in pool(self.cfg["pool"])}
        n = int(self.get("n"))
        pair = list(self.get("lookalike_pair") or ())
        ids = list(specs)
        if pair:
            target = pair[rng.integers(2)]
            partner = pair[1 - pair.index(target)]
            rest = [i for i in ids if i not in pair]
            chosen = [target, partner] + [rest[k] for k in rng.permutation(len(rest))][:n - 2]
        else:
            chosen = [ids[k] for k in rng.permutation(len(ids))][:n]
        d.layout["target"] = "target"
        d.layout["pair_in_middle"] = bool(pair) and rng.random() < 0.5
        role = lambda i: {"model": specs[i].model, "id": int(i), "noun": specs[i].noun, "scale": specs[i].scale,
                          "absolute": specs[i].absolute, "pool": self.cfg["pool"]}
        d.roles["target"] = role(chosen[0])
        for k, i in enumerate(chosen[1:]):
            d.roles[f"other_{k}"] = role(i)
        others = [f"other_{k}" for k in range(n - 1)]
        z = int(d.stratum.z or 0)
        beside = others[0] if (d.layout["pair_in_middle"] or not pair) else others[1 % len(others)]
        slots = [None, None]
        slots[z], slots[1 - z] = "target", beside
        d.hidden["slots"] = slots + [o for o in others if o != beside]
        d.hidden["place_slots"] = [d.hidden["slots"]]

    def _sample_two_places(self, d, rng) -> None:
        """Demo v0.2 (tasks/in_drawer_pick.py): ``per_place`` look-alikes in each of two places, the target first
        (across the middle) in its own; the other place's first is the rival (hard: the target's look-alike, easy:
        a kind unlike it) and holds no item of the target's kind. ``hidden["place_slots"]``: the target's place
        first, each list middle first."""
        specs = {s.ids[0]: s for s in pool(self.cfg["pool"])}
        ids = list(specs)
        k = int(self.get("per_place", 3))
        pair = list(self.get("lookalikes") or ())
        partner = {a: b for a, b in (pair, pair[::-1])} if len(pair) == 2 else {}
        if self.get("rival") == "lookalike":
            target = pair[int(rng.integers(2))]
            rival = partner[target]
        else:
            target = ids[int(rng.integers(len(ids)))]
            unlike = [i for i in ids if i not in (target, partner.get(target))]
            rival = unlike[int(rng.integers(len(unlike)))]
        rest = lambda out: [i for i in (ids[j] for j in rng.permutation(len(ids))) if i not in out][:k - 1]
        mine = [target] + rest({target})
        theirs = [rival] + rest({target, rival})
        role = lambda i: {"model": specs[i].model, "id": int(i), "noun": specs[i].noun, "scale": specs[i].scale,
                          "absolute": specs[i].absolute, "pool": self.cfg["pool"]}
        d.layout["target"] = "target"
        d.roles["target"] = role(target)
        names = []
        for j, i in enumerate(mine[1:] + theirs):
            d.roles[f"other_{j}"] = role(i)
            names.append(f"other_{j}")
        d.hidden["place_slots"] = [["target"] + names[:k - 1], names[k - 1:]]
        d.hidden["slots"] = d.hidden["place_slots"][0]

    def public(self, d) -> dict:
        noun = d.roles["target"]["noun"]
        return {"object": noun, "referring": f"the {noun}"}

    def fake_facts(self, d, changed) -> dict:
        return {"target": box([0.23, 0.08, 0.79], (0.025, 0.011, 0.011)), "target_grasp": "from_drawer"}
