"""The item role: one model from a declared pool (core/assets.py)."""

from __future__ import annotations

from ..assets import pool
from . import Plugin, register


@register
class Pool(Plugin):
    kind, type = "items", "Pool"

    def sample(self, d, rng) -> None:
        name = self.cfg["pool"]
        specs = pool(name)
        noun = self.get("noun")
        if noun:
            specs = tuple(s for s in specs if s.noun == noun)
            if not specs:
                raise KeyError(f"pool {name!r} has no item called {noun!r}")
        spec = specs[rng.integers(len(specs))]
        role = {"model": spec.model, "id": None, "noun": spec.noun, "scale": spec.scale, "absolute": spec.absolute,
                "upright": spec.upright, "pool": name}
        if spec.ids:
            role["id"] = int(spec.ids[rng.integers(len(spec.ids))])
        else:
            d.u["item.model_id"] = rng.random()           # the realizer maps it to an id the asset folder has
        d.roles["item"] = role

    def public(self, d) -> dict:
        return {"object": d.roles["item"]["noun"]}
