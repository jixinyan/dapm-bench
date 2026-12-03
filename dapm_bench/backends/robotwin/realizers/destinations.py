"""Destinations: where the item goes (design §5.1 ``destination``): a plate, a basket, a box or a coaster, static,
in a strip at the front of the table, its x mirrored by the stratum's side, clear of the areas the hiders claimed
(a cabinet's pull-out lanes). ``size`` scales the model (1.0: the size below)."""

from __future__ import annotations

import numpy as np

from . import Realizer, register

#: type -> (model, ids, RoboTwin model scale at size 1.0, place inside (True) or on top, quarter turn, a carry handle
#: across the middle). Stood up as
#: RoboTwin stands models (UPRIGHT), a model's own x lies along world y and its z along world x; the quarter turn
#: lays a long model's x along world x instead (shallow towards the robot)
SPECS = {
    "Plate": ("003_plate", (0,), 0.02, False, False, False),          # 18 cm across, as the demo's drawer plate
    "Basket": ("110_basket", (0, 1), 0.12, True, True, True),         # 23 cm along x, 14-15 cm deep
    "Box": ("062_plasticbox", (0, 1, 3), 0.1, True, True, False),     # about 19 x 15 cm, 7 cm deep
    "Coaster": ("019_coaster", (0,), 0.055, False, False, False),     # 15 cm across, 8 mm thick
}
#: a place point inside: this fraction of the long side from the middle (beside a carry handle across the middle)
BESIDE_K = 0.24


def footprint_half(raw, scale: float, turned: bool) -> tuple[float, float]:
    """Half the world x and y extent of a model of own extents ``raw`` (x, y up, z) stood up at ``scale``."""
    along_x, along_y = (raw[0], raw[2]) if turned else (raw[2], raw[0])
    return 0.5 * float(along_x) * scale, 0.5 * float(along_y) * scale


def beside_handle(box, toward_x: float, toward_y: float | None = None) -> list[float]:
    """The xy of a place point inside a container whose handle (if any) crosses its middle: on its long axis,
    BESIDE_K of the long side from the middle, in the half nearer (toward_x, toward_y)."""
    lo, hi, c = box["min"], box["max"], box["center"]
    if hi[0] - lo[0] >= hi[1] - lo[1]:
        off = BESIDE_K * (hi[0] - lo[0])
        return [c[0] + (off if toward_x >= c[0] else -off), c[1]]
    off = BESIDE_K * (hi[1] - lo[1])
    ty = c[1] if toward_y is None else toward_y
    return [c[0], c[1] + (off if ty >= c[1] else -off)]


#: the strip the destination's centre stays in (world y), the x range (towards the side away from the stratum's
#: side), and how far its footprint keeps from the hiders' claimed areas: none of it inside them (a cabinet's lane
#: has 4 cm of margin beyond the pulled drawer but none across it; a basket 3 cm into it blocked the bottom drawer)
STRIP_Y = (-0.30, -0.13)
#: the strip's near band, searched first: a spot there beats one further out (the extension serves scenes whose
#: near band is all claimed, two cabinets' pull-out lanes)
NEAR_BAND_Y0 = -0.27
PREFERRED_Y = -0.20
X_RANGE = (-0.04, 0.12)
CLEAR_M = 0.0
PROHIBIT_PADDING = 0.05
#: the centre (the place point) at most this far from the middle (world x): either arm may carry the item there
#: (the left arm could not set a plate down at x = 0.25, y = -0.30)
X_REACH = 0.12


def _overlap(rect, prohibited, gap=CLEAR_M) -> float:
    """Area (m^2) by which ``rect`` reaches into the claimed rectangles, each grown by ``gap`` (negative: shrunk)."""
    x0, y0, x1, y1 = rect
    total = 0.0
    for a, b, c, d in prohibited:
        w = min(x1, c + gap) - max(x0, a - gap)
        h = min(y1, d + gap) - max(y0, b - gap)
        if w > 0 and h > 0:
            total += w * h
    return total


def choose_xy(half, x0: float, prohibited) -> tuple[float, float]:
    """The spot nearest (x0, PREFERRED_Y) for a footprint of half size ``half`` (x, y) that keeps clear of the
    claimed areas, in the strip's near band if it has one, else further out; without any, the spot that reaches
    least into them. Its centre stays within X_REACH of the middle."""
    best = None
    for y in np.arange(STRIP_Y[0], STRIP_Y[1] + 1e-9, 0.005):
        for dx in np.arange(-0.20, 0.20 + 1e-9, 0.005):
            x = x0 + dx
            if abs(x) > X_REACH + 1e-9:
                continue
            over = _overlap((x - half[0], y - half[1], x + half[0], y + half[1]), prohibited)
            key = (round(over, 6), 0 if y >= NEAR_BAND_Y0 - 1e-9 else 1, abs(dx) + 2.0 * abs(y - PREFERRED_Y))
            if best is None or key < best[0]:
                best = (key, float(x), float(y))
    return best[1], best[2]


@register
class Destination(Realizer):
    kind, type = "destination", "*"

    @property
    def role(self) -> str:
        return self.plugin.type.lower()

    def build(self) -> None:
        from ..scene import create_scaled, settle_at
        from dapm_bench.core.plugins import side_sign
        import sapien
        from dapm_bench.tasks.base import UPRIGHT

        from dapm_bench.tasks.base import quat_mul, quat_z

        model, ids, scale, self.into, turned, self.handle = SPECS[self.plugin.type]
        scale *= float(self.plugin.get("size", 1.0))
        u = self.d.u
        self.model_id = ids[min(int(float(u.get("dest.id", 0.0)) * len(ids)), len(ids) - 1)]
        side = side_sign(self.d)
        x0 = -side * (X_RANGE[0] + float(u.get("dest.x", 0.5)) * (X_RANGE[1] - X_RANGE[0]))
        q = quat_mul(quat_z(np.pi / 2), UPRIGHT) if turned else UPRIGHT
        actor = create_scaled(self.task, sapien.Pose([x0, PREFERRED_Y, self.base_z + 0.01], q), model,
                              self.model_id, scale, body="static")
        v = self.task.world_vertices(actor)                 # the collision footprint, not the mesh's bounds
        half = tuple(float(h) for h in (v.max(axis=0) - v.min(axis=0))[:2] / 2)
        x, y = choose_xy(half, x0, list(self.task.prohibited_area))
        settle_at(self.task, actor, (x, y), self.base_z)
        self.task.prohibit(actor, padding=PROHIBIT_PADDING)
        self.actor = self.actors[self.role] = actor
        self.scale = scale

    def _place_at(self, box) -> list[float]:
        lo, hi, c = box["min"], box["max"], box["center"]
        if not self.into:
            return [c[0], c[1], hi[2]]
        if not self.handle:
            return [c[0], c[1], lo[2] + 0.015]
        target = self.task.actor_or_none(self.d.layout.get("target", ""))
        t = self.task.xyz(target) if target is not None else c
        x, y = beside_handle(box, t[0], t[1])        # in the half nearer the item (its carrying arm's side)
        return [x, y, lo[2] + 0.015]

    def facts(self) -> dict:
        box = self.task.box(self.actor)
        return {"destination": {"type": self.plugin.type, "box": box, "place_at": self._place_at(box),
                                "rim_z": box["max"][2], "into": self.into}}

    def measured(self) -> dict:
        b = self.task.box(self.actor)
        return {"destination": {"model_id": self.model_id, "center": b["center"],
                                "size": [b["max"][k] - b["min"][k] for k in range(3)]}}


# one class serves every destination type
for _t in SPECS:
    register(type(f"Destination{_t}", (Destination,), {"type": _t}))
