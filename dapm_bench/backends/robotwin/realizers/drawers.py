"""ClosedPlace with kind ``drawer``: one or two RoboTwin cabinets (036_cabinet, three drawers each) beside the
table's middle, fronts towards the robot, every drawer closed; the target lies in the drawer the draft's Z names,
decoys in theirs. The scene logic of the demo's drawer_fetch (``load_actors``, ``CabinetTask.build_cabinets``,
``put_in``), with every random choice taken from the draft (``layout``, ``u``, ``hidden``)."""

from __future__ import annotations

import numpy as np

from dapm_bench.core.draft import Term

from . import Realizer, register

#: a cabinet's centre: |x| (on its side of the table's middle) and y; where in a drawer the target lies (fractions
#: of the inside's x and y extent, low y = the front); where decoys lie (tasks/drawer_fetch.py)
CABINET_X = (0.12, 0.14)
CABINET_Y = (0.06, 0.08)
AT_X, AT_Y = (0.47, 0.53), (0.1, 0.4)
DECOY_AT = (0.5, 0.25)
ITEM_FRICTION = 1.0
#: the look point: this far above a drawer's floor (oracles/drawer_fetch.py look_into)
LOOK_ABOVE_FLOOR = 0.02


@register
class Drawers(Realizer):
    kind, type = "concealment", "ClosedPlace"

    def build(self) -> None:
        from ..scene import lerp
        from ..vendor._cabinet import TRAVEL, Cabinet

        d, u = self.d, self.d.u
        size = float(self.plugin.get("size", 0.7))
        self.cabinets = []
        for side in d.layout["cabinet_sides"]:
            xy = (float(side) * lerp(CABINET_X, u["cabinet.x"]), lerp(CABINET_Y, u["cabinet.y"]))
            cab = Cabinet(self.task, xy, size=size, travel=TRAVEL)
            self.task.prohibited_area.append(cab.footprint(pulled=cab.max_travel() + 0.04))
            self.cabinets.append(cab)
        self.places = [(c, k) for c, cab in enumerate(self.cabinets) for k in range(cab.n)]
        self.target_role = d.layout["target"]
        self.target_place = int(d.hidden["place"])
        at = (lerp(AT_X, u["item.at_x"]), lerp(AT_Y, u["item.at_y"]))
        self.actors[self.target_role] = self._put(self.places[self.target_place], d.roles[self.target_role], at)
        self.decoy_places = {}
        for i, p in enumerate(d.hidden.get("decoy_places", [])):
            role = f"decoy_{i}"
            if role in d.roles:
                self.actors[role] = self._put(self.places[int(p)], d.roles[role], DECOY_AT)
                self.decoy_places[role] = int(p)

    def _put(self, place, spec: dict, at):
        from ..scene import set_friction
        from ..vendor._cabinet import make_upright, rel_scale

        model, mid, k = spec["model"], int(spec["id"]), spec["scale"]
        scale = k if spec.get("absolute") else rel_scale(model, mid, k)
        cab = self.cabinets[place[0]]
        if spec.get("upright"):
            # RoboTwin stands a stapler with its length along model z: a quarter turn lays that along the pull (y)
            actor = cab.put_made(place[1], make_upright(self.task, model, mid, scale=scale, yaw=np.pi / 2), at=at)
        else:
            actor = cab.put(place[1], model, mid, scale=scale, at=at)
        set_friction(actor, ITEM_FRICTION)
        return actor

    # -- reading the scene ---------------------------------------------------------------------------------
    def where(self, actor):
        """The place index whose drawer holds the actor's centre, or None."""
        p = self.task.box(actor)["center"]
        for i, (c, k) in enumerate(self.places):
            if self.cabinets[c].drawer_of(p) == k:
                return i
        return None

    def _place_facts(self, i: int) -> dict:
        from ..vendor._cabinet import NAMES

        c, k = self.places[i]
        cab = self.cabinets[c]
        inside = cab.inside_box(k)
        inside["centre"] = [inside["center"][0], inside["center"][1], inside["min"][2] + LOOK_ABOVE_FLOOR]
        return {"name": NAMES[k], "cabinet": c, "drawer": k, "handle": [float(v) for v in cab.handle_point(k)],
                "face_y": cab.front_y(), "travel": cab.travel(k), "open_fraction": cab.open_fraction(k),
                "inside": inside, "pull": cab.reveal_info(k),
                "reveal": [{"op": "open_drawer", "args": {"place": i}}]}

    def facts(self) -> dict:
        places = [self._place_facts(i) for i in range(len(self.places))]
        item = self.actors[self.target_role]
        held_in = self.where(item)
        return {"places": places, "target_place": self.target_place, "target": self.task.box(item),
                "target_grasp": "from_drawer" if held_in is not None else "top",
                "inside": places[self.target_place]["inside"]}

    def conds(self) -> dict:
        c, k = self.places[self.target_place]
        return {"revealed": self.cabinets[c].revealed(k),
                "taken_out": self.where(self.actors[self.target_role]) is None}

    def holds(self, term: Term):
        if term.pred not in ("revealed", "taken_out") or term.args[0] not in self.actors:
            return None
        role = term.args[0]
        place = self.target_place if role == self.target_role else self.decoy_places.get(role)
        if term.pred == "revealed":
            c, k = self.places[place]
            return self.cabinets[c].revealed(k)
        return self.where(self.actors[role]) is None

    def hider_states(self) -> dict:
        from ..vendor._cabinet import NAMES

        return {f"cabinet {c} {NAMES[k]}": self.cabinets[c].revealed(k) for c, k in self.places}

    def palm_codes(self) -> list:
        """``ungraspable:palm`` when a straight-down pick of the target would put the palm on the drawer's walls
        (backends/robotwin/grasp.py: the measured gripper)."""
        from ..grasp import palm_clear

        c, k = self.places[self.target_place]
        ok = palm_clear(self.task.box(self.actors[self.target_role]), self.cabinets[c].inside_box(k))
        return [] if ok else ["ungraspable:palm"]

    def start_codes(self) -> list:
        codes = self.palm_codes()
        if not all(cab.all_closed() for cab in self.cabinets):
            codes.append("not_closed")
        for cab in self.cabinets:
            if not all(cab.fits(k, a) for k, actors in cab.contents.items() for a in actors):
                codes.append("sticks_out")
                break
        return codes

    def measured(self) -> dict:
        return {"cabinets": [[round(float(v), 4) for v in cab.to_world([0, 0, 0])[:2]] for cab in self.cabinets],
                "target": self.task.box(self.actors[self.target_role])["center"]}


#: InsideTall in open drawers (tasks/in_drawer_pick.py): RoboTwin's cabinet at its own size beside the table (one,
#: or with ``cabinets: 2`` one on each side as in demo v0.2), the same drawer of each pulled out to the model's own
#: stop; what lies in them is seen only from close above their high front panels. The decision's
#: ``hidden["place_slots"]`` lists each place's roles, the target's place first: the first ``len(middle)`` of a place
#: lie across the drawer's middle (the target in its place's middle spot Z), the rest along its side walls
BATTERY_K = 0.026


@register
class OpenDrawer(Drawers):
    kind, type = "concealment", "InsideTall"

    def build(self) -> None:
        from ..scene import lerp
        from ..vendor._cabinet import MODEL_TRAVEL, Cabinet

        d, u, cfg = self.d, self.d.u, self.plugin
        two = int(cfg.get("cabinets", 1)) == 2
        sides = d.layout["cabinet_sides"] if two else [d.layout["cabinet_side"]]
        key = (lambda c, k: f"cabinet.{c}.{k}") if two else (lambda c, k: f"cabinet.{k}")
        self.cabinets = []
        self.drawer = int(cfg.get("drawer", 1))
        for c, side in enumerate(sides):
            xy = (float(side) * lerp(cfg.get("cabinet_x", [0.22, 0.24]), u[key(c, "x")]),
                  lerp(cfg.get("cabinet_y", [0.15, 0.17]), u[key(c, "y")]))
            cab = Cabinet(self.task, xy, size=float(cfg.get("size", 1.0)), travel=MODEL_TRAVEL)   # the model's stop
            self.task.prohibited_area.append(cab.footprint(pulled=cab.max_travel() + 0.04))
            cab.set_travel(self.drawer, cab.max_travel())
            self.cabinets.append(cab)
        self.places = [(c, self.drawer) for c in range(len(self.cabinets))]
        self.target_place = int(d.hidden.get("target_place", 0))
        self.target_role = d.layout["target"]
        middle = [tuple(m) for m in cfg.get("middle", [[0.5, 0.27], [0.5, 0.52]])]
        side_y, jitter = cfg.get("side_y", [0.15, 0.42]), float(cfg.get("jitter", 0.01))
        groups = d.hidden.get("place_slots") or [d.hidden["slots"]]
        order = [self.target_place] + [p for p in range(len(self.places)) if p != self.target_place]
        self.decoy_places = {}
        for place, roles in zip(order, groups):
            walls = list(cfg.get("sides", [0.08, 0.92]))
            spot = (lambda i, a, place=place: u[f"spot.{place}.{i}.{a}"]) if two else (lambda i, a: u[f"spot.{i}.{a}"])
            if u[key(place, "flip") if two else "sides.flip"] >= 0.5:
                walls.reverse()
            for i, role in enumerate(roles):
                jx, jy = lerp((-jitter, jitter), spot(i, "x")), lerp((-jitter, jitter), spot(i, "y"))
                if i < len(middle):
                    at, along = (middle[i][0] + jx, middle[i][1] + jy), "x"
                else:
                    at, along = (walls[(i - len(middle)) % len(walls)] + jx, lerp(side_y, spot(i, "y"))), "y"
                self.actors[role] = self._put_lying(place, d.roles[role], at, along)
                if role != self.target_role:
                    self.decoy_places[role] = place

    def _put_lying(self, place: int, spec: dict, at, along: str):
        from ..scene import set_friction
        from ..vendor._cabinet import rel_scale

        model, mid = spec["model"], int(spec["id"])
        k = spec.get("scale", BATTERY_K)
        scale = k if spec.get("absolute") else rel_scale(model, mid, k)
        c, drawer = self.places[place]
        actor = self.cabinets[c].put(drawer, model, mid, scale=scale, at=at, long_along=along)
        set_friction(actor, ITEM_FRICTION)
        return actor

    def facts(self) -> dict:
        out = super().facts()
        out["target_grasp"] = "in_drawer" if out["target_grasp"] == "from_drawer" else "top"
        out["target_slot"] = int(self.d.hidden["target_slot"])
        return out

    def holds(self, term: Term):
        if term.pred == "inside" and term.args[0] == "others":
            # every other item still in its own drawer
            return all(self.where(self.actors[role]) == place for role, place in self.decoy_places.items())
        return super().holds(term)

    def start_codes(self) -> list:
        """The demo's cabinet cue checks (vendor/_cabinet.drawers_clue): any other drawer open, a single open drawer
        holding items (it points at them), open drawers pulled out to different stops, an item sticking out."""
        from ..vendor._cabinet import OPEN_ALIKE_M

        codes = self.palm_codes()
        if not all(cab.is_closed(k) for cab in self.cabinets for k in range(cab.n) if k != self.drawer):
            codes.append("not_closed")
        holding = [p for p, (c, k) in enumerate(self.places) if self.cabinets[c].contents.get(k)]
        if len(holding) == 1:
            codes.append("clue:lone_open")
        travels = [self.cabinets[c].travel(k) for c, k in self.places]
        if max(travels) - min(travels) > OPEN_ALIKE_M:
            codes.append("clue:open_unlike")
        if not all(self.cabinets[c].fits(k, a) for c, k in self.places for a in self.cabinets[c].contents.get(k, ())):
            codes.append("sticks_out")
        return codes
