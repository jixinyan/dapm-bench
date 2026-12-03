"""Cover with kind ``upturned_cup`` (three identical cups upside down in a row, the item under one) and Swap (the
shell game: the item's cup is held up until ``t_lower``, comes down over the item, and from ``t_shuffle`` the cups
trade places in scripted kinematic swaps, each carrying what it hides). The scene logic of the demo's shell_game
(``load_actors``, ``on_step``) on ``tasks._hide.Cups`` and ``Shuffle``; every random choice comes from the draft.

Covers are listed by *place* (the row position a cup stands at now, nearest home), so ``cover_of_item`` names where
the item is, as the plugins' fake facts do: frozen facts name the start place, live ones the final place."""

from __future__ import annotations

import numpy as np

from dapm_bench.core.draft import Term

from . import Realizer, register

ROW_X = (-0.15, 0.0, 0.15)
#: a longer row (more than three cups): centred, this far apart (the widest cup rim is 8.4 cm)
ROW_SPACING = 0.095
ROW_Y = (-0.05, -0.03)
JITTER_X = (-0.005, 0.005)
RAISE_M = 0.12
#: where a lifted cup is set down, per arm (tasks/shell_game.py ASIDE)
ASIDE = {"left": (-0.24, -0.16), "right": (0.24, -0.16)}
#: a cup lifted this far (its rim above the table) after the covers are free counts as a guess, checked every
#: CHECK_EVERY physics steps (tasks/shell_game.py)
GUESS_M = 0.03
CHECK_EVERY = 25
#: the half size of the table claimed round each set-aside spot (a cup's rim and a hand's clearance)
ASIDE_CLAIM_M = 0.06


def row_x(n: int) -> tuple[float, ...]:
    """The x of the cups' places: the demo's row for three, else ``n`` places ROW_SPACING apart, centred."""
    if n == 3:
        return ROW_X
    return tuple(round((k - (n - 1) / 2) * ROW_SPACING, 6) for k in range(n))


def aside_claims() -> list[list[float]]:
    """Prohibited areas round the set-aside spots: a lifted cup goes down there, so nothing else is built there."""
    return [[x - ASIDE_CLAIM_M, y - ASIDE_CLAIM_M, x + ASIDE_CLAIM_M, y + ASIDE_CLAIM_M] for x, y in ASIDE.values()]


@register
class CupCovers(Realizer):
    kind, type = "concealment", "Cover"

    def build(self) -> None:
        from dapm_bench.tasks._hide import COVERS, Cups, set_kinematic

        from ..scene import lerp

        d, u = self.d, self.d.u
        n = int(d.layout["n_places"])
        y0 = lerp(ROW_Y, u["row.y"])
        xs = row_x(n)
        xys = [(xs[k] + lerp(JITTER_X, u[f"cover.{k}.dx"]), y0) for k in range(n)]
        self.task.prohibited_area.extend(aside_claims())
        moving = "change" in d.plugins
        cover = COVERS[(d.roles["covers"]["model"], int(d.roles["covers"]["id"]))]
        self.cups = Cups(self.task, xys, cover=cover, body="kinematic" if moving else "dynamic",
                         base_z=self.base_z)
        for k, cup in enumerate(self.cups.cups):           # their yaws from the draft (Cups draws numpy's)
            self._turn(cup, 2 * np.pi * u.get(f"cover.{k}.yaw", 0.0))
        self.places = [tuple(self.cups.axis_xy(k)) for k in range(n)]
        self.target_role = d.layout["target"]
        self.target_cup = int(d.hidden.get("start_place", d.hidden.get("place", 0)))
        spec = d.roles[self.target_role]
        item = self.cups.put(self.target_cup, spec["model"], int(spec["id"]), scale=spec["scale"],
                             yaw=float(2 * np.pi * u.get("item.yaw", 0.0)))
        if moving:
            set_kinematic(item, True)
        self.actors[self.target_role] = item
        for k, cup in enumerate(self.cups.cups):
            self.actors[f"cover_{k}"] = cup
        self.freed = not moving              # a Swap realizer frees the covers when its swaps end
        self.guessed: list[int] = []
        self._steps = 0

    def _turn(self, cup, angle: float) -> None:
        """Turn a just-built cup about its own axis (vertical: it stands upside down) to ``angle``."""
        import sapien

        from dapm_bench.tasks.base import quat_mul, quat_z

        from ..scene import settle_at

        entity = getattr(cup, "actor", cup)
        pose = entity.get_pose()
        xy = self.cups.axis_xy(self.cups.cups.index(cup))
        entity.set_pose(sapien.Pose(list(pose.p), quat_mul(quat_z(float(angle)), list(pose.q))))
        settle_at(self.task, cup, tuple(xy), self.cups.base_z + 0.0005)

    # -- reading the scene ---------------------------------------------------------------------------------
    def place_of(self, k: int) -> int:
        """The row place cup ``k`` stands nearest now."""
        xy = self.cups.axis_xy(k)
        return int(np.argmin([np.hypot(xy[0] - p[0], xy[1] - p[1]) for p in self.places]))

    def cup_at(self) -> list[int]:
        """Cup index at each place now (nearest; a place no cup is nearest stays with its own cup)."""
        at = list(range(self.cups.n))
        taken = set()
        for k in range(self.cups.n):
            i = self.place_of(k)
            if i not in taken:
                at[i] = k
                taken.add(i)
        return at

    def item_cup(self) -> int:
        """The cup over the item: the one covering it now, else the cup it was put under (held up, lifted)."""
        k = self.cups.cover_of(self.actors[self.target_role])
        return self.target_cup if k is None else int(k)

    def _cover_facts(self, place: int, k: int) -> dict:
        from dapm_bench.tasks._hide import LIFT_M

        rv = self.cups.reveal_info(k)
        x, y = (float(v) for v in self.cups.axis_xy(k))
        r = self.cups.free_radius(0.0)
        region = {"min": [x - r, y - r, self.cups.base_z], "max": [x + r, y + r, self.cups.base_z + self.cups.height]}
        return {"place": place, "cup": k, "axis": [x, y], "region": region, "resting": self.cups.resting(k),
                "rim_lift": self.cups.rim_lift(k), "height": self.cups.height,
                "reveal": [{"op": "lift_cover", "args": {"cover": place, "grasp": rv["grasp"], "lift": LIFT_M,
                                                          "height": rv["height"]}},
                           {"op": "set_aside", "args": {"cover": place}}]}

    def facts(self) -> dict:
        from dapm_bench.tasks._hide import footprint_of

        at = self.cup_at()
        item = self.actors[self.target_role]
        target = {**self.task.box(item), "grip_yaw": footprint_of(self.task, item)["grip_yaw"]}
        return {"covers": [self._cover_facts(i, k) for i, k in enumerate(at)],
                "cover_of_item": at.index(self.item_cup()) if self.item_cup() in at else self.place_of(self.item_cup()),
                "target": target, "target_grasp": "low", "aside": {a: list(xy) for a, xy in ASIDE.items()},
                "freed": self.freed, "guessed": list(self.guessed)}

    def conds(self) -> dict:
        return {"freed": self.freed, "item_covered": self.cups.cover_of(self.actors[self.target_role]) is not None}

    def on_step(self, t: float, dt: float) -> None:
        self._steps += 1
        if not self.freed or self._steps % CHECK_EVERY:
            return
        for k in range(self.cups.n):
            if k != self.target_cup and k not in self.guessed and self.cups.rim_lift(k) > GUESS_M:
                self.guessed.append(k)

    def holds(self, term: Term):
        if term.pred == "not_lifted" and term.args[:1] == ("other_covers",):
            return not self.guessed
        if term.pred == "revealed" and term.args[0] == self.target_role:
            return self.cups.revealed(self.target_cup)
        if term.pred == "grasped" and term.args[0] == self.target_role:
            from dapm_bench.tasks._hide import raised

            return raised(self.task, self.actors[self.target_role], self.cups.base_z)
        return None

    def hider_states(self) -> dict:
        return self.cups.states()

    def start_codes(self) -> list:
        moving = "change" in self.d.plugins
        if not all(self.cups.resting(k) for k in range(self.cups.n) if not (moving and k == self.target_cup)):
            return ["cover_tilted"]
        return []

    def measured(self) -> dict:
        return {"cups": [[round(float(v), 4) for v in self.cups.axis_xy(k)] for k in range(self.cups.n)],
                "cover": [self.cups.cover.model, self.cups.cover.mid]}


@register
class CupSwaps(Realizer):
    """The shell game's timeline on the covers the concealment realizer built (it is built after them)."""
    kind, type = "change", "Swap"

    def build(self) -> None:
        from dapm_bench.tasks._hide import Shuffle
        from dapm_bench.tasks._hide import Swap as SwapPath

        self.covers = next(r for r in self.task.realizers if isinstance(r, CupCovers))
        dyn = self.d.dynamics
        self.t_lower, self.lower_s, self.t_shuffle = dyn["t_lower"], dyn["lower_s"], dyn["t_shuffle"]
        swaps = [SwapPath(s["a"], s["b"], s["t0"], s["dur"], s["far"], s["near"]) for s in self.d.hidden["swaps"]]
        self.shuffle = Shuffle(self.covers.cups, swaps, places=self.covers.places)
        self.task.prohibited_area.append(self.shuffle.swept(pad=0.02))
        cup = self.covers.cups.cups[self.covers.target_cup]
        self._rest = getattr(cup, "actor", cup).get_pose()
        getattr(cup, "actor", cup).set_pose(self._raised(1.0))

    def _raised(self, frac: float):
        import sapien

        p = np.asarray(self._rest.p, float) + [0.0, 0.0, RAISE_M * float(np.clip(frac, 0.0, 1.0))]
        return sapien.Pose([float(v) for v in p], list(self._rest.q))

    @property
    def end(self) -> float:
        return self.shuffle.end

    def on_step(self, t: float, dt: float) -> None:
        from dapm_bench.tasks._hide import drive_to, set_kinematic

        c = self.covers
        if c.freed:
            return
        t = t + dt
        cup = c.cups.cups[c.target_cup]
        if t < self.t_lower:
            drive_to(cup, self._raised(1.0))
        elif t < self.t_lower + self.lower_s:
            s = (t - self.t_lower) / self.lower_s
            drive_to(cup, self._raised(0.5 + 0.5 * np.cos(np.pi * s)))
        elif t < self.t_shuffle:
            drive_to(cup, self._raised(0.0))
        elif t <= self.end + 0.2:
            self.shuffle.drive(t)
        else:
            c.cups.set_body(False)
            set_kinematic(c.actors[c.target_role], False)
            c.freed = True
            if hasattr(self.task, "note_change"):
                self.task.note_change("covers_swapped", end=self.end)

    def facts(self) -> dict:
        return {"change_end": self.end, "swaps": len(self.shuffle.swaps)}

    def conds(self) -> dict:
        return {"changed": self.covers.freed}

    def holds(self, term: Term):
        if term.pred == "changed":
            return self.covers.freed
        return None

    def measured(self) -> dict:
        return {"change_end": self.end}
