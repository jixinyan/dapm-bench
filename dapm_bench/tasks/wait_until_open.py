"""P5 act in a changing world (F5.3 events and counts, T43): a microwave stands shut with an item inside; at a moment
nobody is told it opens by itself for a while, and only then can the item be taken out and put on the plate.

The microwave is RoboTwin's 044_microwave (either model) at twice its scale, hollow (``_doors.Microwave``, as
``place_in_microwave``): twice, so a level hand fits inside to take the item round its middle. Until the event a
stiff joint drive (``Microwave.hold(0)``) keeps the door shut against any pull an arm can make on the handle
(``tests/sim/test_wait_until_open.py`` pulls ``PULL_N`` on it). At ``t_open`` the drive's target swings to open over
``SWING_S`` and the task declares the change (``door_opened``). Easy: the door opens all the way (the joint's limit,
90 deg) and a softer drive holds it there (``place_in_microwave``'s open door). Hard: it stops at 45 deg and then
stays wherever it is put (no spring, only damping). Half open, it stands across the near left of the opening, and
the gap between its edge and the opening's right side (7-8 cm) is narrower than an open hand: the door has to be
swung open wider (by its handle, or pushed) before a hand can reach in. The door stays open for ``OPEN_WINDOW_S``
(from ``t_open``): then it swings shut again (``door_closing``) on a soft, force-limited drive that stalls against
an arm in its way, and once shut the stiff drive holds it shut again for the rest of the episode.

The key information is when the door opens: it is never shown in advance, so the agent has to keep looking at the
microwave (the door's links are the key entities) and act once it has opened. ``t_open`` is drawn per seed from its
own stream (``event_time``): U(30, 160) s easy, U(40, 350) s hard, never before ``MIN_T_OPEN_S``; the window is 25 s
easy, 60 s hard. The watching oracle needs 10-11 s (easy) and 33-35 s (hard, pushing the door wider) from the door
starting to open to the item being out of the cavity. Nothing is hidden at the start in the passive-check sense
(``passive_check`` is False): the shut microwave is in plain view; what must be perceived is the change. The items
are a round cup (RoboTwin's 021_cup, scaled for a level grasp) or a can (071_can), standing on the cavity floor near
the front; the plate (003_plate) stands to the right of the microwave.

Validity notes: a blind timed policy (start at a fixed time, without looking) succeeds <= 19.2% (easy) and <= 19.4%
(hard) even if it needed no time at all to get the item out: max over T of P(t_open <= T <= t_open + W) = W / range
(``blind_success_rate``; ``tests/test_wait_until_open_window.py``). Waiting out the whole range fails, as the door
has shut again.

Randomness: the microwave model and place, the item and its place in the cavity, the plate's place, ``t_open``.
"""

from __future__ import annotations

import numpy as np
from robotwin.envs._base_task import Base_Task

from ._doors import Microwave
from ._scene import model_size_raw
from .base import TABLE_Z, BenchTask

SIZE = 2.0
#: the microwave's body centre (x) and its door's face (y); as place_in_microwave, where the right arm reaches a
#: level hand in front of the opening and inside
BODY_X = (0.01, 0.04)
FRONT_Y = (-0.04, -0.02)
#: when the door opens (s, uniform per tier), never before MIN_T_OPEN_S, and how long it then stays open (s, from
#: t_open): the window is the oracle's open-to-out time (easy 10-11 s, hard 33-35 s) with a margin, and the range is
#: wide enough that no fixed start time catches the window more than 20% of the time (W / range <= 0.2)
T_OPEN_S = {"easy": (30.0, 160.0), "hard": (40.0, 350.0)}
MIN_T_OPEN_S = 30.0
OPEN_WINDOW_S = {"easy": 25.0, "hard": 60.0}
#: the door swings shut over this long at the end of the window, on a drive whose force limit (N m) lets an arm in its
#: way stop it (about 25-30 N at the handle)
CLOSE_S = 2.0
CLOSE_DRIVE = (50.0, 5.0, 8.0)
#: the random stream ``t_open`` is drawn from (with the episode's seed), apart from the scene's draws
EVENT_STREAM = 6043
#: how far the door opens (deg): None = all the way (the joint's limit)
OPEN_DEG = {"easy": None, "hard": 45.0}
#: the door swings open over this long once the moment has come (s)
SWING_S = 1.5
#: the drive that holds the door shut until then (N m / rad, N m s / rad; its force limit is Microwave.hold's
#: 200 N m), the one that swings it open and (easy) holds it open afterwards (place_in_microwave's), and (hard) the
#: damping of the free door once its swing is over (it stays where it is put)
SHUT_DRIVE = (2.0e4, 200.0)
OPEN_DRIVE = (50.0, 5.0)
FREE_DAMPING = 1.0
#: after the swing, the drive keeps the door at its target this long before (hard) it lets go of it (s)
SETTLE_S = 0.5
#: the door counts as open from this angle (deg): the inside is in view and reachable
OPEN_FROM_DEG = 30.0
#: a pull on the handle (N) more than an arm's grip passes on to it; the shut door must not give more than 2 deg
PULL_N = 150.0
#: what can be inside: how the instruction names it -> (model, ids, diameter to scale it to or None)
ITEMS = {"cup": ("021_cup", (0, 3, 5), (0.068, 0.074)),       # round, no handle; scaled for a level grasp
         "can": ("071_can", (0, 1, 2, 5, 6), None)}           # 6.4-7.3 cm wide, 9.6 cm tall as made
#: the item's centre from the cavity's front (y, m) and from its right wall (x, m: nearer, the right arm's wrist meets
#: the wall's front edge)
ITEM_DEPTH = (0.07, 0.11)
ITEM_FROM_RIGHT = (0.09, 0.15)
#: the plate (x, y of its centre): right of the microwave's opening, in front of its control panel
PLATE_X = (0.20, 0.25)
PLATE_Y = (-0.24, -0.18)


def blind_success_rate(tier: str, t_reach: float = 0.0) -> float:
    """The best chance a policy that starts at one fixed time T, without looking, has to find the door open long
    enough: max over T of P(t_open <= T <= t_open + W - t_reach) for t_open ~ U(lo, hi), = (W - t_reach) / (hi - lo)."""
    lo, hi = T_OPEN_S[tier]
    return float(min(max(0.0, OPEN_WINDOW_S[tier] - t_reach), hi - lo) / (hi - lo))


def event_time(seed: int, tier: str) -> float:
    """The moment (s) the door of the episode with this seed opens: its own random stream, the tier's range."""
    lo, hi = T_OPEN_S[tier]
    u = float(np.random.default_rng([EVENT_STREAM, int(seed)]).random())
    return float(max(MIN_T_OPEN_S, lo + u * (hi - lo)))


class wait_until_open(BenchTask, Base_Task):
    name = "wait_until_open"
    capability = "act_in_changing_world"
    goal = "on(item, plate) ∧ released"
    #: the key information (when the door opens) is a change, not something hidden in the start state
    passive_check = False
    swing_s = SWING_S

    def setup_demo(self, bench_tier: str = "easy", **kwargs) -> None:
        self.episode_seed = int(kwargs.get("seed", 0))
        super().setup_demo(bench_tier, **kwargs)

    def load_actors(self):
        tier = self.bench_tier
        self.t_open = event_time(self.episode_seed, tier)
        #: "shut" -> "swing" (opening) -> "open" -> "closing" -> "shut_again"
        self._phase = "shut"
        self._opened_at: float | None = None
        self._closing: tuple[float, float] | None = None       # (when it started to close, the angle then)
        model = int(np.random.randint(2))
        x = float(np.random.uniform(*BODY_X))
        front = float(np.random.uniform(*FRONT_Y))
        self.microwave = Microwave(self, (x, front + Microwave.front_to_centre(model, SIZE)), model=model, size=SIZE)
        mw = self.microwave
        mw.hold(0.0, stiffness=SHUT_DRIVE[0], damping=SHUT_DRIVE[1])
        self.prohibited_area.append(mw.footprint(swing=True))
        # the item, upright on the cavity floor near the front
        self.item_name = str(np.random.choice(list(ITEMS)))
        model_name, ids, diameter = ITEMS[self.item_name]
        mid = int(np.random.choice(ids))
        raw = model_size_raw(model_name, mid)
        scale = None
        if diameter is not None:
            s = float(np.random.uniform(*diameter)) / float(max(raw[0], raw[2]))
            scale = (s, s, s)
        b = mw.inside_box()
        ix = b["max"][0] - float(np.random.uniform(*ITEM_FROM_RIGHT))
        iy = b["min"][1] + float(np.random.uniform(*ITEM_DEPTH))
        at = ((ix - b["min"][0]) / (b["max"][0] - b["min"][0]), (iy - b["min"][1]) / (b["max"][1] - b["min"][1]))
        self.item = mw.put(0, model_name, mid, at=at, yaw=float(np.random.uniform(-np.pi, np.pi)), scale=scale)
        v = self.world_vertices(self.item)
        self.item_d = float(max(v[:, 0].max() - v[:, 0].min(), v[:, 1].max() - v[:, 1].min()))
        self.item_h = float(v[:, 2].max() - v[:, 2].min())
        # the plate, and the way from the opening to it (kept clear of the dressing)
        px, py = float(np.random.uniform(*PLATE_X)), float(np.random.uniform(*PLATE_Y))
        self.add_plate((px, py))
        self.prohibited_area.append([b["min"][0] - 0.05, -0.35, max(b["max"][0], px) + 0.15, mw.front_y()])

    # -- the event ---------------------------------------------------------------------------------------------
    def event_time(self) -> float:
        return float(self.t_open)

    def open_target(self) -> float:
        """The door's angle once open (rad)."""
        deg = OPEN_DEG[self.bench_tier]
        return self.microwave.max_door() if deg is None else float(np.radians(deg))

    def window_end(self) -> float:
        """When the door starts to swing shut again (s)."""
        return float(self.t_open + OPEN_WINDOW_S[self.bench_tier])

    def on_step(self, sim_time: float, dt: float) -> None:
        mw = self.microwave
        phase = self._phase
        if phase == "shut":
            if sim_time + 1e-9 < self.t_open:
                return
            self._opened_at, self._phase = float(sim_time), "swing"
            mw.joint.set_drive_properties(stiffness=OPEN_DRIVE[0], damping=OPEN_DRIVE[1], force_limit=200.0)
            self.note_change("door_opened", door_deg=float(np.degrees(self.open_target())))
            phase = "swing"
        if phase == "swing":
            f = min(1.0, (sim_time - self._opened_at) / SWING_S)
            mw.joint.set_drive_target(float(self.open_target() * f * f * (3.0 - 2.0 * f)))
            if sim_time - self._opened_at >= SWING_S + SETTLE_S:
                self._phase = "open"
                if OPEN_DEG[self.bench_tier] is not None:       # half open: from now on it stays where it is put
                    mw.joint.set_drive_properties(stiffness=0.0, damping=FREE_DAMPING, force_limit=200.0)
        if self._phase in ("swing", "open") and sim_time + 1e-9 >= self.window_end():
            # the window is over: swing shut on a soft drive that an arm in the way can stop
            self._phase, self._closing = "closing", (float(sim_time), mw.door())
            k, d, limit = CLOSE_DRIVE
            mw.joint.set_drive_properties(stiffness=k, damping=d, force_limit=limit)
            self.note_change("door_closing", door_deg=float(np.degrees(mw.door())))
        if self._phase == "closing":
            t0, q0 = self._closing
            f = min(1.0, (sim_time - t0) / CLOSE_S)
            mw.joint.set_drive_target(float(q0 * (1.0 - f * f * (3.0 - 2.0 * f))))
            if f >= 1.0 and mw.is_closed():                      # shut: held shut again, as before the event
                self._phase = "shut_again"
                mw.joint.set_drive_properties(stiffness=SHUT_DRIVE[0], damping=SHUT_DRIVE[1], force_limit=200.0)
                mw.joint.set_drive_target(0.0)

    # -- what the benchmark asks -----------------------------------------------------------------------------------
    def task_instruction(self) -> str:
        return f"When the microwave opens, take the {self.item_name} out and put it on the plate."

    def key_entity_ids(self) -> list[int]:
        return self.microwave.door_entity_ids()

    def door_open(self) -> bool:
        return bool(self.microwave.door() >= np.radians(OPEN_FROM_DEG))

    def item_inside(self) -> bool:
        return self.microwave.contains(self.item.get_pose().p, margin=0.01)

    def check_success(self) -> bool:
        return self.on_plate(self.item) and self.grippers_open()

    # -- what the evaluator traces ----------------------------------------------------------------------------------
    def stages(self) -> dict[str, bool]:
        low = float(self.world_vertices(self.item)[:, 2].min())
        return {"opened": self.door_open(), "lifted": low > self.microwave.floor_z() + 0.01 and self.item_inside(),
                "out": not self.item_inside(), "placed": self.on_plate(self.item)}

    def key_positions(self) -> dict[str, list[float]]:
        return {"item": self.xyz(self.item), "handle": [float(v) for v in self.microwave.handle_point()]}

    def hider_states(self) -> dict[str, bool]:
        return {"microwave": self.door_open()}

    def oracle_info(self) -> dict:
        """The door as it is now (never when it will open), the plate, and the item once the door is open (the
        door is opaque: before that nothing shows where in the microwave it stands)."""
        mw = self.microwave
        item = None
        if self.door_open():
            v = self.world_vertices(self.item)
            lo, hi = v.min(axis=0), v.max(axis=0)
            item = {"name": self.item_name, "center": [float(c) for c in (lo + hi) / 2], "bottom_z": float(lo[2]),
                    "top_z": float(hi[2]), "diameter": self.item_d, "height": self.item_h,
                    "inside": self.item_inside()}
        return {"door_deg": float(np.degrees(mw.door())), "door_open": self.door_open(), "microwave": mw.oracle_info(),
                "item": item, "plate": self.box(self.plate), "on_plate": self.on_plate(self.item),
                "table_z": float(TABLE_Z + self.table_z_bias)}
