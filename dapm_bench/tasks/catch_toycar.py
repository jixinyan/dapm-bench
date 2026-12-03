"""Concurrency: a toy car drives about the table by itself, stopping and going, in and out of the arms' reach and
behind a wall of books; catch it and put it in the box.

The car (RoboTwin's 057_toycar) is driven kinematically by :class:`._motion.PathMover` along a random walk over
*stations*: some within the arms' reach, some on the far side out of it, two on the road right behind the wall
(:class:`._occluders.OccluderRow`, two books standing edge to edge on the table, so nothing shows under it) where
no start camera sees it. It stands at each station for a while, then drives on, round the wall's ends. It never
parks for good, so what a look shows is out of date before a look-then-act cycle ends. It starts driving at
``START_S`` (the same simulated time for every method); before that it stands hidden behind the wall. When the
fingers of one gripper pinch it, the drive lets go of it and it is an ordinary object.

Randomness: the wall's place and books, the stations' jitter, the walk (order, speeds, stops), the car and box models.
Hard: faster, shorter stops, and the walk goes behind the wall more often and stays there longer.
"""

from __future__ import annotations

import numpy as np
import sapien
from robotwin.envs._base_task import Base_Task
from robotwin.envs.utils import create_actor

from ._motion import PathMover, route_legs, station_walk
from ._occluders import BOOKS, OccluderRow
from ._scene import create_scaled, get_available_model_ids, model_bottom, model_size, model_size_raw
from .base import TABLE_Z, UPRIGHT, BenchTask, quat_mul, quat_z

CAR = "057_toycar"
BOX, BOX_IDS = "062_plasticbox", (0, 1, 3)   # about 19 x 15 cm, 7 cm deep
#: the box: at the front, where either arm reaches it (x jittered)
BOX_XY = (0.0, -0.26)
#: the simulated time the car starts driving (the world runs about 20 s before an agent's first cell)
START_S = 22.0
SPEED = {"easy": (0.03, 0.05), "hard": (0.06, 0.09)}         # m/s
STOP = {"easy": (3.0, 6.0), "hard": (1.5, 3.0)}               # s at a station
HIDDEN_STOP = {"easy": (3.0, 6.0), "hard": (5.0, 9.0)}        # s behind the wall
LEGS = 80                                                     # far more than 600 s of driving
#: stations within reach (x, y), mirrored on both sides; they are jittered per episode
REACH = ((-0.22, -0.03), (0.22, -0.03), (-0.13, 0.02), (0.13, 0.02), (-0.06, -0.07), (0.06, -0.07))
JITTER = 0.02
#: how much likelier a station within reach is than another, coming from the back road
REACH_PULL = 3.0
#: the car keeps this far from the wall, along x (its half length and a margin) and along y (its half
#: width and a margin)
CLEAR = (0.065, 0.045)


class catch_toycar(BenchTask, Base_Task):
    name = "catch_toycar"
    capability = "concurrency"
    passive_check = True
    goal = "inside(car, box) ∧ released"
    #: the car's route covers most of the table, so fewer everyday things fit about it
    dressing = (2, 5)

    # -- the task's parameters (a generator varies these) ----------------------------------------------------
    #: the wall: its centre (x), its front face (y), its two books' widths; the hidden stations are on the road
    #: right behind it
    WALL_X = (-0.10, 0.10)
    WALL_Y = (0.13, 0.15)
    BOOK_WIDTH = (0.15, 0.18)

    def load_actors(self):
        rng = np.random
        self.wall = OccluderRow(self, 2, float(rng.uniform(*self.WALL_X)), float(rng.uniform(*self.WALL_Y)), 0.002,
                                rng.uniform(*self.BOOK_WIDTH, 2), rng.choice(list(BOOKS), 2), reveal="look")
        boxes = [self.box(b) for b in self.wall.books]
        sb = {"min": [min(b["min"][i] for b in boxes) for i in range(3)],
              "max": [max(b["max"][i] for b in boxes) for i in range(3)]}
        sx = 0.5 * (sb["min"][0] + sb["max"][0])
        self.wall_box = sb
        # the back road behind the wall: two stations in its shadow, one beyond each of its ends
        back = sb["max"][1] + CLEAR[1] + 0.012
        hidden = [(sx - 0.065, back), (sx + 0.065, back)]
        far = [(max(sx - 0.33, -0.38), back), (min(sx + 0.33, 0.38), back)]
        reach = [(x + rng.uniform(-JITTER, JITTER), y + rng.uniform(-JITTER, JITTER)) for x, y in REACH]
        self.stations = [tuple(map(float, s)) for s in hidden + far + reach]
        self.hidden_ids = (0, 1)
        self.reach_ids = tuple(range(4, len(self.stations)))
        lo = (sb["min"][0] - CLEAR[0], sb["min"][1] - CLEAR[1])
        hi = (sb["max"][0] + CLEAR[0], sb["max"][1] + CLEAR[1])
        self.legs = self._walk(rng, lo, hi)
        mid = int(rng.choice(get_available_model_ids(CAR)))
        z = -model_bottom(CAR, mid) + 0.002
        s0 = model_size(CAR, mid) / model_size_raw(CAR, mid)          # the model's own scale
        self.car = create_scaled(self, PathMover.start_pose(self.legs, z), CAR, mid, s0, body="kinematic")
        self.mover = PathMover(self, self.car, self.legs, z)
        self._t = 0.0
        bid = int(rng.choice(BOX_IDS))
        bx = BOX_XY[0] + float(rng.uniform(-0.03, 0.03))
        self.box_actor = create_actor(self, pose=sapien.Pose([bx, BOX_XY[1], TABLE_Z], UPRIGHT),
                                      modelname=BOX, convex=True, is_static=True, model_id=bid)
        self.prohibit(self.box_actor, padding=0.02)
        for b in self.wall.books:
            self.prohibit(b, padding=0.02)
        xs = [s[0] for s in self.stations]
        ys = [s[1] for s in self.stations]
        self.prohibited_area.append([min(xs) - 0.08, min(ys) - 0.08, max(xs) + 0.08, max(ys) + 0.08])
        self._fingers = None

    def _walk(self, rng, lo, hi):
        """The car's legs: a random walk over the stations, round the wall (by one of its corners), never through
        it; from the back road it mostly comes forward into reach; hard: it goes into hiding more often."""
        tier = self.bench_tier

        def weight(cur, j):
            return ((REACH_PULL if cur not in self.reach_ids and j in self.reach_ids else 1.0)
                    * (2.0 if self.hard and j in self.hidden_ids else 1.0))

        def stop(cur):
            return HIDDEN_STOP[tier] if cur in self.hidden_ids else STOP[tier]

        start = int(rng.choice(self.hidden_ids))
        points, speeds, stops = station_walk(rng, self.stations, start, LEGS, SPEED[tier], stop, weight=weight,
                                             avoid=(lo, hi), bounds=((-0.45, 0.45), (-0.3, 0.3)))
        heading0 = float(np.arctan2(points[1][1] - points[0][1], points[1][0] - points[0][0]))
        return route_legs(points, speeds, stops, START_S, heading0)

    # -- the drive and its release -------------------------------------------------------------------
    def _finger_links(self) -> dict:
        if self._fingers is None:
            self._fingers = {}
            for arm, gripper in (("left", self.robot.left_gripper), ("right", self.robot.right_gripper)):
                self._fingers[arm] = {j[0].get_child_link() for j in gripper}
        return self._fingers

    def pinched(self) -> bool:
        """Two finger links of one gripper touch the car."""
        car = self.car.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        touching = {"left": set(), "right": set()}
        fingers = self._finger_links()
        for c in self.scene.get_contacts():
            a, b = c.bodies
            other = b if a is car else a if b is car else None
            if other is None:
                continue
            for arm, links in fingers.items():
                if other in links:
                    touching[arm].add(id(other))
        return any(len(v) >= 2 for v in touching.values())

    def on_step(self, sim_time: float, dt: float) -> None:
        self._t = sim_time
        leg = self.mover.leg_at(sim_time)
        if leg is not getattr(self, "_leg", None) and sim_time >= leg.t0:
            self._leg = leg
            if self.mover.released_at is None and leg.stop and self.stations.index(leg.a) in self.hidden_ids:
                self.note_change("out_of_sight", at=list(leg.a))
        if self.mover.released_at is None:
            self._steps = getattr(self, "_steps", 0) + 1
            if self._steps % 5 == 0 and self.pinched():
                self.mover.release(sim_time)
                return
        self.mover.step(sim_time, dt)

    # -- what the evaluator traces ----------------------------------------------------------------------
    def stages(self) -> dict[str, bool]:
        lifted = self.box(self.car)["min"][2] > self.box(self.box_actor)["min"][2] + 0.05
        return {"caught": self.mover.released_at is not None, "lifted": bool(lifted), "placed": self.in_box()}

    def key_positions(self) -> dict[str, list[float]]:
        return {"car": self.xyz(self.car)}

    # -- what the benchmark asks -------------------------------------------------------------------------
    def task_instruction(self) -> str:
        return "Catch the toy car and put it in the box."

    def key_entity_ids(self) -> list[int]:
        return self.entity_ids(self.car)

    def oracle_info(self) -> dict:
        return {"car": self.box(self.car), "car_xyz": self.xyz(self.car), "box": self.box(self.box_actor),
                "stations": [list(s) for s in self.stations], "reach_ids": list(self.reach_ids),
                "hidden_ids": list(self.hidden_ids), "start_s": START_S, "wall": self.wall_box,
                "route": self.mover.oracle(self._t)}

    def in_box(self) -> bool:
        b = self.box(self.box_actor)
        p = np.asarray(self.car.actor.get_pose().p, float)
        return bool(b["min"][0] + 0.02 < p[0] < b["max"][0] - 0.02 and b["min"][1] + 0.02 < p[1] < b["max"][1] - 0.02
                    and p[2] < b["max"][2] + 0.01)

    def check_success(self) -> bool:
        return self.in_box() and self.grippers_open()
