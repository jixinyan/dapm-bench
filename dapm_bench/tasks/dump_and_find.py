"""Induced change: a desk bin holds a pile of small things, the named one at the bottom; empty the bin onto the
table and put that one on the plate. Where it lands is up to physics, possibly behind the bin or under the others,
so the agent must look again after the dump.

The bin is RoboTwin's 063_tabletrashbin (as in its ``dump_bin_bigbin`` task), standing free near the middle of the
table; one arm can pinch a wall's top edge (the oracle takes the far wall, from above), lift it and turn its wrist
to pour it out towards the robot. The things are RoboTwin's small objects (``_scene.SMALL``), stacked in the
middle of the bin: the named one at the bottom, a pack of cards lying lengthwise on it (its end over the cube's
side that faces the robot, which would show over the near rim), the others on that. Easy: the pile stays below the
rim (2-3 things); hard: it may stand up to 2.5 cm above it, so one thing more (3).

Randomness: the bin's place, the named Rubik's cube's model, the cards' model, which other things are in it (as
many as fit, up to the tier's number) and in what order above it, the plate's side.
"""

from __future__ import annotations

import numpy as np
import sapien
from robotwin.envs._base_task import Base_Task
from robotwin.envs.utils import create_actor

from ._scene import BIN, MODEL_IDS, SMALL, footprint
from .base import TABLE_Z, UPRIGHT, BenchTask, quat_mul, quat_z


class dump_and_find(BenchTask, Base_Task):
    name = "dump_and_find"
    capability = "dynamic_adaptation"
    goal = "on(target, plate) ∧ released"

    # -- the task's parameters (a generator varies these) ----------------------------------------------------
    #: at most how many things are in the bin (the named one among them, at the bottom); fewer when the pile would
    #: stand above the rim
    N_THINGS = {"easy": 3, "hard": 4}
    #: the pile's top stays this far below the rim (as stacked, before settling; negative: above it)
    RIM_ROOM = {"easy": 0.0, "hard": -0.025}
    #: where the pile starts above the bin's bottom: the model's collision shape has its floor at 1.5 cm and a loose
    #: 3.4 x 4 cm block floating 2.1-2.9 cm up in its middle; a thing put on the floor is pierced by that block (one
    #: leaning on its edge wedges) and can never leave the bin, so the pile stands on that block, centred
    FLOOR_DZ = 0.030
    THINGS = ("107_soap", "081_playingcards", "073_rubikscube", "112_tea-box", "006_hamburg")
    #: what lies right on the named one: flat, as wide as it and longer; lengthwise towards the robot and this much
    #: nearer it than the named one's middle, its end hides the top of the named one's near side, which the head
    #: camera otherwise sees over the near rim
    COVERS = ("081_playingcards",)
    COVER_DY = 0.01
    #: what the named one may be: a Rubik's cube (two models). A flat or 10 cm long thing lands flat after the pour
    #: and slips out of a pinch from above; the tea box (7.5-7.8 cm) does not leave the tipped bin
    TARGETS = ("073_rubikscube",)
    #: 15 x 15 cm, 14 cm deep. Model 3 (same size) is left out: its collision shape keeps what lies at its bottom
    #: in it even tipped to 125 degrees and shaken, so it cannot be emptied by pouring
    BIN_IDS = (0,)
    #: the bin stands a little towards the plate's side (x times the side), so what is poured out lands within
    #: reach of the arm on that side
    BIN_X = (0.0, 0.05)
    BIN_Y = (0.02, 0.07)
    BIN_MASS = 0.15                   # kg: a light plastic desk bin
    THING_MASS = 0.08                 # kg each (RoboTwin builds them at 10 g)
    MAX_DEPENETRATION = 0.3           # m/s
    #: the plate: to one side, out of the way of what is poured out in front of the bin
    PLATE = (0.33, -0.20)

    def load_actors(self):
        tier = self.bench_tier
        side = 1.0 if np.random.rand() < 0.5 else -1.0
        x, y = side * float(np.random.uniform(*self.BIN_X)), float(np.random.uniform(*self.BIN_Y))
        self.bin_id = int(np.random.choice(self.BIN_IDS))
        self.bin = create_actor(self, pose=sapien.Pose([x, y, TABLE_Z], UPRIGHT), modelname=BIN, convex=True,
                                model_id=self.bin_id)
        bin_body = self.bin.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        bin_body.set_mass(self.BIN_MASS)
        bin_body.set_max_depenetration_velocity(self.MAX_DEPENETRATION)
        bin_body.set_solver_position_iterations(16)
        bin_body.set_sleep_threshold(0.0)            # never asleep: tipped, it carries what is in it along
        self.remember_up(self.bin)
        self.prohibit(self.bin, padding=0.03)
        floor = self.box(self.bin)["min"][2] + self.FLOOR_DZ
        room = self.box(self.bin)["max"][2] - self.RIM_ROOM[tier] - floor
        first = str(np.random.choice(self.TARGETS))
        cover = str(np.random.choice(self.COVERS))
        rest = [str(m) for m in np.random.permutation([m for m in self.THINGS if m not in (first, cover)])]
        drawn = [(m, int(np.random.choice(MODEL_IDS[m]))) for m in [first, cover] + rest]
        # the named one first (at the bottom), its cover, then others while the pile stays within the room
        order, height = drawn[:2], sum(footprint(*d)[2] + 0.004 for d in drawn[:2])
        for model, mid in drawn[2:]:
            h = footprint(model, mid)[2] + 0.004
            if len(order) < self.N_THINGS[tier] and height + h <= room:
                order.append((model, mid))
                height += h
        self.target_model = order[0][0]
        self.item_name = SMALL[self.target_model]
        self.things = []
        z = floor
        for k, (model, mid) in enumerate(order):
            wx, wy, _ = footprint(model, mid)
            # stacked about the bin's axis: the named one square and flat on the block in the middle of the bin's
            # floor, its cover lengthwise towards the robot, the others long side along x, a little turned and off
            # (sideways, or towards the robot: a hand pinching the far wall's edge reaches 2-3 cm into the bin)
            if k == 1:
                turn, dx, dy = (np.pi / 2 if wx > wy else 0.0), 0.0, -self.COVER_DY
            else:
                turn = (float(np.random.uniform(-0.15, 0.15)) if k else 0.0) + (np.pi / 2 if wy > wx else 0.0)
                dx, dy = (float(np.random.uniform(-0.01, 0.01)), float(np.random.uniform(-0.015, -0.005))) if k \
                    else (0.0, 0.0)
            q = quat_mul(quat_z(turn), UPRIGHT)
            thing = create_actor(self, pose=sapien.Pose([x + dx, y + dy, z], q), modelname=model, convex=True,
                                 model_id=mid)
            # centred, just above what is below (its origin need not be at its middle or bottom); it settles before
            # the episode
            v = self.world_vertices(thing)
            p = np.asarray(thing.actor.get_pose().p, float)
            p[0] += x + dx - 0.5 * (v[:, 0].min() + v[:, 0].max())
            p[1] += y + dy - 0.5 * (v[:, 1].min() + v[:, 1].max())
            p[2] += z + 0.004 - v[:, 2].min()
            thing.actor.set_pose(sapien.Pose(p.tolist(), q))
            body = thing.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            body.set_mass(self.THING_MASS)
            # a thing caught between the tipping bin and the table is pushed out gently, not shot off the table
            body.set_max_depenetration_velocity(self.MAX_DEPENETRATION)
            body.set_solver_position_iterations(16)
            # never asleep: one left resting at the bottom would not feel the bin tip and would stay in it
            body.set_sleep_threshold(0.0)
            z = float(self.world_vertices(thing)[:, 2].max())
            self.things.append(thing)
        self.target = self.things[0]
        for a in self.things:
            self.remember_up(a)
        self.add_plate((side * self.PLATE[0], self.PLATE[1]))
        self._dumped = False
        # what is poured out lands in front of the bin: keep that free of dressing
        self.prohibited_area.append([x - 0.25, -0.30, x + 0.25, y + 0.12])

    def task_instruction(self) -> str:
        return f"Empty the bin onto the table and put the {self.item_name} on the plate."

    def key_entity_ids(self) -> list[int]:
        return self.entity_ids(self.target)

    def in_bin(self, actor) -> bool:
        """The actor's centre is inside the bin, in the bin's own frame (so also while it is tipped)."""
        up = self._up_local[id(self.bin)]
        if not hasattr(self, "_bin_shape"):
            v = self.local_vertices(self.bin)
            c = v.mean(axis=0)
            h = (v - c) @ up
            r = np.linalg.norm((v - c) - np.outer(h, up), axis=1)
            self._bin_shape = (c, float(h.min()), float(h.max()), float(np.percentile(r, 95)))
        c, lo, hi, radius = self._bin_shape
        m = self.pose_of(self.bin)
        d = m[:3, :3].T @ (np.asarray(actor.actor.get_pose().p, float) - m[:3, 3]) - c
        h = float(d @ up)
        return bool(lo < h < hi and np.linalg.norm(d - h * up) < radius)

    # -- what the evaluator traces ----------------------------------------------------------------------
    def stages(self) -> dict[str, bool]:
        out = not self.in_bin(self.target)
        if out and not self._dumped:
            self._dumped = True
            self.note_change("dumped", out_of_bin=sum(not self.in_bin(a) for a in self.things))
        table = self.box(self.plate)["min"][2]
        return {"dumped": out, "grasped": self.box(self.target)["min"][2] > table + 0.06,
                "placed": self.on_plate(self.target)}

    def key_positions(self) -> dict[str, list[float]]:
        return {"target": self.xyz(self.target)}

    def hider_states(self) -> dict[str, bool]:
        return {"bin": not self.in_bin(self.target)}

    def oracle_info(self) -> dict:
        def item(a):
            m = self.pose_of(a)
            v = self.local_vertices(a)
            size = v.max(axis=0) - v.min(axis=0)
            return {**self.box(a), "axes": [[float(c) for c in m[:3, k]] for k in range(3)],
                    "size": [float(c) for c in size], "tilt_deg": self.tilt_deg(a)}
        return {"bin": self.box(self.bin), "bin_tilt_deg": self.tilt_deg(self.bin), "target": item(self.target),
                "things": [self.box(a) for a in self.things], "in_bin": [self.in_bin(a) for a in self.things],
                "plate": self.box(self.plate)}

    def check_success(self) -> bool:
        return self.on_plate(self.target) and self.grippers_open()
