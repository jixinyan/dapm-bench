"""Dynamic: three objects ride a turning turntable, partly behind a screen; take the named one off and put it on
the plate.

The turntable is :class:`._motion.Turntable` (RoboTwin's plate built 30 cm wide, turned kinematically; nothing new
is modelled); the screen is RoboTwin's 097_screen, made taller. It turns stop and go: every 3-8 s its rate changes
(pause, half, full; hard: also back, after 30 s at the full rate), so the time an agent starts does not matter, and
an old look does not tell where an object is now. Randomness: the direction, phase and rate schedule, which object
is asked for, the models.

The key information is where the named object is *now* (its key entity is that object). It is not hidden at the
start by design (``passive_check`` is False): the object may well be in view then. What the robot must perceive
actively is its motion. Every object rides the same ring, and once per turn it passes behind the screen, out of the
head camera's sight (``tests/sim/test_turntable_pick.py`` measures this on every dev seed); it can only be grasped
on the near right of the ring, so a grasp must be timed to where the object will be, from a fresh look, and an
object last seen before it went behind the screen has to be found again.
"""

from __future__ import annotations

import numpy as np
import sapien
from robotwin.envs._base_task import Base_Task
from robotwin.envs.utils import create_actor

from ._motion import Turntable, stop_go_schedule
from ._scene import MODEL_IDS, SMALL, create_scaled, model_size, model_size_raw
from .base import TABLE_Z, UPRIGHT, BenchTask, quat_mul, quat_z

CENTER = (0.0, 0.13)
RADIUS = 0.15
RING = 0.08                       # where the objects stand, from the centre
#: the turntable's rate: it changes every few seconds (stop and go) to one of LEVELS times the tier's top rate, so
#: where an object is cannot be worked out from an old look (hard: it also turns back)
DEG_PER_S = {"easy": 4.0, "hard": 10.0}
LEVELS = {"easy": (0.0, 0.5, 1.0), "hard": (-0.5, 0.0, 0.5, 1.0)}
#: hard: until then it turns steadily at the full rate, so a look at the start is out of date (by 100+ degrees) before
#: anyone can act on it (it may turn back later, and come by again)
LEAD_S = {"easy": 0.0, "hard": 30.0}
SEGMENT_S = (3.0, 8.0)
SCHEDULE_S = 700.0
OBJECTS = {"071_can": "can", "073_rubikscube": SMALL["073_rubikscube"], "112_tea-box": SMALL["112_tea-box"]}
SCREEN, SCREEN_ID = "097_screen", 3   # 38 cm wide (turned along x), 27 cm tall as made
#: the screen made taller (35 cm), so what rides the left third of the turntable is out of the head camera's sight
SCREEN_HEIGHT = 1.3
DROP_XY = (0.22, -0.15)


class turntable_pick(BenchTask, Base_Task):
    name = "turntable_pick"
    capability = "dynamic_adaptation"
    passive_check = False
    goal = "on(target, plate) ∧ released"

    def load_actors(self):
        turn_dir = 1.0 if np.random.rand() < 0.5 else -1.0
        phase0 = float(np.random.uniform(0, 2 * np.pi))
        tier = self.bench_tier
        schedule = stop_go_schedule(np.random, DEG_PER_S[tier], SCHEDULE_S, SEGMENT_S, LEVELS[tier], turn_dir,
                                    lead_s=LEAD_S[tier])
        self.turntable = Turntable(self, CENTER, RADIUS, schedule, phase0)
        self.turn_dir = turn_dir
        self.table = self.turntable.actor
        self.prohibit(self.table, padding=0.03)
        self.items, self.names = [], []
        top = TABLE_Z + 0.02
        for k, (model, desc) in enumerate(OBJECTS.items()):
            a = phase0 + 2 * np.pi * k / 3
            xy = (CENTER[0] + RING * np.cos(a), CENTER[1] + RING * np.sin(a))
            ids = MODEL_IDS.get(model) or (0,)
            self.items.append(create_actor(self, pose=sapien.Pose([float(xy[0]), float(xy[1]), top], UPRIGHT),
                                           modelname=model, convex=True, model_id=int(np.random.choice(ids))))
            self.names.append(desc)
        self.target = int(np.random.randint(len(self.items)))
        turned = quat_mul(quat_z(np.pi / 2), UPRIGHT)
        s0 = model_size(SCREEN, SCREEN_ID) / model_size_raw(SCREEN, SCREEN_ID)      # the model's own scale
        self.screen = create_scaled(self, sapien.Pose([CENTER[0] - 0.17, CENTER[1] - RADIUS - 0.075, TABLE_Z], turned),
                                    SCREEN, SCREEN_ID, (s0[0], s0[1] * SCREEN_HEIGHT, s0[2]), body="static")
        self.prohibit(self.screen, padding=0.02)
        self.add_plate(DROP_XY)

    def on_step(self, sim_time: float, dt: float) -> None:
        self.turntable.step(sim_time, dt)

    def task_instruction(self) -> str:
        return f"Take the {self.names[self.target]} off the turntable and put it on the plate."

    def key_entity_ids(self) -> list[int]:
        return self.entity_ids(self.items[self.target])

    def azimuth_deg(self, k: int) -> float:
        return self.turntable.azimuth_deg(self.items[k])

    # -- what the evaluator traces ----------------------------------------------------------------------
    def stages(self) -> dict[str, bool]:
        item = self.items[self.target]
        top = self.box(self.turntable.actor)["max"][2]
        return {"grasped": self.box(item)["min"][2] > top + 0.03, "placed": self.on_plate(item)}

    def key_positions(self) -> dict[str, list[float]]:
        return {"target": self.xyz(self.items[self.target])}

    def oracle_info(self) -> dict:
        k = self.target
        return {**self.turntable.oracle(), "target": self.box(self.items[k]), "azimuth_deg": self.azimuth_deg(k),
                "plate": self.box(self.plate), "screen": self.box(self.screen)}

    def check_success(self) -> bool:
        return self.on_plate(self.items[self.target]) and self.grippers_open()
