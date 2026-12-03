"""⑧ Observer-arm scheduling: find which basket holds the target (an arm must look), then lift it level.

Spec 8.1 named RoboTwin's kitchen pots; their bodies collide as solid hulls, so nothing can lie inside one.
RoboTwin's ``place_object_basket`` basket (110_basket) is hollow and as wide as a two-handed lift needs.
"""

from __future__ import annotations

import numpy as np
import sapien
from robotwin.envs._base_task import Base_Task
from robotwin.envs.utils import create_actor

from ._scene import SMALL, drop_in, inside_xy
from .base import TABLE_Z, UPRIGHT, BenchTask, quat_mul, quat_z

BASKET = "110_basket"
BASKET_IDS = (0, 1)              # as RoboTwin's place_object_basket
BASKET_MASS = 0.5                # as RoboTwin's place_object_basket
BASKET_HALF_XY = (0.11, 0.07)    # turned: 23 cm along x (an end for each hand), 14 cm along y
BASKET_FLOOR_HALF = 0.05         # its walls slope in: the floor is narrower than the rim
LIFT_M = 0.08
MAX_TILT_DEG = 20.0
TARGETS = ("107_soap", "081_playingcards", "073_rubikscube")


class find_then_lift(BenchTask, Base_Task):
    name = "find_then_lift"
    capability = "observer_arm_scheduling"

    def load_actors(self):
        n = 3 if self.hard else 2
        xs = [-0.16, 0.16] if n == 2 else [-0.26, 0.0, 0.26]
        y0 = float(np.random.uniform(0.0, 0.04))
        bid = int(np.random.choice(BASKET_IDS))
        turned = quat_mul(quat_z(np.pi / 2), UPRIGHT)
        self.baskets = []
        for x in xs:
            pose = sapien.Pose([float(x + np.random.uniform(-0.01, 0.01)), y0, TABLE_Z], turned)
            b = create_actor(self, pose=pose, modelname=BASKET, convex=True, model_id=bid)
            b.set_mass(BASKET_MASS)
            self.prohibit(b, padding=0.03)
            self.remember_up(b)
            self.baskets.append(b)
        self.target_model = str(np.random.choice(TARGETS))
        self.target_basket = int(np.random.randint(n))
        self.target = drop_in(self, self.baskets[self.target_basket], self.target_model, dz=0.03, near_wall=True,
                             inner_half=BASKET_FLOOR_HALF)

    def setup_demo(self, bench_tier: str = "easy", **kw):
        super().setup_demo(bench_tier=bench_tier, **kw)
        # after the stability check has let everything settle
        self.basket_z0 = [float(b.get_pose().p[2]) for b in self.baskets]

    def task_instruction(self) -> str:
        return (f"One of the baskets has a {SMALL[self.target_model]} in it. "
                "Lift that basket with both hands and hold it up level.")

    def key_entity_ids(self) -> list[int]:
        return self.entity_ids(self.target)

    def hands_on(self, actor) -> set[str]:
        """The arms whose gripper (fingers or gripper base) touches ``actor`` now."""
        robot = self.robot
        links = {"left": set(robot.left_fix_gripper_name) | {g[0].child_link.get_name() for g in robot.left_gripper},
                 "right": set(robot.right_fix_gripper_name) | {g[0].child_link.get_name() for g in robot.right_gripper}}
        target = getattr(actor, "actor", actor).per_scene_id
        hands = set()
        for contact in self.scene.get_contacts():
            a, b = contact.bodies[0].entity, contact.bodies[1].entity
            if target not in (a.per_scene_id, b.per_scene_id):
                continue
            other = (b if a.per_scene_id == target else a).name
            hands |= {arm for arm, names in links.items() if other in names}
        return hands

    def check_success(self) -> bool:
        """Lifted, level, with the target in it, and held by both hands: the basket has a carry handle, by which
        one hand alone would lift it level."""
        b = self.baskets[self.target_basket]
        lifted = b.get_pose().p[2] - self.basket_z0[self.target_basket] >= LIFT_M
        inside = inside_xy(self.target, b, BASKET_HALF_XY) and self.target.get_pose().p[2] > b.get_pose().p[2]
        return bool(lifted and inside and self.tilt_deg(b) <= MAX_TILT_DEG and self.hands_on(b) == {"left", "right"})
