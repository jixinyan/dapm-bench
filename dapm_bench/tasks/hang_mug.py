"""P3 perceive while acting: hang a mug on a rack's hook by its handle (RoboTwin's ``hanging_mug`` assets: mug 039,
rack 040). The hand holds the mug round its body with the handle pointing away; as the handle closes on the hook
the mug's body hides the hook from the head camera and from the hand's own wrist camera, so threading the hook
through the handle needs a view from beside it (along the hook or from above).

The grasp slips (``_doors.GraspSlip``, the Offsets plugin): when the mug is first lifted it twists about its
body's axis in the fingers (easy: 30-45 deg either way; hard: 30-40 deg, clockwise from above for the right arm,
counter-clockwise for the left) and slides 1-2 cm down between the pads. The handle then points
elsewhere than the grasp put it, and only a look at the hand shows where: a plan made from the start views (where
the hook is in sight) brings the opening to the hook skewed and off its line.

Easy: the hook points diagonally towards the robot, on the far side from the arm that carries the mug. Hard: the
hook points sideways (along the table's edge), so the head camera sees the hook and the handle at the same
depth and cannot tell whether one passes through the other.
"""

from __future__ import annotations

import numpy as np
import sapien
from robotwin.envs._base_task import Base_Task
from robotwin.envs.utils import create_actor

from ._doors import GraspSlip
from .base import TABLE_Z, BenchTask, quat_mul, quat_z

MUG = "039_mug"
#: mugs whose body (7.6 / 8.1 cm) a level grasp closes on (the gripper opens to ~9 cm)
MUG_IDS = (3, 7)
MUG_Q = [0.707, 0.707, 0, 0]            # upright, handle towards +y (RoboTwin's hanging_mug)
RACK = "040_rack"
RACK_Q = [-0.22, -0.22, 0.67, 0.67]     # RoboTwin's: the hook points to the front-left
RACK_HOOK_DEG = -145.6                  # the heading of the hook (from +x) at RACK_Q
#: per tier and arm side (+1: right arm carries the mug): the hook's heading (deg from +x) and its spread
HOOK_DEG = {("easy", 1): -145.6, ("easy", -1): -34.4, ("hard", 1): 180.0, ("hard", -1): 0.0}
HOOK_SPREAD = {"easy": 15.0, "hard": 8.0}
#: the pole (towards the carrying arm's side, ``side`` times x); hard: nearer that arm, as the sideways hook's tip
#: points away from it
POLE_X = {"easy": (-0.04, 0.05), "hard": (0.02, 0.07)}
POLE_Y = (0.02, 0.09)
#: the mug stands at least this far from the pole (the rack's base is 15.6 cm square)
MUG_CLEAR = 0.15
MUG_X, MUG_Y = (0.15, 0.24), (-0.13, -0.05)
#: the gripper's heading when it points at the handle through the mug body, on the table (deg, for the right arm)
GRASP_YAW = (0.0, 45.0)
ON_HOOK_M = 0.02
CLEAR_M = 0.02
#: how far the mug twists about its body's axis in the fingers (deg, either way) and slides down (m) when first lifted.
#: With 20-30 deg a frozen-facts plan still hangs the mug in 1-2 of 3 seeds. Hard: the sideways hook leaves the
#: carrying hand reachable headings on one side only, so the twist there turns the handle the way the hand can follow
SLIP_YAW_DEG = {"easy": (30.0, 45.0), "hard": (30.0, 40.0)}
SLIP_DROP = (0.01, 0.02)


class hang_mug(BenchTask, Base_Task):
    name = "hang_mug"
    capability = "perceive_while_acting"
    goal = "hung(mug, hook, 2 cm) ∧ above(mug, table, 2 cm) ∧ released"
    #: what the hang needs (where the opening is in the hand after the slip) does not exist at the start
    passive_check = False

    def load_actors(self):
        self.side = 1.0 if np.random.rand() < 0.5 else -1.0
        heading = HOOK_DEG[(self.bench_tier, int(self.side))] + np.random.uniform(-1, 1) * HOOK_SPREAD[self.bench_tier]
        q = quat_mul(quat_z(np.radians(heading - RACK_HOOK_DEG)), RACK_Q)
        pole = (float(self.side * np.random.uniform(*POLE_X[self.bench_tier])), float(np.random.uniform(*POLE_Y)))
        self.rack = create_actor(self, pose=sapien.Pose([pole[0], pole[1], TABLE_Z], q), modelname=RACK,
                                 is_static=True, convex=True)
        # put the pole (not the model's origin) at the drawn point
        off = np.asarray(pole) - self.pole_xy()
        p = self.rack.get_pose()
        self.rack.actor.set_pose(sapien.Pose([float(p.p[0] + off[0]), float(p.p[1] + off[1]), float(p.p[2])], list(p.q)))
        self.prohibit(self.rack, padding=0.04)
        mid = int(np.random.choice(MUG_IDS))
        yaw = float(np.radians(self.side * np.random.uniform(*GRASP_YAW)))
        for _ in range(20):
            xy = (float(self.side * np.random.uniform(*MUG_X)), float(np.random.uniform(*MUG_Y)))
            if np.hypot(xy[0] - pole[0], xy[1] - pole[1]) >= MUG_CLEAR:
                break
        self.mug = create_actor(self, pose=sapien.Pose([xy[0], xy[1], TABLE_Z], quat_mul(quat_z(yaw), MUG_Q)),
                                modelname=MUG, convex=True, model_id=mid)
        self.prohibit(self.mug, padding=0.05)
        self.remember_up(self.mug)
        # the way from the mug to the hook, and the hook's surroundings where the camera arm looks from
        hx = [xy[0], pole[0]]
        self.prohibited_area.append([min(hx) - 0.12, min(xy[1], pole[1]) - 0.12, max(hx) + 0.12, pole[1] + 0.10])
        self.slip = GraspSlip(self, self.mug, yaw_deg=SLIP_YAW_DEG[self.bench_tier], drop=SLIP_DROP,
                              yaw_sign=-self.side if self.hard else None,
                              yaw_about=lambda: self.mug_body()["center"], trigger="lift", lift=0.02)

    def on_step(self, sim_time: float, dt: float) -> None:
        self.slip.on_step(dt)

    def task_instruction(self) -> str:
        return "Hang the mug on the rack's hook by its handle."

    # -- the rack ------------------------------------------------------------------------------------------
    def _rack_shapes(self) -> list[np.ndarray]:
        from hexashell.benches.robotwin.sim import pose_matrix

        entity = self.rack.actor
        body = entity.find_component_by_type(sapien.physx.PhysxRigidBaseComponent)
        m0 = pose_matrix(entity.get_pose())
        out = []
        for s in body.get_collision_shapes():
            v = np.asarray(s.get_vertices(), float) * np.asarray(s.get_scale(), float)
            m = m0 @ pose_matrix(s.get_local_pose())
            out.append(v @ m[:3, :3].T + m[:3, 3])
        return out

    def hook(self) -> tuple[np.ndarray, np.ndarray]:
        """The hook's root (at the pole) and tip (world)."""
        tip = np.asarray(self.rack.get_functional_point(0)[:3], float)
        shapes = self._rack_shapes()
        hook = min(shapes, key=lambda v: float(np.min(np.linalg.norm(v - tip, axis=1))))
        return hook[np.argmax(np.linalg.norm(hook - tip, axis=1))], tip

    def pole_xy(self) -> np.ndarray:
        """Centre of the pole (the tallest shape) on the table."""
        pole = max(self._rack_shapes(), key=lambda v: float(v[:, 2].max()))
        return (pole.min(axis=0)[:2] + pole.max(axis=0)[:2]) / 2

    # -- the mug -------------------------------------------------------------------------------------------
    def handle_point(self) -> np.ndarray:
        """The middle of the handle's opening (RoboTwin's functional point 0 of the mug)."""
        return np.asarray(self.mug.get_functional_point(0)[:3], float)

    def mug_body(self) -> dict:
        """The body's axis point at mid height, its width and height, and the handle's heading (world)."""
        local = self.local_vertices(self.mug)
        lo, hi = local.min(axis=0), local.max(axis=0)
        width = float(hi[0] - lo[0])
        # model frame: x across, y up, z away from the handle (MUG_Q turns -z to +y, the handle's side)
        c_local = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2] - width / 2])
        m = self.pose_of(self.mug)
        handle = m[:3, :3] @ np.array([0.0, 0.0, -1.0])
        return {"center": [float(v) for v in m[:3, :3] @ c_local + m[:3, 3]], "width": width,
                "height": float(hi[1] - lo[1]), "handle_dir": [float(v) for v in handle],
                "bottom_z": float(self.world_vertices(self.mug)[:, 2].min())}

    def handle_to_hook(self) -> float:
        """Distance (m) from the handle's opening to the hook (as a segment)."""
        root, tip = self.hook()
        p = self.handle_point()
        d = tip - root
        t = float(np.clip((p - root) @ d / (d @ d), 0.0, 1.0))
        return float(np.linalg.norm(p - (root + t * d)))

    def hanging(self) -> bool:
        low = float(self.world_vertices(self.mug)[:, 2].min())
        return bool(self.handle_to_hook() < ON_HOOK_M and low > TABLE_Z + self.table_z_bias + CLEAR_M)

    def check_success(self) -> bool:
        return self.hanging() and self.grippers_open()

    def key_points(self) -> list[np.ndarray]:
        return [self.hook()[1]]

    # -- what the evaluator traces ------------------------------------------------------------------------------
    def stages(self) -> dict[str, bool]:
        low = float(self.world_vertices(self.mug)[:, 2].min())
        return {"lifted": low > TABLE_Z + self.table_z_bias + 0.01, "at_hook": self.handle_to_hook() < 0.05,
                "hung": self.hanging()}

    def key_positions(self) -> dict[str, list[float]]:
        return {"mug": self.xyz(self.mug), "handle": [float(v) for v in self.handle_point()],
                "hook_tip": [float(v) for v in self.hook()[1]]}

    def oracle_info(self) -> dict:
        root, tip = self.hook()
        return {"hook": {"root": [float(v) for v in root], "tip": [float(v) for v in tip],
                         "pole": [float(v) for v in self.pole_xy()]},
                "mug": {**self.mug_body(), "handle": [float(v) for v in self.handle_point()],
                        "tilt_deg": self.tilt_deg(self.mug)},
                "side": "right" if self.side > 0 else "left", "handle_to_hook": self.handle_to_hook(),
                "hanging": self.hanging(), "table_z": float(TABLE_Z + self.table_z_bias), "slips": self.slip.count}
