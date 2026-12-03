"""The mixin every DAPM-Bench task adds to RoboTwin's ``Base_Task``: ``class t(BenchTask, Base_Task)``.

It adds what the benchmark needs beyond RoboTwin: the tier, the instruction, the key information the passive
check looks for, a per-physics-step hook for scripted motion, and shared success helpers. Nothing here imports
SAPIEN at module level, so the logic can be tested without a simulator.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from . import CAMERA_WH, DEFAULT_TIME_LIMIT_S, TIERS

#: a key entity counts as passively visible from this many pixels in any camera
#: pixels of the key entity a camera may show at the start: 20 at 320 x 240, scaled to the bench's cameras
MAX_VISIBLE_PX = round(20 * CAMERA_WH[0] * CAMERA_WH[1] / (320 * 240))
#: where the plate of "put it on the plate" tasks stands (world x, y), front centre of the table
PLATE_XY = (0.0, -0.13)


class BenchTask:
    name: ClassVar[str] = ""
    capability: ClassVar[str] = ""
    time_limit_s: ClassVar[dict[str, float]] = {tier: DEFAULT_TIME_LIMIT_S for tier in TIERS}
    #: False for tasks whose information gap only appears while acting (④ ⑤ ⑥)
    passive_check: ClassVar[bool] = True
    #: how many everyday objects (inclusive range) stand about the table, off the prohibited areas
    dressing: ClassVar[tuple[int, int]] = (3, 6)
    #: the task's success predicate in the design's notation (e.g. ``on(item, plate) ∧ released``);
    #: ``check_success`` must implement exactly this, and the episode ends when it has held 0.5 s
    goal: ClassVar[str] = ""

    bench_tier: str = "easy"

    # -- set-up -------------------------------------------------------------------------------------
    def setup_demo(self, bench_tier: str = "easy", **kwargs) -> None:
        if bench_tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}, not {bench_tier!r}")
        self.bench_tier = bench_tier
        self._init_task_env_(**kwargs)

    def get_cluttered_table(self):
        """RoboTwin calls this after load_actors (and before its stability check) when the episode's
        cluttered_table is on: our dressing instead of its random clutter (no default arguments, so HexaShell's
        clutter-area patch leaves it alone)."""
        from ._dressing import dress

        self.dressing_actors = dress(self, self.dressing)

    @property
    def hard(self) -> bool:
        return self.bench_tier == "hard"

    # -- what the benchmark asks of each task ---------------------------------------------------------
    def task_instruction(self) -> str:
        raise NotImplementedError

    def key_entity_ids(self) -> list[int]:
        """``per_scene_id`` of the entities that carry the hidden information."""
        return []

    def key_points(self) -> list[np.ndarray]:
        """World points that carry the hidden information (a handle, a cup's inside)."""
        return []

    def passive_ok(self, px: dict[str, int], pts_visible: dict[str, list[bool]]) -> tuple[bool, str]:
        """Whether the start state hides the key information from the passive views."""
        if not self.passive_check:
            return True, "n/a"
        for cam, n in px.items():
            if n >= MAX_VISIBLE_PX:
                return False, f"passive:{cam}={n}"
        for cam, visible in pts_visible.items():
            if any(visible):
                return False, f"point:{cam}"
        return True, "ok"

    def on_step(self, sim_time: float, dt: float) -> None:
        """Called before every physics step of a running episode (scripted motion)."""

    # -- what the evaluator traces ---------------------------------------------------------------------------
    def stages(self) -> dict[str, bool]:
        """The task's ordered stages and whether each holds now, e.g. {"revealed": .., "grasped": .., "placed": ..}
        (stage progress counts each once reached). Cheap: the world calls it every 0.2 s."""
        return {}

    def key_positions(self) -> dict[str, list[float]]:
        """World positions of the key objects now (perception-to-action latency, freshness)."""
        return {}

    def hider_states(self) -> dict[str, bool]:
        """Per hiding place: True once revealed (open, lifted, moved), for the count of reveal actions."""
        return {}

    def note_change(self, kind: str, **data) -> None:
        """Declare a change of the scene the agent must notice (a pull moved things, a dump, an object went out of
        sight); the trace records it at the current time (recovery time)."""
        self.__dict__.setdefault("_changes", []).append({"kind": kind, **data})

    def take_changes(self) -> list[dict]:
        out, self.__dict__["_changes"] = self.__dict__.get("_changes", []), []
        return out

    def oracle_info(self) -> dict:
        """Privileged facts for the task's feasibility solver (dapm_bench/oracles/<task>.py), never shown to
        agents: plain JSON (world positions in metres, angles in degrees) of what a solver must know."""
        return {}

    @staticmethod
    def xyz(actor) -> list[float]:
        """World position of a RoboTwin Actor or sapien Entity, as a plain list."""
        return [float(v) for v in getattr(actor, "actor", actor).get_pose().p]

    def box(self, actor) -> dict:
        """World bounding box of an actor's collision shapes: {"center", "min", "max"} (plain lists), for
        ``oracle_info``."""
        v = self.world_vertices(actor)
        lo, hi = v.min(axis=0), v.max(axis=0)
        return {"center": [float(c) for c in (lo + hi) / 2], "min": [float(c) for c in lo],
                "max": [float(c) for c in hi]}

    # -- shared helpers (need the simulator) --------------------------------------------------------
    @staticmethod
    def entity_ids(actor) -> list[int]:
        """Segmentation ids of a RoboTwin Actor or ArticulationActor."""
        entity = getattr(actor, "actor", actor)
        if hasattr(entity, "get_links"):
            return [int(link.entity.per_scene_id) for link in entity.get_links()]
        return [int(entity.per_scene_id)]

    def add_plate(self, xy=PLATE_XY):
        """The static plate of "put it on the plate" tasks (RoboTwin 003_plate, as place_container_plate)."""
        from robotwin.envs.utils import create_actor
        import sapien

        self.plate = create_actor(self, pose=sapien.Pose([xy[0], xy[1], 0.74], [0.5, 0.5, 0.5, 0.5]),
                                  modelname="003_plate", scale=(0.025, 0.025, 0.025), is_static=True, convex=True)
        self.prohibit(self.plate, padding=0.05)
        return self.plate

    def prohibit(self, actor, padding: float = 0.02) -> None:
        """Keep RoboTwin's clutter away from ``actor`` (also for actors without model data, e.g. URDF ones)."""
        if getattr(actor, "config", None):
            self.add_prohibit_area(actor, padding=padding)
        else:
            self.add_prohibit_area(actor.get_pose(), padding=padding)

    def grippers_open(self) -> bool:
        return bool(self.robot.is_left_gripper_open() and self.robot.is_right_gripper_open())

    def on_plate(self, actor, radius: float = 0.07) -> bool:
        """The actor rests on the plate: xy within ``radius`` of its centre, a little above its top."""
        p = np.asarray(getattr(actor, "actor", actor).get_pose().p, float)
        c = np.asarray(self.plate.get_pose().p, float)
        return bool(np.hypot(p[0] - c[0], p[1] - c[1]) < radius and -0.01 < p[2] - c[2] < 0.08)

    # -- geometry of actors ------------------------------------------------------------------------------
    @staticmethod
    def pose_of(actor) -> np.ndarray:
        """4x4 world pose of a RoboTwin Actor or sapien Entity."""
        from hexashell.benches.robotwin.sim import pose_matrix

        return pose_matrix(getattr(actor, "actor", actor).get_pose())

    def remember_up(self, actor) -> None:
        """Record which local axis points up now, so :meth:`tilt_deg` can measure tipping later."""
        self.__dict__.setdefault("_up_local", {})[id(actor)] = self.pose_of(actor)[:3, :3].T @ np.array([0, 0, 1.0])

    def tilt_deg(self, actor) -> float:
        up = self.pose_of(actor)[:3, :3] @ self._up_local[id(actor)]
        return float(np.degrees(np.arccos(np.clip(up[2], -1.0, 1.0))))

    @staticmethod
    def local_vertices(actor) -> np.ndarray:
        """Collision vertices of an actor in its own frame (N x 3), from its convex shapes."""
        import sapien
        from hexashell.benches.robotwin.sim import pose_matrix

        entity = getattr(actor, "actor", actor)
        body = entity.find_component_by_type(sapien.physx.PhysxRigidBaseComponent)
        points = []
        for shape in body.get_collision_shapes():
            if not hasattr(shape, "get_vertices"):
                continue
            v = np.asarray(shape.get_vertices(), float) * np.asarray(shape.get_scale(), float)
            m = pose_matrix(shape.get_local_pose())
            points.append(v @ m[:3, :3].T + m[:3, 3])
        if not points:
            raise ValueError(f"{entity.get_name()} has no convex collision shapes")
        return np.concatenate(points)

    def world_vertices(self, actor) -> np.ndarray:
        m = self.pose_of(actor)
        return self.local_vertices(actor) @ m[:3, :3].T + m[:3, 3]


def quat_z(angle: float) -> list[float]:
    """w, x, y, z of a rotation by ``angle`` (rad) about the world z axis."""
    return [float(np.cos(angle / 2)), 0.0, 0.0, float(np.sin(angle / 2))]


def quat_mul(a, b) -> list[float]:
    """Hamilton product of two w, x, y, z quaternions: rotation ``a`` after ``b``."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


#: RoboTwin's upright orientation for most of its object models (y-up models stood on the table)
UPRIGHT = [0.5, 0.5, 0.5, 0.5]
#: the unbiased table top height; create_actor adds the episode's table offset itself
TABLE_Z = 0.741
