"""Insert (put the marker into a cup so that it stands in it) and GraspSlip (the grasp gives way as the marker is
lifted: it pivots between the finger pads, so held level it leans by an angle only a look at the hand shows). The
scene logic of the demo's pen_into_cup (``load_actors``, ``oracle_info``, ``check_success``) on the vendored
``_detail.GraspSlip``; every random choice comes from the draft."""

from __future__ import annotations

import numpy as np

from dapm_bench.core.draft import Term

from . import Realizer, register

PEN_HALF = 0.096                  # a marker's origin is at one end, 19.2 cm from the other
PEN_LIFT = 0.016                  # built this far above the table top (lying)
YAW_JITTER = 0.3                  # rad about pi/2 (the marker across the robot's view)
PEN_X, PEN_Y = (0.12, 0.22), (-0.08, 0.02)
CUP_X, CUP_Y = (0.1, 0.2), (-0.02, 0.08)
WALL_M = 0.004                    # the mouth's radius: outer radius less the wall
HELD_M = 0.06                     # the marker (anywhere along it) within this of a grasp point: in that hand
LIFTED_M = 0.02


def distance_to_marker(point, centre, axis, length: float) -> float:
    """Distance from ``point`` to the marker's axis segment (``length`` long, centred on ``centre``)."""
    p, c, a = (np.asarray(v, float) for v in (point, centre, axis))
    a = a / (np.linalg.norm(a) + 1e-12)
    t = float(np.clip((p - c) @ a, -length / 2, length / 2))
    return float(np.linalg.norm(p - (c + t * a)))


@register
class InsertRealizer(Realizer):
    kind, type = "skill", "Insert"

    def build(self) -> None:
        import sapien
        from robotwin.envs.utils import create_actor

        from dapm_bench.tasks.base import TABLE_Z, UPRIGHT, quat_z

        from ..scene import lerp, model_size

        d, u = self.d, self.d.u
        side = float(d.layout["item_side"])                 # the marker on one arm's side, the cup on the other
        yaw = float(np.pi / 2 + lerp((-YAW_JITTER, YAW_JITTER), u["item.yaw"]))
        axis = np.array([-np.sin(yaw), np.cos(yaw), 0.0])    # quat_z(yaw) turns the marker's axis (model y) here
        mid = np.array([side * lerp(PEN_X, u["item.x"]), lerp(PEN_Y, u["item.y"]), 0.0])
        origin = mid - axis * PEN_HALF
        self.target_role = d.layout["target"]
        spec = d.roles[self.target_role]
        self.pen = create_actor(self.task, pose=sapien.Pose([float(origin[0]), float(origin[1]), TABLE_Z + PEN_LIFT],
                                                            quat_z(yaw)),
                                modelname=spec["model"], convex=True, model_id=int(spec["id"]))
        self.task.prohibit(self.pen, padding=0.03)
        rec = d.roles["receptacle"]
        size = model_size(rec["model"], int(rec["id"]))
        width = float(rec.get("width_scale", 1.0))
        size = size * np.array([width, 1.0, width])          # model axes: x, y (up), z
        self.radius, self.height = float(min(size[0], size[2]) / 2 - WALL_M * width), float(size[1])
        cxy = [-side * lerp(CUP_X, u["receptacle.x"]), lerp(CUP_Y, u["receptacle.y"])]
        pose = sapien.Pose([float(cxy[0]), float(cxy[1]), TABLE_Z], UPRIGHT)
        if width != 1.0:
            from dapm_bench.tasks._scene import create_scaled, model_size_raw

            scale = size / model_size_raw(rec["model"], int(rec["id"]))
            self.cup = create_scaled(self.task, pose, rec["model"], int(rec["id"]), scale, body="static")
        else:
            self.cup = create_actor(self.task, pose=pose, modelname=rec["model"], convex=True, is_static=True,
                                    model_id=int(rec["id"]))
        self.task.prohibit(self.cup, padding=0.03)
        self.actors[self.target_role] = self.pen
        self.actors["receptacle"] = self.cup

    # -- reading the scene ---------------------------------------------------------------------------------
    def rim(self) -> np.ndarray:
        return np.asarray(self.cup.get_pose().p, float) + [0.0, 0.0, self.height]

    def pen_line(self):
        """The marker's centre, unit axis (from its origin end to the other) and length, from its collision shape."""
        m = self.task.pose_of(self.pen)
        local = self.task.local_vertices(self.pen)
        lo, hi = local.min(axis=0), local.max(axis=0)
        return m[:3, :3] @ ((lo + hi) / 2) + m[:3, 3], m[:3, :3] @ np.array([0.0, 1.0, 0.0]), float(hi[1] - lo[1])

    def tilt_deg(self) -> float:
        axis = self.task.pose_of(self.pen)[:3, :3] @ np.array([0.0, 1.0, 0.0])
        return float(np.degrees(np.arccos(min(abs(axis[2]), 1.0))))

    def low_point(self) -> np.ndarray:
        v = self.task.world_vertices(self.pen)
        return v[np.argmin(v[:, 2])]

    def table_z(self) -> float:
        from ..scene import table_top

        return table_top(self.task)

    def lifted(self) -> bool:
        return bool(self.low_point()[2] > self.table_z() + LIFTED_M)

    def held(self):
        """The marker as it sits in a hand now (centre, upward axis, length, lean from vertical), or None."""
        centre, axis, length = self.pen_line()
        robot = self.task.robot
        hands = [np.asarray((getattr(robot, f"get_{arm}_tcp_pose", None) or getattr(robot, f"get_{arm}_ee_pose"))()[:3],
                            float) for arm in ("left", "right")]
        if not self.lifted() or not any(distance_to_marker(h, centre, axis, length) < HELD_M for h in hands):
            return None
        up = axis if axis[2] > 0 else -axis
        return {"center": [float(v) for v in centre], "axis": [float(v) for v in up], "length": length,
                "lean_deg": self.tilt_deg(), "tip": [float(v) for v in centre - up * length / 2]}

    def facts(self) -> dict:
        centre, axis, length = self.pen_line()
        v = self.task.world_vertices(self.pen)
        rim = self.rim()
        pen = {"center": [float(c) for c in centre], "axis": [float(a) for a in axis], "length": length,
               "top_z": float(v[:, 2].max()), "tilt_deg": self.tilt_deg(),
               "grasp_at": float(self.plugin.get("grasp_at", 0.5))}
        return {"pen": pen, "target": {**self.task.box(self.pen), **pen}, "target_grasp": "across",
                "receptacle": {"mouth": [float(c) for c in rim], "box": self.task.box(self.cup),
                               "inner_radius": self.radius, "height": self.height},
                "held": self.held(), "pen_low_z": float(v[:, 2].min()), "table_z": self.table_z()}

    def inserted(self, depth: float) -> bool:
        low, rim = self.low_point(), self.rim()
        return bool(low[2] < rim[2] - depth and np.hypot(*(low[:2] - rim[:2])) < self.radius)

    def holds(self, term: Term):
        if not term.args or term.args[0] != self.target_role:
            return None
        if term.pred == "inserted":
            return self.inserted(float(term.args[2]) if len(term.args) > 2 else 0.02)
        if term.pred == "upright":
            return self.tilt_deg() < (float(term.args[1]) if len(term.args) > 1 else 50.0)
        if term.pred == "grasped":
            return self.lifted()
        return None

    def measured(self) -> dict:
        return {"pen": self.task.box(self.pen)["center"], "receptacle": self.task.xyz(self.cup),
                "mouth_radius": self.radius}


@register
class SlipRealizer(Realizer):
    kind, type = "offsets", "GraspSlip"

    def build(self) -> None:
        from ..vendor._detail import GraspSlip

        target = self.task.actor(self.d.layout["target"])
        self.slip = GraspSlip(self.task, target, float(self.d.hidden["slip_deg"]))

    def on_step(self, t: float, dt: float) -> None:
        self.slip.step(t, dt)

    def measured(self) -> dict:
        return {"slip_deg": float(self.d.hidden["slip_deg"])}
