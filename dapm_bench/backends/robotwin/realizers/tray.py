"""PullTray: the item stands on a tray out of the arms' reach; pulling the tray brings it within reach and may move
or tip it out of the head camera's view. The scene logic of the demo's pull_tray_retrieve (``load_actors``,
``stages``, ``oracle_info``), every random choice taken from the draft (``u``) and the plugin's configuration."""

from __future__ import annotations

import numpy as np

from dapm_bench.core.draft import Term

from . import Realizer, register

TRAY = "008_tray"                 # 30.7 cm long (turned along x), 18.7-23.5 cm deep, 3-4 cm high
OBJECT_LIFT = 0.035               # the object is built this far above the table top (on the tray's floor)
#: the tray's way towards the robot is kept free (dressing, destinations): down to this y, which carries the 3 cm
#: the destinations realizer may overlap claimed areas by
LANE_Y = -0.18
LANE_HALF_X = 0.18
#: a tilt beyond this counts as tipped (the demo's grasp switch is 30 deg, its change note 45 deg)
GRASP_TIPPED_DEG = 30.0
TIPPED_NOTE_DEG = 45.0
#: at the start the object stands on the tray: its own up axis (as built) within this of vertical
START_TILT_DEG = 20.0


def tray_start_codes(obj_box: dict, tray_box: dict, up_world, max_tilt_deg: float = START_TILT_DEG) -> list[str]:
    """Why a tray scene is not the one meant: the object off the tray (its centre outside the tray's footprint) or
    not standing (its built up axis ``up_world`` tilted more than ``max_tilt_deg``). A can that rolled off the
    tray while the scene settled passed the build checks before (tray_coaster easy 2000)."""
    codes = []
    c, lo, hi = obj_box["center"], tray_box["min"], tray_box["max"]
    if not (lo[0] <= c[0] <= hi[0] and lo[1] <= c[1] <= hi[1]):
        codes.append("object_off_tray")
    up = np.asarray(up_world, float)
    if np.degrees(np.arccos(np.clip(up[2] / (np.linalg.norm(up) + 1e-12), -1.0, 1.0))) > max_tilt_deg + 1e-9:
        codes.append("object_lying")
    return codes


def _body(actor):
    import sapien

    return actor.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)


@register
class PullTrayRealizer(Realizer):
    kind, type = "change", "PullTray"

    def build(self) -> None:
        import sapien
        from robotwin.envs.utils import create_actor

        from dapm_bench.tasks.base import TABLE_Z, UPRIGHT, quat_mul, quat_z

        from ..scene import footprint, get_available_model_ids, lerp, set_friction

        d, u, cfg = self.d, self.d.u, self.plugin
        ids = get_available_model_ids(TRAY)
        tid = ids[min(int(u["tray.model_id"] * len(ids)), len(ids) - 1)]
        depth = footprint(TRAY, tid)[0]          # turned: the model's depth lies along y
        ty = cfg.get("tray_y", [0.21, 0.24])
        x = lerp(cfg.get("tray_x", [-0.08, 0.08]), u["tray.x"])
        y = lerp((ty[0], min(ty[1], float(cfg.get("far_edge", 0.345)) - depth / 2)), u["tray.y"])
        self.tray = create_actor(self.task, pose=sapien.Pose([x, y, TABLE_Z], quat_mul(quat_z(np.pi / 2), UPRIGHT)),
                                 modelname=TRAY, convex=True, model_id=tid)
        set_friction(self.tray, lerp(cfg.get("friction", [0.3, 0.8]), u["tray.friction"]))
        _body(self.tray).set_mass(float(cfg.get("tray_mass", 0.3)))
        self.task.prohibit(self.tray, padding=0.03)
        self.target_role = d.layout.get("target", "item")
        spec = d.roles[self.target_role]
        mid = spec.get("id")
        if mid is None:
            oids = get_available_model_ids(spec["model"])
            mid = oids[min(int(u["item.model_id"] * len(oids)), len(oids) - 1)]
        dx = lerp((-float(cfg.get("object_dx", 0.07)), float(cfg.get("object_dx", 0.07))), u["item.dx"])
        obj = create_actor(self.task, pose=sapien.Pose([x + dx, y + float(cfg.get("object_dy", 0.035)),
                                                        TABLE_Z + OBJECT_LIFT], UPRIGHT),
                           modelname=spec["model"], convex=True, model_id=int(mid))
        _body(obj).set_mass(float(cfg.get("object_mass", 0.2)))
        self.task.remember_up(obj)
        self._up_built = self.task.pose_of(obj)[:3, :3].T @ np.array([0.0, 0.0, 1.0])   # its own up, as built
        self.actors[self.target_role] = obj
        self.actors["tray"] = self.tray
        self.model_ids = {"tray": int(tid), "object": int(mid)}
        self.tray_y0 = y
        self._noted = set()
        # the tray's way towards the robot stays free of dressing and destinations
        self.task.prohibited_area.append([x - LANE_HALF_X, LANE_Y, x + LANE_HALF_X, y])

    # -- reading the scene ---------------------------------------------------------------------------------
    @property
    def obj(self):
        return self.actors[self.target_role]

    def start_codes(self) -> list:
        up = self.task.pose_of(self.obj)[:3, :3] @ self._up_built
        return tray_start_codes(self.task.box(self.obj), self.task.box(self.tray), up)

    def pulled(self) -> bool:
        return bool(self.tray.get_pose().p[1] < self.tray_y0 - 0.05)

    def tilt(self) -> float:
        return float(self.task.tilt_deg(self.obj))

    def facts(self) -> dict:
        up = self.task.pose_of(self.obj)[:3, :3] @ self.task._up_local[id(self.obj)]
        box = self.task.box(self.obj)
        tilt = self.tilt()
        return {"tray": self.task.box(self.tray), "object": box, "object_xyz": self.task.xyz(self.obj),
                "object_tilt_deg": tilt, "object_up": [float(v) for v in up], "target": box,
                "target_grasp": "upright" if tilt < GRASP_TIPPED_DEG else "tipped",
                "near_y": float(self.plugin.get("near_y", 0.04))}

    def conds(self) -> dict:
        return {"within_reach": bool(self.task.box(self.obj)["center"][1] <= float(self.plugin.get("near_y", 0.04)))}

    def stage_flags(self) -> dict:
        # the changes the pull brings about, once each (the evaluator's recovery times)
        for kind, now in (("tray_moved", self.pulled()), ("object_tipped", self.tilt() > TIPPED_NOTE_DEG)):
            if now and kind not in self._noted:
                self._noted.add(kind)
                self.task.note_change(kind)
        return {}

    def holds(self, term: Term):
        if term.pred == "changed":
            return self.pulled()
        if term.pred == "grasped" and term.args[0] == self.target_role:
            return bool(self.task.box(self.obj)["min"][2] > self.task.box(self.tray)["max"][2] + 0.03)
        return None

    def measured(self) -> dict:
        return {"tray": {"model_id": self.model_ids["tray"], "center": self.task.box(self.tray)["center"]},
                "object": {"model_id": self.model_ids["object"], "center": self.task.box(self.obj)["center"]}}
