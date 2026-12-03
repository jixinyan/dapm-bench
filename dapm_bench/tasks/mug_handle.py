"""C2 (geometry): put the mug on the coaster, upright, with its handle pointing right (+x). Which way the handle
points at the start is hidden: it points towards the robot, behind a book standing in front of the mug.

The first version turned the handle away from the robot, "hidden behind the body"; but the head camera looks down
at 53 deg and sees over the mug, so the handle's top showed in every seed (a survey of the 13 models at 7 angles
and 4 places: 10-1300 handle pixels in the head camera). Only the near side of the mug can be hidden from above, so
the handle now points towards the robot (within ``SPREAD_DEG``) behind a standing book; the clue check counts the
handle's own pixels in every start camera. A tight tolerance (``MAX_HANDLE_DEG``) keeps a blind guess ("it faces
the robot") from passing. Reveal: look round or over the book, or lift the mug and look.
"""

from __future__ import annotations

import numpy as np
import sapien
from robotwin.envs._base_task import Base_Task
from robotwin.envs.utils import create_actor

from . import V1
from ._detail import part_pixels, raw_extents
from ._scene import model_size
from .base import TABLE_Z, BenchTask, quat_mul, quat_z

MUG = "039_mug"
MUG_Q = [0.707, 0.707, 0, 0]        # as hanging_mug: upright, handle towards +y (away from the robot)
COASTER = "019_coaster"
#: the occluder: RoboTwin's book 043 id 0 standing on its long edge, its cover towards the robot: 21.5 cm wide,
#: 16.2 cm tall, 5.3 cm thick (model x, y, z = 16.2, 5.3, 21.5; turned a quarter about y, model x points down)
BOOK, BOOK_ID = "043_book", 0
BOOK_Q = [0.7071068, 0.0, 0.7071068, 0.0]
ON_COASTER_M = 0.05
MAX_TILT_DEG = 15.0
#: handle points sampled for the passive check: the handle's collision vertices this far beyond the body
HANDLE_OUT_M = 0.008
N_HANDLE_POINTS = 8
#: a pixel shows the handle when its surface point lies this far beyond the body
HANDLE_PX_OUT_M = 0.004


class mug_handle(BenchTask, Base_Task):
    name = "mug_handle"
    capability = V1["mug_handle"]
    goal = "on(mug, coaster) ∧ upright(mug, 15°) ∧ oriented(mug, handle, +x, 20°|15°) ∧ released"

    # -- the task's parameters ---------------------------------------------------------------------------------
    MUG_IDS = tuple(range(10))          # as RoboTwin's hanging_mug
    #: the handle starts within this of -y (towards the robot), and must end within MAX_HANDLE_DEG of +x
    SPREAD_DEG = {"easy": 50.0, "hard": 60.0}
    MAX_HANDLE_DEG = {"easy": 20.0, "hard": 15.0}
    #: where the mug stands (|x|; its side's arm grasps the rim from above), and the coaster beside it, nearer the
    #: middle at the same depth (|x|), so the mug is carried across behind the book
    MUG_X = (0.19, 0.22)
    MUG_Y = (-0.04, -0.01)
    COASTER_X = (0.03, 0.06)
    #: the book's back stands this far in front of the mug (its handle's tip)
    BOOK_GAP = 0.012
    #: the most pixels of the handle a start camera may show (a peeking handle tells its direction)
    MAX_HANDLE_PX = 20

    def load_actors(self):
        spread = np.radians(self.SPREAD_DEG[self.bench_tier])
        q = quat_mul(quat_z(float(np.pi + np.random.uniform(-spread, spread))), MUG_Q)
        side = 1.0 if np.random.rand() < 0.5 else -1.0
        x, y = side * float(np.random.uniform(*self.MUG_X)), float(np.random.uniform(*self.MUG_Y))
        self.mug = create_actor(self, pose=sapien.Pose([x, y, TABLE_Z], q),
                                modelname=MUG, convex=True, model_id=int(np.random.choice(self.MUG_IDS)))
        self.prohibit(self.mug, padding=0.05)
        self.remember_up(self.mug)
        self._measure_body()
        a = self.axis_point()
        e, c = raw_extents(BOOK, BOOK_ID)
        k = model_size(BOOK, BOOK_ID) / e
        front = float(self.world_vertices(self.mug)[:, 1].min())            # the handle's tip, or the body's
        by = front - self.BOOK_GAP - 0.5 * e[1] * k[1]
        bz = TABLE_Z + (c[0] + 0.5 * e[0]) * k[0]
        self.book = create_actor(self, pose=sapien.Pose([float(a[0]), float(by), float(bz)], BOOK_Q),
                                 modelname=BOOK, convex=True, is_static=True, model_id=BOOK_ID)
        self.prohibit(self.book, padding=0.03)
        cx = side * float(np.random.uniform(*self.COASTER_X))
        self.coaster = create_actor(self, pose=sapien.Pose([cx, float(a[1]), TABLE_Z], [0.5, 0.5, 0.5, 0.5]),
                                    modelname=COASTER, convex=True, is_static=True, model_id=0)
        self.prohibit(self.coaster, padding=0.03)

    def task_instruction(self) -> str:
        return "Put the mug on the coaster, upright, with its handle pointing to the right."

    # -- geometry of the mug -------------------------------------------------------------------------------------
    def handle_point(self) -> np.ndarray:
        return np.asarray(self.mug.get_functional_point(0)[:3], float)

    def axis_point(self) -> np.ndarray:
        """The bottom centre of the mug's body (the middle of its bottom ring of collision vertices; RoboTwin's
        functional point 1 is off the axis on some models)."""
        m = self.pose_of(self.mug)
        return m[:3, :3] @ self._axis_local + m[:3, 3]

    def handle_dir_deg(self) -> float:
        """Direction (deg, 0 = +x, 90 = +y) from the body's axis to the handle, on the table."""
        d = self.handle_point()[:2] - self.axis_point()[:2]
        return float(np.degrees(np.arctan2(d[1], d[0])))

    def handle_deg(self) -> float:
        """Angle (deg) between +x and the mug's axis-to-handle direction on the table."""
        return abs(self.handle_dir_deg())

    def _measure_body(self) -> None:
        """In the mug's own frame (y up): the axis' bottom point, the body's radius, the handle's vertices."""
        v = self.local_vertices(self.mug)
        bottom = v[v[:, 1] < v[:, 1].min() + 0.006]
        ax = 0.5 * (bottom.min(axis=0) + bottom.max(axis=0))
        self._axis_local = np.array([ax[0], v[:, 1].min(), ax[2]])
        m = self.pose_of(self.mug)
        h = m[:3, :3].T @ (self.handle_point() - m[:3, 3])
        hdir = np.array([h[0] - ax[0], h[2] - ax[2]])
        hdir /= np.linalg.norm(hdir)
        self._hdir_local = hdir
        rad = np.stack([v[:, 0] - ax[0], v[:, 2] - ax[2]], axis=1)
        r = np.linalg.norm(rad, axis=1)
        away = rad @ hdir < -0.5 * r
        self.radius = float(np.percentile(r[away], 95)) if away.any() else 0.04
        out = v[(r > self.radius + HANDLE_OUT_M) & (rad @ hdir > 0)]
        if len(out) == 0:
            self._handle_local = np.zeros((0, 3))
            return
        ro = np.linalg.norm(np.stack([out[:, 0] - ax[0], out[:, 2] - ax[2]], axis=1), axis=1)
        picks = [out[np.argmax(out[:, 1])], out[np.argmin(out[:, 1])], out[np.argmax(ro)]]
        rest = out[np.random.default_rng(0).choice(len(out), size=min(len(out), N_HANDLE_POINTS - 3), replace=False)]
        self._handle_local = np.concatenate([np.array(picks), rest])

    def is_handle(self, local: np.ndarray) -> np.ndarray:
        """Which of these points (the mug's own frame) are on the handle: beyond the body, on the handle's side."""
        rad = np.stack([local[:, 0] - self._axis_local[0], local[:, 2] - self._axis_local[2]], axis=1)
        r = np.linalg.norm(rad, axis=1)
        return (r > self.radius + HANDLE_PX_OUT_M) & (rad @ self._hdir_local > 0.3 * r)

    def handle_pixels(self) -> dict[str, int]:
        return part_pixels(self, self.mug, self.is_handle)

    def passive_ok(self, px, pts_visible):
        ok, why = super().passive_ok(px, pts_visible)
        if not ok:
            return ok, why
        for cam, n in self.handle_pixels().items():
            if n > self.MAX_HANDLE_PX:
                return False, f"clue:handle_{cam}={n}"
        return True, "ok"

    def key_points(self) -> list[np.ndarray]:
        """The handle's centre and points over the whole handle: none may be seen at the start (its top peeking
        over the body tells which way it points)."""
        m = self.pose_of(self.mug)
        return [self.handle_point()] + [m[:3, :3] @ p + m[:3, 3] for p in self._handle_local]

    def check_success(self) -> bool:
        p, c = self.axis_point(), self.coaster.get_pose().p
        return bool(np.hypot(p[0] - c[0], p[1] - c[1]) < ON_COASTER_M and self.tilt_deg(self.mug) < MAX_TILT_DEG
                    and self.handle_deg() < self.MAX_HANDLE_DEG[self.bench_tier] and self.grippers_open())

    def oracle_info(self) -> dict:
        return {"mug": self.box(self.mug), "axis": [float(v) for v in self.axis_point()],
                "handle": [float(v) for v in self.handle_point()], "handle_dir_deg": self.handle_dir_deg(),
                "body_radius": self.radius, "coaster": self.box(self.coaster),
                "tilt_deg": self.tilt_deg(self.mug), "book": self.box(self.book),
                "max_handle_deg": self.MAX_HANDLE_DEG[self.bench_tier]}
