"""Upside-down cups that hide small items: a reusable hider (``_components.Hider``, one slot per cup), plus the
small items that fit under them, a scripted cup shuffle (shell game) and a turntable.

A cup is a RoboTwin cup model turned upside down, its rim on the table. Only models whose rim sits flat upside
down, that are opaque, leave room for a small item and are narrow enough at their (upturned) bottom for the
gripper (8.9 cm wide open) are listed in :data:`COVERS`. A slot's content rides with its cup: when a cup is
lifted or moved, its slot no longer hides it (:meth:`Cups.hidden` / :meth:`Cups.revealed` look at where the cup
and the content are now, not at where they started).

Use::

    cups = Cups(task, [(-0.18, 0.0), (0.0, -0.02), (0.18, 0.0)], cover=("021_cup", 1))
    battery = cups.put(1, "061_battery", 0, scale=SMALL_ITEMS["061_battery"].scale)
    cups.hidden(1), cups.revealed(1), cups.reveal_info(1), cups.cover_of(battery)

Everything random comes from numpy's global generator (RoboTwin seeds it per episode).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sapien

from ._components import Slot
from .base import TABLE_Z, UPRIGHT, quat_mul, quat_z

#: a RoboTwin model stood up with UPRIGHT (its y axis up), then turned upside down (180 deg about world x)
FLIP = quat_mul([0.0, 1.0, 0.0, 0.0], UPRIGHT)
#: the gripper closes this far below a cup's top to lift it
GRIP_DEPTH = 0.02
#: how high a cup is lifted to show what it hid
LIFT_M = 0.12


@dataclass(frozen=True)
class CoverModel:
    """A cup model usable upside down. Sizes (m) at its model_data scale, measured on its collision mesh."""
    model: str
    mid: int
    name: str              # what instructions call it
    height: float          # rim to (upturned) bottom
    top_r: float           # radius of the upturned bottom, where the gripper closes
    rim_r: float           # outer radius of the rim
    cavity: tuple          # ((h, r), ...): an item up to h tall fits within r of the axis


#: opaque cups that stand flat upside down (no tilt after 1.5 s), hollow (cavity >= 7 cm deep), and at most 6.8 cm
#: wide at the upturned bottom. Measured by ray casting their collision meshes. Not listed: 021_cup 4 and 5 (7.6-
#: 7.8 cm at the bottom), 6-8 (filled: cavity 1.5 cm), 9-12 and the 039 mugs (handles; 7.6 cm and wider bodies;
#: 9-12 fall over upside down), the 002 bowls (11-14 cm wide, nothing to grasp on their upturned foot).
COVERS: dict[tuple[str, int], CoverModel] = {
    ("021_cup", 0): CoverModel("021_cup", 0, "cup", 0.089, 0.034, 0.042,
                               ((0.017, 0.036), (0.05, 0.032), (0.083, 0.028))),
    ("021_cup", 1): CoverModel("021_cup", 1, "cup", 0.091, 0.030, 0.038, ((0.036, 0.032), (0.074, 0.028))),
    ("021_cup", 2): CoverModel("021_cup", 2, "cup", 0.112, 0.031, 0.038, ((0.009, 0.032), (0.071, 0.028))),
    ("021_cup", 3): CoverModel("021_cup", 3, "cup", 0.081, 0.032, 0.037, ((0.058, 0.028), (0.075, 0.024))),
}


@dataclass(frozen=True)
class SmallItem:
    """A small item that fits under every cup of :data:`COVERS` (at ``scale``; None: its model_data scale)."""
    model: str
    ids: tuple
    name: str
    plural: str
    scale: float | None


#: battery and block models are made about 1.9 m long (model_data scale 1): they are always built at ``scale``.
#: At these scales: battery 4.6 x 1.4-1.8 cm lying, block 2.3-2.8 cm wide and 4.3 cm tall standing, toy car
#: 4.6 cm long and 1.2-1.3 cm high.
SMALL_ITEMS: dict[str, SmallItem] = {
    "061_battery": SmallItem("061_battery", (0, 5), "battery", "batteries", 0.024),
    "108_block": SmallItem("108_block", (0, 1, 3, 5), "wooden block", "wooden blocks", 0.022),
    "057_toycar": SmallItem("057_toycar", (1, 3), "toy car", "toy cars", 0.024),
}


def choose_cover(covers=None) -> CoverModel:
    """A random cup model (numpy's global generator)."""
    keys = list(covers or COVERS)
    return COVERS[keys[int(np.random.randint(len(keys)))]]


def rigid_body(actor):
    return getattr(actor, "actor", actor).find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)


def set_kinematic(actor, on: bool) -> None:
    """Make a dynamic actor kinematic (driven by :func:`drive_to`) or dynamic again (at rest)."""
    body = rigid_body(actor)
    body.kinematic = bool(on)
    if not on:
        body.set_linear_velocity([0.0, 0.0, 0.0])
        body.set_angular_velocity([0.0, 0.0, 0.0])


def drive_to(actor, pose: sapien.Pose) -> None:
    """Where a kinematic actor is to be after the next physics step (world pose, table offset included)."""
    rigid_body(actor).set_kinematic_target(pose)


def table_top(task) -> float:
    """World z of the table top in this episode (RoboTwin moves the table by ``table_z_bias``)."""
    return TABLE_Z + float(getattr(task, "table_z_bias", 0.0))


def _matrix(actor) -> np.ndarray:
    return np.asarray(getattr(actor, "actor", actor).get_pose().to_transformation_matrix(), float)


def settle_at(task, actor, xy, bottom_z: float) -> None:
    """Move a just-built actor so its collision footprint is centred on ``xy`` and its lowest point is at
    ``bottom_z`` (world)."""
    entity = getattr(actor, "actor", actor)
    v = task.world_vertices(actor)
    lo, hi = v.min(axis=0), v.max(axis=0)
    pose = entity.get_pose()
    p = np.asarray(pose.p, float) + [xy[0] - (lo[0] + hi[0]) / 2, xy[1] - (lo[1] + hi[1]) / 2, bottom_z - lo[2]]
    entity.set_pose(sapien.Pose([float(c) for c in p], list(pose.q)))


def make_item(task, modelname: str, model_id: int, scale=None, yaw: float = 0.0, xy=(0.0, 0.0), lift: float = 0.0):
    """A small item standing as RoboTwin stands it (UPRIGHT), turned ``yaw`` (rad) about the vertical, its
    footprint centred on ``xy`` and its lowest point ``lift`` above the table. Returns the Actor."""
    from robotwin.envs.utils import create_actor

    from ._scene import create_scaled

    q = quat_mul(quat_z(float(yaw)), UPRIGHT)
    pose = sapien.Pose([float(xy[0]), float(xy[1]), TABLE_Z + 0.05], q)
    if scale is None:
        actor = create_actor(task, pose=pose, modelname=modelname, convex=True, model_id=model_id)
    else:
        actor = create_scaled(task, pose, modelname, model_id, scale)
    settle_at(task, actor, xy, table_top(task) + lift)
    return actor


def raised(task, actor, base_z: float, dz: float = 0.02) -> bool:
    """The actor's lowest point is more than ``dz`` above ``base_z`` (held up)."""
    return bool(task.world_vertices(actor)[:, 2].min() > base_z + dz)


def footprint_of(task, actor) -> dict:
    """World facts of a small item for solvers: centre and top of its box, its long axis (deg, 0 = along x) and
    the gripper yaw (deg) that closes across it, its half size across."""
    v = task.world_vertices(actor)
    lo, hi = v.min(axis=0), v.max(axis=0)
    xy = v[:, :2] - v[:, :2].mean(axis=0)
    w, vec = np.linalg.eigh(np.cov(xy.T))
    long_axis = vec[:, int(np.argmax(w))]
    ang = float(np.degrees(np.arctan2(long_axis[1], long_axis[0])))
    across = xy @ vec[:, int(np.argmin(w))]
    yaw = (ang + 90.0 + 90.0) % 180.0 - 90.0
    return {"center": [float(c) for c in (lo + hi) / 2], "top": float(hi[2]), "bottom": float(lo[2]),
            "long_deg": ang, "grip_yaw": yaw, "half_across": float(np.abs(across).max()),
            "radius": float(np.hypot(*(hi[:2] - lo[:2])) / 2)}


class Cups:
    """``len(xys)`` identical cups (``cover``: a key of :data:`COVERS` or a CoverModel; ``size`` scales it) upside
    down on the table at world ``xys``, each turned a random yaw (they look alike from every side). ``body`` is
    ``dynamic`` (default) or ``kinematic`` (scripted motion, :class:`Shuffle`); :meth:`set_body` switches."""

    kind = "cover"

    def __init__(self, task, xys, cover=("021_cup", 0), size: float = 1.0, body: str = "dynamic",
                 prohibit_padding: float | None = 0.02, base_z: float | None = None):
        from ._scene import create_scaled, model_size, model_size_raw

        self.task = task
        #: world z of the surface the cups and their contents stand on (default: the table top)
        self.base_z = table_top(task) if base_z is None else float(base_z)
        self.cover = cover if isinstance(cover, CoverModel) else COVERS[tuple(cover)]
        self.size = float(size)
        s0 = model_size(self.cover.model, self.cover.mid) / model_size_raw(self.cover.model, self.cover.mid)
        self.scale = [float(v) * self.size for v in s0]
        self.cups, self.home, self.contents = [], [], {}
        top = self.base_z
        for x, y in xys:
            q = quat_mul(quat_z(float(np.random.uniform(-np.pi, np.pi))), FLIP)
            cup = create_scaled(task, sapien.Pose([float(x), float(y), TABLE_Z + 0.2], q), self.cover.model,
                                self.cover.mid, self.scale, body=body)
            settle_at(task, cup, (x, y), top + 0.0005)
            self.cups.append(cup)
            self.home.append((float(x), float(y)))
        # the cup's axis and rim centre in its own frame (the collision box's centre across; rim at its far end)
        v = task.local_vertices(self.cups[0])
        lo, hi = v.min(axis=0), v.max(axis=0)
        self._axis_local = (lo + hi) / 2
        self._down_local = np.array([0.0, 1.0, 0.0])       # model y points down when upturned
        self._top_local = np.array([self._axis_local[0], lo[1], self._axis_local[2]])   # upturned bottom
        self._rim_local = np.array([self._axis_local[0], hi[1], self._axis_local[2]])
        if prohibit_padding is not None and hasattr(task, "prohibit"):
            for cup in self.cups:
                task.prohibit(cup, padding=prohibit_padding)

    # -- geometry ------------------------------------------------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.cups)

    @property
    def height(self) -> float:
        return self.cover.height * self.size

    @property
    def rim_r(self) -> float:
        return self.cover.rim_r * self.size

    @property
    def top_r(self) -> float:
        return self.cover.top_r * self.size

    def free_radius(self, h: float) -> float:
        """How far from the axis an item up to ``h`` tall may reach and still fit under the cup."""
        rs = [r for hh, r in self.cover.cavity if h <= hh * self.size]
        return (max(rs) if rs else 0.0) * self.size - 0.002

    def top(self, k: int) -> np.ndarray:
        """World point at the centre of cup ``k``'s top (its upturned bottom)."""
        m = _matrix(self.cups[k])
        return m[:3, :3] @ self._top_local + m[:3, 3]

    def rim_center(self, k: int) -> np.ndarray:
        m = _matrix(self.cups[k])
        return m[:3, :3] @ self._rim_local + m[:3, 3]

    def axis_xy(self, k: int) -> np.ndarray:
        return self.rim_center(k)[:2]

    def tilt_deg(self, k: int) -> float:
        """Angle (deg) between cup ``k``'s axis and straight down (0: upside down and level)."""
        down = _matrix(self.cups[k])[:3, :3] @ self._down_local
        return float(np.degrees(np.arccos(np.clip(-down[2], -1.0, 1.0))))

    def rim_lift(self, k: int) -> float:
        """How far (m) the middle of cup ``k``'s rim is above the surface it stands on (pose only: cheap)."""
        return float(self.rim_center(k)[2] - self.base_z)

    def resting(self, k: int, tilt_deg: float = 5.0, lift_m: float = 0.006) -> bool:
        """Cup ``k`` stands upside down on its rim on the table."""
        return self.tilt_deg(k) < tilt_deg and self.rim_lift(k) < lift_m

    def covers(self, k: int, actor, margin: float = 0.003) -> bool:
        """Cup ``k`` rests over the whole of ``actor`` (nothing of it outside the rim or above the cup)."""
        if not self.resting(k):
            return False
        v = self.task.world_vertices(actor)
        r = np.hypot(v[:, 0] - self.axis_xy(k)[0], v[:, 1] - self.axis_xy(k)[1])
        return bool(r.max() < self.rim_r - margin and v[:, 2].max() < self.top(k)[2])

    def cover_of(self, actor) -> int | None:
        """The cup that covers ``actor`` now, or None."""
        for k in range(self.n):
            if self.covers(k, actor):
                return k
        return None

    def uncovered(self, actor) -> bool:
        return self.cover_of(actor) is None

    def clear_of(self, k: int, actor, above_m: float = 0.04) -> bool:
        """Cup ``k`` is out of the way of ``actor``: its rim at least ``above_m`` above the actor's top, or no part
        of the cup over the actor."""
        v = self.task.world_vertices(actor)
        if self.rim_lift(k) + self.base_z > v[:, 2].max() + above_m:
            return True
        c = self.axis_xy(k)
        r = np.hypot(v[:, 0] - c[0], v[:, 1] - c[1])
        return bool(r.min() > self.rim_r + 0.005)

    # -- the Hider interface ---------------------------------------------------------------------------------
    def entity_ids(self) -> list[int]:
        return [int(getattr(c, "actor", c).per_scene_id) for c in self.cups]

    def slots(self) -> list[Slot]:
        out = []
        h = self.cover.cavity[-1][0] * self.size
        for k in range(self.n):
            x, y = self.home[k]
            r = self.free_radius(0.0)
            z0 = self.base_z
            out.append(Slot(name=f"cup {k}", region={"min": [x - r, y - r, z0], "max": [x + r, y + r, z0 + h]},
                            reveal="lift", capacity_m=(float(r * np.sqrt(2)), float(r * np.sqrt(2)), float(h)),
                            meta={"cup": k, "free_radius": [[float(hh * self.size), float(rr * self.size - 0.002)]
                                                            for hh, rr in self.cover.cavity]}))
        return out

    def put(self, slot: int, modelname: str, model_id: int, *, scale=None, yaw: float | None = None,
            offset=(0.0, 0.0)):
        """Create the model standing (as RoboTwin stands it) under cup ``slot``, turned ``yaw`` (rad; random when
        None), its footprint ``offset`` from the cup's axis. Raises ValueError if it does not fit under the cup."""
        yaw = float(np.random.uniform(-np.pi, np.pi)) if yaw is None else float(yaw)
        c = self.axis_xy(slot)
        xy = (float(c[0] + offset[0]), float(c[1] + offset[1]))
        actor = make_item(self.task, modelname, model_id, scale=scale, yaw=yaw, xy=xy,
                          lift=self.base_z - table_top(self.task) + 0.001)
        v = self.task.world_vertices(actor)
        reach = float(np.hypot(v[:, 0] - c[0], v[:, 1] - c[1]).max())
        h = float(v[:, 2].max() - v[:, 2].min())
        if reach > self.free_radius(h):
            raise ValueError(f"{modelname} {model_id} ({reach:.3f} m from the axis, {h:.3f} m tall) does not fit "
                             f"under {self.cover.model} {self.cover.mid} x{self.size}")
        self.contents.setdefault(slot, []).append(actor)
        return actor

    def hidden(self, slot: int) -> bool:
        """Cup ``slot`` rests over all it hid (an empty slot: the cup rests on the table)."""
        return all(self.covers(slot, a) for a in self.contents.get(slot, [])) and self.resting(slot)

    def revealed(self, slot: int) -> bool:
        """Cup ``slot`` is lifted or moved off what it hid (an empty slot: lifted or tipped over; cups that ride a
        turntable or are shuffled leave where they stood without revealing anything)."""
        items = self.contents.get(slot, [])
        if items:
            return all(self.clear_of(slot, a) for a in items)
        return bool(self.rim_lift(slot) > 0.04 or self.tilt_deg(slot) > 30.0)

    def reveal_info(self, slot: int) -> dict:
        """A straight-down grasp of the cup's upturned bottom, ``GRIP_DEPTH`` below its top, then a lift."""
        t = self.top(slot)
        return {"grasp": [float(t[0]), float(t[1]), float(t[2] - GRIP_DEPTH)], "pitch": 90.0, "yaw": 90.0,
                "lift": LIFT_M, "top": [float(v) for v in t], "top_r": self.top_r, "rim_r": self.rim_r,
                "height": self.height}

    # -- scripted motion --------------------------------------------------------------------------------------
    def set_body(self, kinematic: bool, ks=None) -> None:
        for k in (range(self.n) if ks is None else ks):
            set_kinematic(self.cups[k], kinematic)

    def states(self) -> dict[str, bool]:
        """Per cup: revealed now (for the evaluator's count of reveals; ``BenchTask.hider_states``)."""
        return {f"cup {k}": self.revealed(k) for k in range(self.n)}

    def oracle_info(self) -> list[dict]:
        out = []
        for k in range(self.n):
            out.append({"cup": k, "axis": [float(v) for v in self.axis_xy(k)], "home": list(self.home[k]),
                        "resting": self.resting(k), "rim_lift": self.rim_lift(k), "tilt_deg": self.tilt_deg(k),
                        "reveal": self.reveal_info(k)})
        return out


# -- the shell game ------------------------------------------------------------------------------------------
def _ease(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * s)


@dataclass(frozen=True)
class Swap:
    """Cups at positions ``a`` and ``b`` (indices into the shuffle's places) trade places from ``t0`` (s) for
    ``dur`` (s): each runs along half an ellipse round the middle, ``far`` (m) beyond it (+y side of the line a
    -> b turned left) and ``near`` (m) on the other side; the two pass each other there."""
    a: int
    b: int
    t0: float
    dur: float
    far: float = 0.07
    near: float = 0.03


class Shuffle:
    """Scripted kinematic swaps of upside-down cups (``Cups`` built kinematic), each carrying what it hides.

    ``places``: the world xy the cups stand at (cup k at place k first). ``on_step(t)`` drives every cup (and its
    content, kept at its offset from the cup) to where the schedule has it at ``t``. ``where(t)`` gives which cup
    is at which place after the swaps that ended by ``t``."""

    def __init__(self, cups: Cups, swaps: list[Swap], places=None):
        self.cups = cups
        self.swaps = sorted(swaps, key=lambda s: s.t0)
        self.places = [tuple(map(float, p)) for p in (places or cups.home)]
        self.z = {}
        self._offsets = {}
        for k in range(cups.n):
            p = _matrix(cups.cups[k])
            self.z[k] = (float(p[2, 3]), list(getattr(cups.cups[k], "actor", cups.cups[k]).get_pose().q))
            for a in cups.contents.get(k, []):
                pa = getattr(a, "actor", a).get_pose()
                self._offsets[id(a)] = (np.asarray(pa.p, float) - p[:3, 3], list(pa.q))
        # the cup at each place at the start of each swap
        self._at = []
        at = list(range(cups.n))
        for s in self.swaps:
            self._at.append(list(at))
            at[s.a], at[s.b] = at[s.b], at[s.a]
        self.final = at

    @property
    def end(self) -> float:
        return max((s.t0 + s.dur for s in self.swaps), default=0.0)

    def where(self, t: float) -> list[int]:
        """Cup index at each place once the swaps that ended by ``t`` are done (a swap under way: its start)."""
        at = list(range(self.cups.n))
        for s in self.swaps:
            if t >= s.t0 + s.dur:
                at[s.a], at[s.b] = at[s.b], at[s.a]
        return at

    def xy_at(self, t: float) -> dict[int, np.ndarray]:
        """World xy of every cup at time ``t``."""
        at = self.where(t)
        out = {at[i]: np.asarray(self.places[i], float) for i in range(len(at))}
        for idx, s in enumerate(self.swaps):
            if s.t0 <= t < s.t0 + s.dur:
                cups_at = self._at[idx]
                ca, cb = cups_at[s.a], cups_at[s.b]
                pa, pb = np.asarray(self.places[s.a]), np.asarray(self.places[s.b])
                mid, half = (pa + pb) / 2, (pb - pa) / 2
                left = np.array([-half[1], half[0]]) / (np.linalg.norm(half) + 1e-12)
                if left[1] < 0:
                    left = -left
                th = np.pi * _ease((t - s.t0) / s.dur)
                out[ca] = mid - half * np.cos(th) + left * s.far * np.sin(th)
                out[cb] = mid + half * np.cos(th) - left * s.near * np.sin(th)
        return out

    def drive(self, t: float) -> None:
        """Set the kinematic targets of every cup and its content for time ``t``."""
        for k, xy in self.xy_at(t).items():
            cup = self.cups.cups[k]
            z, q = self.z[k]
            m = _matrix(cup)
            axis_now = m[:3, :3] @ self.cups._axis_local + m[:3, 3]
            target = m[:3, 3] + np.array([xy[0] - axis_now[0], xy[1] - axis_now[1], z - m[2, 3]])
            drive_to(cup, sapien.Pose([float(v) for v in target], q))
            for a in self.cups.contents.get(k, []):
                off, qa = self._offsets[id(a)]
                drive_to(a, sapien.Pose([float(v) for v in target + off], qa))

    def swept(self, pad: float = 0.0) -> list[float]:
        """[x_min, y_min, x_max, y_max] of the table the cups pass over, for prohibited areas."""
        pts = []
        for s in self.swaps:
            for t in np.linspace(s.t0, s.t0 + s.dur, 21):
                pts += [p for p in self.xy_at(t).values()]
        pts += [np.asarray(p) for p in self.places]
        pts = np.asarray(pts)
        r = self.cups.rim_r + pad
        return [float(pts[:, 0].min() - r), float(pts[:, 1].min() - r), float(pts[:, 0].max() + r),
                float(pts[:, 1].max() + r)]


# -- the turntable ---------------------------------------------------------------------------------------------
class Turntable:
    """RoboTwin's plate (003_plate) built ``2 * radius`` wide (its visual; the collision dish is 84 % of that) and
    ``height`` times its own height (0.025: as turntable_pick's; lower makes the dish flatter), as a kinematic body
    that :meth:`drive` turns about the vertical through ``center`` at ``deg_per_s``, except during the ``pauses``
    ((start, end) s: it stands still, slowing down and speeding up over ``ramp_s`` on either side). Things
    standing on it ride along by friction. Its floor is flat out to :meth:`flat_radius`; beyond it rises to the
    rim."""

    #: the plate's floor profile: (fraction of its collision radius, height of its top there in units of the model,
    #: whose rim is 1.12 high); built at ``height`` a unit is ``height`` metres
    PROFILE = ((0.6, 0.003), (0.65, 0.013), (0.7, 0.036), (0.75, 0.073), (0.8, 0.112), (0.85, 0.378), (0.9, 0.514))
    #: the collision dish's radius as a fraction of the visual's
    COLLISION = 7.70 / 9.19

    def __init__(self, task, center, radius: float, deg_per_s: float, phase0: float = 0.0, t_start: float = 0.0,
                 height: float = 0.025, lift: float = 0.0, pauses=(), ramp_s: float = 0.6):
        from ._scene import create_scaled, model_size

        plate = model_size("003_plate", 0) / 0.025              # unscaled
        s = 2 * radius / plate[0]
        self.task, self.center, self.radius = task, (float(center[0]), float(center[1])), float(radius)
        #: how far the turntable floats above the table (its floor is at its base: what stands on it would
        #: otherwise also touch the table)
        self.lift = float(lift)
        self.omega = float(np.radians(deg_per_s))
        self.phase0, self.t_start = float(phase0), float(t_start)
        self.pauses = [(float(a), float(b)) for a, b in pauses]
        self.ramp = float(ramp_s)
        self.height = float(height)
        self.actor = create_scaled(task, self.pose(0.0), "003_plate", 0, (s, self.height, s), body="kinematic")

    # -- the motion ------------------------------------------------------------------------------------------
    def speed(self, t: float) -> float:
        """Fraction of full speed at time ``t`` (0 paused, 1 running, between on a ramp)."""
        if t < self.t_start:
            return 0.0
        r = self.ramp
        for a, b in self.pauses:
            if a <= t <= b:
                return 0.0
            if a - r < t < a:
                return 0.5 + 0.5 * float(np.cos(np.pi * (t - (a - r)) / r))
            if b < t < b + r:
                return 0.5 - 0.5 * float(np.cos(np.pi * (t - b) / r))
        return 1.0

    def running(self, t: float) -> float:
        """Seconds of full-speed turning up to ``t`` (the integral of :meth:`speed`)."""
        r = self.ramp
        out = max(0.0, t - self.t_start)
        for a, b in self.pauses:
            if t <= a - r:
                break
            if t < a:                                        # slowing down
                u = t - (a - r)
                out -= u - (u / 2 + r / (2 * np.pi) * np.sin(np.pi * u / r))
            elif t <= b:
                out -= (t - a) + r / 2
            elif t < b + r:                                  # speeding up
                u = t - b
                out -= (b - a) + r / 2 + u - (u / 2 - r / (2 * np.pi) * np.sin(np.pi * u / r))
            else:
                out -= (b - a) + r
        return float(out)

    def steady_until(self, t: float) -> float:
        """When the present speed (running or paused) next starts to change."""
        r = self.ramp
        for a, b in self.pauses:
            if t < a - r:
                return a - r
            if t <= b:
                return b if t >= a else a
            if t < b + r:
                return b + r
        return float("inf")

    def flat_radius(self, rise_m: float = 0.001) -> float:
        """Out to where the floor rises less than ``rise_m``."""
        f = max([f for f, h in self.PROFILE if h * self.height <= rise_m] or [0.5])
        return self.radius * self.COLLISION * f

    def angle(self, t: float) -> float:
        """The turntable's turn (rad) at time ``t``."""
        return self.phase0 + self.omega * self.running(t)

    def pose(self, t: float, biased: bool = False) -> sapien.Pose:
        z = TABLE_Z + self.lift + (float(getattr(self.task, "table_z_bias", 0.0)) if biased else 0.0)
        return sapien.Pose([self.center[0], self.center[1], z], quat_mul(quat_z(self.angle(t)), UPRIGHT))

    def drive(self, t_next: float) -> None:
        drive_to(self.actor, self.pose(t_next, biased=True))

    def top_z(self) -> float:
        return float(self.task.world_vertices(self.actor)[:, 2].max())

    def surface_z(self, r: float, band: float = 0.012) -> float:
        """World z of the turntable's upper surface within ``band`` of ``r`` from its centre (the highest there)."""
        v = self.task.world_vertices(self.actor)
        d = np.hypot(v[:, 0] - self.center[0], v[:, 1] - self.center[1])
        near = v[np.abs(d - r) < band]
        return float(near[:, 2].max()) if len(near) else self.top_z()

    def ring_xy(self, r: float, ang: float) -> tuple[float, float]:
        """World xy at radius ``r`` and azimuth ``ang`` (rad, from +x) about the centre."""
        return (self.center[0] + r * float(np.cos(ang)), self.center[1] + r * float(np.sin(ang)))

    def azimuth(self, xy) -> float:
        return float(np.arctan2(xy[1] - self.center[1], xy[0] - self.center[0]))

    def predict_xy(self, xy, t_now: float, t_then: float) -> tuple[float, float]:
        """Where a point riding the turntable at ``xy`` at ``t_now`` will be at ``t_then`` (knowing the pauses)."""
        r = float(np.hypot(xy[0] - self.center[0], xy[1] - self.center[1]))
        return self.ring_xy(r, self.azimuth(xy) + self.angle(t_then) - self.angle(t_now))


# -- the plate ---------------------------------------------------------------------------------------------------
def add_plate(task, xy, size: float = 0.8):
    """The static plate of "put it on the plate" tasks (RoboTwin 003_plate as ``BenchTask.add_plate``), ``size``
    times its 23 cm: cups leave little room in front of the robot. Sets ``task.plate``."""
    from robotwin.envs.utils import create_actor

    s = 0.025 * float(size)
    task.plate = create_actor(task, pose=sapien.Pose([float(xy[0]), float(xy[1]), 0.74], [0.5, 0.5, 0.5, 0.5]),
                              modelname="003_plate", scale=(s, s, s), is_static=True, convex=True)
    task.prohibit(task.plate, padding=0.04)
    return task.plate
