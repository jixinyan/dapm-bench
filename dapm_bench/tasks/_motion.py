"""Scripted movers: reusable pieces that move existing RoboTwin models by themselves (kinematic bodies driven from
a task's ``on_step``), for the dynamic tasks.

- :class:`Turntable`: a disc (RoboTwin's 003_plate built wider and thin) turning about its centre, steadily or on a
  stop-go schedule (:func:`stop_go_schedule`); what stands on it rides along by friction. Either way the time an
  agent starts does not matter.
- :class:`PathMover`: drives one actor along a timed route of straight legs with stops (stop and go), its heading
  along its travel; :func:`station_walk` samples such a route as a random walk over stations, round an obstacle,
  and :func:`route_legs` times it. The actor is kinematic while it is driven; :meth:`PathMover.release` hands it to
  physics (when a gripper pinches it, say).

Both answer ``pose_at(t)`` for any simulated time, so tests and oracles can predict them, and ``oracle(t)`` with
plain JSON of their state. Everything random is drawn by the task (numpy's global generator) and passed in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sapien

from ._scene import create_scaled, model_size
from .base import TABLE_Z, UPRIGHT, quat_mul, quat_z


def _body(actor):
    return getattr(actor, "actor", actor).find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)


def _biased(task, pose: sapien.Pose) -> sapien.Pose:
    """A pose given at the unbiased table height, moved to this episode's table (``create_actor`` does the same)."""
    return sapien.Pose(np.asarray(pose.p, float) + [0.0, 0.0, float(getattr(task, "table_z_bias", 0.0))], pose.q)


class Turntable:
    """A kinematic disc of ``radius`` at world ``center`` (x, y) on the table, at angle ``phase0`` (rad) at simulated
    time 0, turning at a rate that changes over time: ``schedule`` is a list of (start time s, deg/s; signed, + is
    counter-clockwise seen from above), the first starting at 0. A single rate gives a steady turn."""

    def __init__(self, task, center, radius: float, schedule, phase0: float = 0.0):
        self.task = task
        self.center = (float(center[0]), float(center[1]))
        self.radius = float(radius)
        if np.ndim(schedule) == 0:
            schedule = [(0.0, float(schedule))]
        self.schedule = [(float(t), float(np.radians(w))) for t, w in schedule]
        self.phase0 = float(phase0)
        # the angle at the start of each segment
        self._a0 = [self.phase0]
        for (t0, w0), (t1, _) in zip(self.schedule, self.schedule[1:]):
            self._a0.append(self._a0[-1] + w0 * (t1 - t0))
        plate = model_size("003_plate", 0) / 0.025              # unscaled
        s = 2 * self.radius / plate[0]
        self.actor = create_scaled(task, self.pose_at(0.0), "003_plate", 0, (s, 0.025, s), body="kinematic")

    def _segment(self, t: float) -> int:
        k = 0
        while k + 1 < len(self.schedule) and self.schedule[k + 1][0] <= t:
            k += 1
        return k

    def angle(self, t: float) -> float:
        k = self._segment(float(t))
        return self._a0[k] + self.schedule[k][1] * (float(t) - self.schedule[k][0])

    def omega_at(self, t: float) -> float:
        """The turning rate now (rad/s)."""
        return self.schedule[self._segment(float(t))][1]

    def pose_at(self, t: float) -> sapien.Pose:
        return sapien.Pose([self.center[0], self.center[1], TABLE_Z], quat_mul(quat_z(self.angle(t)), UPRIGHT))

    def step(self, t: float, dt: float) -> None:
        self._t = t
        _body(self.actor).set_kinematic_target(_biased(self.task, self.pose_at(t + dt)))

    def azimuth_deg(self, actor) -> float:
        """Where an actor stands round the centre (degrees, 0 = +x, 90 = +y)."""
        p = getattr(actor, "actor", actor).get_pose().p
        return float(np.degrees(np.arctan2(p[1] - self.center[1], p[0] - self.center[0])))

    def oracle(self) -> dict:
        """Its state now: the rate it turns at at this moment (not what it will do next)."""
        return {"center": list(self.center), "radius": self.radius,
                "deg_per_s": float(np.degrees(self.omega_at(getattr(self, "_t", 0.0))))}


def stop_go_schedule(rng, max_deg_per_s: float, until_s: float, segment_s=(3.0, 8.0), levels=(0.0, 0.5, 1.0),
                     direction: float = 1.0, lead_s: float = 0.0) -> list[tuple[float, float]]:
    """A turning rate that changes every ``segment_s`` seconds (drawn) to a level drawn from ``levels`` (times
    ``max_deg_per_s`` and ``direction``; 0 is a pause, a negative level turns back), until ``until_s``. Segments
    that start before ``lead_s`` turn at the full rate (what was seen at the start is out of date by the time anyone
    acts); the draws are the same either way."""
    out, t = [], 0.0
    while t < until_s:
        level = float(rng.choice(levels))
        out.append((t, float(direction * max_deg_per_s * (1.0 if t < lead_s else level))))
        t += float(rng.uniform(*segment_s))
    return out


# -- routes ------------------------------------------------------------------------------------------------
@dataclass
class Leg:
    """From ``t0`` to ``t1`` the mover goes from ``a`` to ``b`` (world x, y); a stop has a == b."""
    t0: float
    t1: float
    a: tuple[float, float]
    b: tuple[float, float]
    heading: float                    # rad, the direction it faces on this leg (kept through a stop)

    @property
    def stop(self) -> bool:
        return self.a == self.b


def route_legs(points, speeds, stops, t_start: float, heading0: float) -> list[Leg]:
    """Legs through ``points`` (x, y): before leg ``i`` it stands still ``stops[i]`` s, then drives to point
    ``i + 1`` at ``speeds[i]`` m/s. Starts at ``t_start`` (it stands at ``points[0]`` before)."""
    legs, t, heading = [], float(t_start), float(heading0)
    for i in range(len(points) - 1):
        a, b = tuple(map(float, points[i])), tuple(map(float, points[i + 1]))
        if stops[i] > 0:
            legs.append(Leg(t, t + float(stops[i]), a, a, heading))
            t += float(stops[i])
        d = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        if d < 1e-6:
            continue
        heading = float(np.arctan2(b[1] - a[1], b[0] - a[0]))
        legs.append(Leg(t, t + d / float(speeds[i]), a, b, heading))
        t += d / float(speeds[i])
    return legs


def segment_hits_box(a, b, lo, hi) -> bool:
    """Whether the segment a-b (x, y) passes through the axis-aligned rectangle lo-hi."""
    for s in np.linspace(0.0, 1.0, 41):
        x, y = a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])
        if lo[0] < x < hi[0] and lo[1] < y < hi[1]:
            return True
    return False


def station_walk(rng, stations, start: int, n_legs: int, speed, stop, weight=None, avoid=None,
                 min_leg: float = 0.12, bounds=((-0.45, 0.45), (-0.3, 0.3))) -> tuple[list, list, list]:
    """A random walk over ``stations`` (x, y) from station ``start``: ``n_legs`` moves, each to another station at
    least ``min_leg`` away, chosen with probability proportional to ``weight(cur, nxt)``, at a speed drawn from
    ``speed`` (m/s) after a stop drawn from ``stop(cur)`` (s; none before the first move). ``avoid`` = (lo, hi), a
    rectangle (an obstacle grown by the mover's half size) the walk never crosses: a leg through it goes round one
    of its corners instead, without stopping there (legs that cannot are not taken). Returns points, speeds, stops
    for :func:`route_legs`."""
    n = len(stations)
    stations = [tuple(map(float, s)) for s in stations]
    via = {}
    for k in range(n):
        for j in range(n):
            a, b = stations[k], stations[j]
            if j == k or np.hypot(a[0] - b[0], a[1] - b[1]) < min_leg:
                continue
            if avoid is None or not segment_hits_box(a, b, *avoid):
                via[k, j] = []
                continue
            lo, hi = avoid
            corners = [(x, y) for x in (lo[0] - 0.01, hi[0] + 0.01) for y in (lo[1] - 0.01, hi[1] + 0.01)]
            ways = [c for c in corners if not segment_hits_box(a, c, lo, hi) and not segment_hits_box(c, b, lo, hi)
                    and bounds[0][0] < c[0] < bounds[0][1] and bounds[1][0] < c[1] < bounds[1][1]]
            if ways:
                via[k, j] = [min(ways, key=lambda c: np.hypot(c[0] - a[0], c[1] - a[1]) + np.hypot(c[0] - b[0], c[1] - b[1]))]
    cur = int(start)
    points, speeds, stops = [stations[cur]], [], []
    for _ in range(n_legs):
        nxt = [j for j in range(n) if (cur, j) in via]
        w = np.array([1.0 if weight is None else float(weight(cur, j)) for j in nxt])
        j = int(rng.choice(nxt, p=w / w.sum()))
        v = float(rng.uniform(*speed))
        here = float(rng.uniform(*stop(cur))) if len(points) > 1 else 0.0
        for c in via[cur, j]:                   # round a corner without stopping
            points.append(tuple(map(float, c)))
            speeds.append(v)
            stops.append(here)
            here = 0.0
        points.append(stations[j])
        speeds.append(v)
        stops.append(here)
        cur = j
    return points, speeds, stops


class PathMover:
    """Drives ``actor`` (built ``kinematic``, standing upright on the table: its model's forward axis is
    ``forward`` in its own upright frame, the angle about z that turns +x onto it) along ``legs``; ``z`` is its
    origin's height above the unbiased table top. Before the first leg it stands at the start; after the last it
    stands at the end. :meth:`release` stops the drive and makes it an ordinary dynamic body."""

    def __init__(self, task, actor, legs: list[Leg], z: float, forward: float = 0.0):
        self.task, self.actor, self.legs = task, actor, legs
        self.z, self.forward = float(z), float(forward)
        self.released_at: float | None = None

    @staticmethod
    def start_pose(legs: list[Leg], z: float, forward: float = 0.0) -> sapien.Pose:
        """Where a mover with these legs stands at time 0 (to build its actor there)."""
        a = legs[0].a
        return sapien.Pose([a[0], a[1], TABLE_Z + z], quat_mul(quat_z(legs[0].heading - forward), UPRIGHT))

    def leg_at(self, t: float) -> Leg:
        for leg in self.legs:
            if t < leg.t1:
                return leg
        return self.legs[-1]

    def xy_at(self, t: float) -> tuple[float, float]:
        leg = self.leg_at(t)
        if t <= leg.t0:
            return leg.a
        if t >= leg.t1:
            return leg.b
        s = (t - leg.t0) / (leg.t1 - leg.t0)
        return (leg.a[0] + s * (leg.b[0] - leg.a[0]), leg.a[1] + s * (leg.b[1] - leg.a[1]))

    def heading_at(self, t: float) -> float:
        return self.leg_at(t).heading

    def moving_at(self, t: float) -> bool:
        leg = self.leg_at(t)
        return (not leg.stop) and leg.t0 <= t < leg.t1

    def pose_at(self, t: float) -> sapien.Pose:
        x, y = self.xy_at(t)
        q = quat_mul(quat_z(self.heading_at(t) - self.forward), UPRIGHT)
        return sapien.Pose([x, y, TABLE_Z + self.z], q)

    def step(self, t: float, dt: float) -> None:
        if self.released_at is None:
            _body(self.actor).set_kinematic_target(_biased(self.task, self.pose_at(t + dt)))

    def release(self, t: float) -> None:
        """From now on physics moves it (it keeps no velocity)."""
        if self.released_at is not None:
            return
        body = _body(self.actor)
        body.set_kinematic(False)
        body.set_linear_velocity([0.0, 0.0, 0.0])
        body.set_angular_velocity([0.0, 0.0, 0.0])
        self.released_at = float(t)

    @property
    def end_time(self) -> float:
        return self.legs[-1].t1 if self.legs else 0.0

    def oracle(self, t: float) -> dict:
        """Plain JSON of its state now and of the leg it is on (where it is going, when it gets there, how long it
        will stand there), never further ahead: an oracle acting on an old answer is acting on an old state."""
        out = {"driven": self.released_at is None, "released_at": self.released_at,
               "heading_deg": round(float(np.degrees(self.heading_at(t) - self.forward)), 2)}
        if self.released_at is not None:
            return out
        i = next((k for k, g in enumerate(self.legs) if t < g.t1), len(self.legs) - 1)
        leg = self.legs[i]
        out["moving"] = self.moving_at(t)
        if out["moving"]:
            nxt = self.legs[i + 1] if i + 1 < len(self.legs) else None
            out.update(dest=list(leg.b), arrive_t=round(leg.t1, 3),
                       then_stops_s=round(nxt.t1 - nxt.t0, 3) if nxt is not None and nxt.stop else 0.0)
        else:
            out["here_until"] = round(leg.t1 if leg.stop else leg.t0, 3)
        return out
