"""An episode's full state, logged while it runs and put back on a rebuilt scene afterwards, so that it can be
rendered again from any camera at any frame rate (the teaser's views) without running the agents again.

The log holds, every 1/hz simulated seconds, each articulation's root pose and joint positions (the robot, cabinets,
drawers) and the pose of each moving body (``PhysxRigidDynamicComponent``: the objects; static ones never move).
A scene rebuilt from the same task, seed and tier has the same articulations and bodies in the same order;
:func:`restore` checks their names before it writes a frame. Pure numpy: SAPIEN objects are only duck-typed here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def is_moving_body(entity) -> bool:
    """An entity with a dynamic (or kinematic) rigid body: the only kind that can move during an episode."""
    return any(type(c).__name__ == "PhysxRigidDynamicComponent" for c in getattr(entity, "components", ()))


def _parts(scene, is_moving) -> tuple[list, list]:
    return list(scene.get_all_articulations()), [e for e in scene.get_all_actors() if is_moving(e)]


def _vec(pose) -> np.ndarray:
    return np.concatenate([np.asarray(pose.p, float).reshape(3), np.asarray(pose.q, float).reshape(4)])


class StateLog:
    """Frames of one scene's state, at most ``hz`` per simulated second (:meth:`maybe_add` on every physics tick)."""

    def __init__(self, scene, hz: float = 30.0, is_moving=is_moving_body):
        if hz <= 0:
            raise ValueError("hz must be positive")
        self.arts, self.bodies = _parts(scene, is_moving)
        self.period = 1.0 / float(hz)
        self.hz = float(hz)
        self.next_t = 0.0
        self.t: list[float] = []
        self.root: list[np.ndarray] = []
        self.qpos: list[list[np.ndarray]] = [[] for _ in self.arts]
        self.body: list[np.ndarray] = []

    def maybe_add(self, t: float) -> bool:
        """Log a frame if ``t`` has reached the next frame time."""
        if t + 1e-9 < self.next_t:
            return False
        self.t.append(float(t))
        self.root.append(np.stack([_vec(a.root_pose) for a in self.arts]) if self.arts else np.zeros((0, 7)))
        for i, a in enumerate(self.arts):
            self.qpos[i].append(np.asarray(a.qpos, float).copy())
        self.body.append(np.stack([_vec(e.pose) for e in self.bodies]) if self.bodies else np.zeros((0, 7)))
        while self.next_t <= t + 1e-9:
            self.next_t += self.period
        return True

    def __len__(self) -> int:
        return len(self.t)

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # the episode may end while the physics thread is adding a frame: keep the frames that are whole
        n = min([len(self.t), len(self.root), len(self.body)] + [len(q) for q in self.qpos])
        arrays = {"t": np.asarray(self.t[:n]), "hz": np.asarray(self.hz),
                  "art_names": np.asarray([a.name for a in self.arts], dtype=str),
                  "body_names": np.asarray([e.name for e in self.bodies], dtype=str),
                  "art_root": np.asarray(self.root[:n]).reshape(n, len(self.arts), 7),
                  "body_pose": np.asarray(self.body[:n]).reshape(n, len(self.bodies), 7)}
        for i, q in enumerate(self.qpos):
            arrays[f"qpos_{i}"] = np.asarray(q[:n])
        np.savez_compressed(path, **arrays)
        return path


def load_state(path) -> dict:
    with np.load(Path(path)) as z:
        n_arts = len(z["art_names"])
        return {"t": z["t"], "hz": float(z["hz"]), "art_names": [str(s) for s in z["art_names"]],
                "body_names": [str(s) for s in z["body_names"]], "art_root": z["art_root"],
                "body_pose": z["body_pose"], "qpos": [z[f"qpos_{i}"] for i in range(n_arts)]}


class _Pose:
    def __init__(self, p, q):
        self.p, self.q = np.asarray(p, float), np.asarray(q, float)


def _pose_type():
    try:
        import sapien

        return sapien.Pose
    except ImportError:          # the agent venv and the unit tests: duck-typed scenes only
        return _Pose


def restore(scene, data: dict, i: int, is_moving=is_moving_body) -> None:
    """Put frame ``i`` of a loaded log on ``scene`` (rebuilt from the same task, seed and tier). No physics step:
    the caller renders right after."""
    arts, bodies = _parts(scene, is_moving)
    if [a.name for a in arts] != data["art_names"] or [e.name for e in bodies] != data["body_names"]:
        raise ValueError("not the scene the state was logged in: its articulations or moving bodies differ")
    pose = _pose_type()
    for k, a in enumerate(arts):
        v = data["art_root"][i, k]
        a.set_root_pose(pose(v[:3], v[3:]))
        a.set_qpos(data["qpos"][k][i])
    for k, e in enumerate(bodies):
        v = data["body_pose"][i, k]
        e.set_pose(pose(v[:3], v[3:]))
