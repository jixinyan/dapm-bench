"""Helpers for the simulator tests (RoboTwin venv): build worlds and tasks, move time, teleport."""

from __future__ import annotations

import contextlib

import numpy as np

BUILTIN = "place_empty_cup"  # a RoboTwin 2.0 task, used before our own tasks exist


@contextlib.contextmanager
def opened(task: str = BUILTIN, seed: int = 0, tier: str = "easy"):
    from dapm_bench.sim.world import RealtimeTwin, prepare

    prepare()
    world = RealtimeTwin()
    try:
        world.open_task(task, seed, tier)
        yield world
    finally:
        world.close()


def joints(world, arm: str) -> np.ndarray:
    return np.asarray(world.proprio()[arm]["joints"], float)


def teleport(actor, xyz, quat=None) -> None:
    """Put a RoboTwin Actor (or a sapien Entity) at a world position, keeping its orientation unless given."""
    import sapien

    entity = getattr(actor, "actor", actor)
    pose = entity.get_pose()
    entity.set_pose(sapien.Pose(list(map(float, xyz)), list(pose.q) if quat is None else list(quat)))
