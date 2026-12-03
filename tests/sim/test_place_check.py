"""place_check: the goal is false at the start; the bottle lying on the coaster is not success (standing there it
is); the instruction says nothing of the hidden outcome; the first release over the coaster topples the bottle
exactly when the episode drew it, once."""

import numpy as np
import pytest

from helpers import opened, teleport
from test_tasks import built_seeds

pytestmark = pytest.mark.sim


def _coaster_top(env) -> float:
    return float(env.box(env.coaster)["max"][2])


def _stand_on_coaster(env, dz: float = 0.003, quat=None) -> None:
    """The bottle (upright: ``quat`` its start orientation) with its base centre, its origin, over the coaster's
    centre, ``dz`` above its top."""
    c = env.coaster.get_pose().p
    teleport(env.bottle, [float(c[0]), float(c[1]), _coaster_top(env) + dz], quat)


def _hold_and_release(world, env, quat=None) -> None:
    """Stand in for a grasp and a release over the coaster: a gripper "touches" the bottle while it is just above
    the coaster, then lets go (the grippers are open at home)."""
    _stand_on_coaster(env, dz=0.012, quat=quat)
    env.gripper_touches = lambda actor: True
    world.wait_until(world.status()["sim_time"] + 0.04)
    assert env.topple.held
    del env.gripper_touches                     # the class's own check again: nothing touches it
    world.wait_until(world.status()["sim_time"] + 0.04)


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_goal_false_at_start(tier):
    for _, world in built_seeds("place_check", tier, want=2):
        env = world.env
        world.wait_until(0.5)
        assert env.check_success() is False
        assert env.upright() and not env.on_coaster()
        assert env.topple.released_at is None and not env.topple.held


def test_wrong_outcome_fails():
    """The bottle lying across the coaster is not success; the same bottle standing on it is."""
    from dapm_bench.tasks.base import quat_mul

    for _, world in built_seeds("place_check", "easy", want=1):
        env = world.env
        q_up = list(env.bottle.get_pose().q)
        lying = quat_mul([float(np.cos(np.pi / 4)), float(np.sin(np.pi / 4)), 0.0, 0.0], q_up)   # 90 deg about x
        teleport(env.bottle, [0.0, 0.0, 1.2], lying)
        axis = env.pose_of(env.bottle)[:3, :3] @ env._up_local[id(env.bottle)]
        c = env.coaster.get_pose().p
        base = np.array([c[0], c[1], 0.0]) - axis * env.bottle_h / 2
        teleport(env.bottle, [float(base[0]), float(base[1]), _coaster_top(env) + env.bottle_r + 0.004], lying)
        world.wait_until(world.status()["sim_time"] + 1.0)
        b = env.box(env.bottle)
        assert env.tilt_deg(env.bottle) > 80                          # it lies ...
        assert b["min"][2] < _coaster_top(env) + 0.01                 # ... on the coaster
        assert np.hypot(b["center"][0] - c[0], b["center"][1] - c[1]) < env.coaster_r
        assert env.check_success() is False
        teleport(env.bottle, [0.0, 0.0, 1.2], q_up)
        _stand_on_coaster(env)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is True


def test_instruction_independent_of_hidden_value():
    seen = {}
    for _, world in built_seeds("place_check", "easy", want=3):
        env = world.env
        for fires in (True, False):
            env.topple.fires = fires
            seen.setdefault(fires, set()).add(world.env.task_instruction())
    assert seen[True] == seen[False] and len(seen[True]) == 1, seen
    text = seen[True].pop()
    assert not any(w in text.lower() for w in ("topple", "fall", "tip", "roll", "check"))


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_first_release_over_the_coaster_topples_once(tier):
    with opened("place_check", 0, tier) as world:
        world.start("paused", 1.0)
        env = world.env
        env.topple.fires = True
        q_up = list(env.bottle.get_pose().q)
        assert env.grippers_open()
        _hold_and_release(world, env)
        assert env.topple.released_at is not None and env.topple.toppled_at is not None
        world.wait_until(world.status()["sim_time"] + 3.0)
        assert env.tilt_deg(env.bottle) > 60 and env.check_success() is False
        events = [e for row in world.trace for e in row.get("events", [])]
        assert [e["kind"] for e in events] == ["toppled"]
        # stood up again and released again: no second push
        at = env.topple.released_at
        _hold_and_release(world, env, quat=q_up)
        world.wait_until(world.status()["sim_time"] + 1.0)
        assert env.topple.released_at == at
        assert env.check_success() is True


def test_no_topple_when_not_drawn():
    with opened("place_check", 0, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        env.topple.fires = False
        _hold_and_release(world, env)
        assert env.topple.released_at is not None and env.topple.toppled_at is None
        world.wait_until(world.status()["sim_time"] + 1.0)
        assert env.check_success() is True


def test_no_release_while_a_hand_stays_at_the_bottle():
    """Fingers open and off the bottle, but the hand still round it: not yet released (no push, no success); the
    push comes once the hand is clear."""
    with opened("place_check", 0, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        env.topple.fires = True
        env.hands_clear = lambda: False
        _hold_and_release(world, env)
        world.wait_until(world.status()["sim_time"] + 1.0)
        assert env.topple.released_at is None and env.check_success() is False
        assert env.upright() and env.on_coaster()
        del env.hands_clear                         # the hand backs away
        world.wait_until(world.status()["sim_time"] + 2.0)
        assert env.topple.toppled_at is not None and env.tilt_deg(env.bottle) > 60


def test_hands_at_home_are_clear_of_the_bottle_on_the_coaster():
    with opened("place_check", 0, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        _stand_on_coaster(env)
        world.wait_until(world.status()["sim_time"] + 0.1)
        assert env.hands_clear()


def test_release_elsewhere_is_not_the_first_release():
    with opened("place_check", 0, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        env.topple.fires = True
        c = env.coaster.get_pose().p
        teleport(env.bottle, [float(c[0]), float(c[1]) + env.coaster_r + 0.08, _coaster_top(env) + 0.01])
        env.gripper_touches = lambda actor: True
        world.wait_until(world.status()["sim_time"] + 0.04)
        assert env.topple.held
        del env.gripper_touches
        world.wait_until(world.status()["sim_time"] + 0.5)
        assert env.topple.released_at is None and not env.topple.held
        assert env.tilt_deg(env.bottle) < 5


def test_outcome_drawn_at_build_is_reproducible():
    draws = []
    for _ in range(2):
        with opened("place_check", 3, "hard") as world:
            t = world.env.topple
            draws.append((t.fires, t.direction_deg, t.impulse_ns, t.at, t.off))
    assert draws[0] == draws[1]
