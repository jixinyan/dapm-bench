"""Test-only "solutions": put a scene into its success state with privileged access, to check success rules.

Each function takes the RealtimeTwin of an opened (and paused) episode and leaves the scene solved; the test
then lets physics settle and asks the task's own check_success.
"""

from __future__ import annotations

import numpy as np

from helpers import teleport


def _above(actor, dz=0.03):
    p = actor.get_pose().p
    return [float(p[0]), float(p[1]), float(p[2] + dz)]


def find_in_bins(world):
    env = world.env
    teleport(env.target, _above(env.plate, 0.04))


def fewest_items_bin(world):
    env = world.env
    teleport(env.loose, _above(env.bins[env.fewest], 0.06))


def find_then_lift(world):
    env = world.env
    b = env.baskets[env.target_basket]
    bp, tp = b.get_pose().p, env.target.get_pose().p
    teleport(b, [float(bp[0]), float(bp[1]), float(bp[2] + 0.12)])
    teleport(env.target, [float(tp[0]), float(tp[1]), float(tp[2] + 0.12)])
    # no arm is teleported: stand in for both grippers holding it (test_lift_needs_both_hands checks the rule)
    env.hands_on = lambda actor: {"left", "right"}


def mug_handle(world):
    import numpy as np

    from dapm_bench.tasks.base import quat_mul, quat_z

    env = world.env
    q = quat_mul(quat_z(-np.radians(env.handle_dir_deg())), list(env.mug.get_pose().q))
    p, a = np.asarray(env.mug.get_pose().p, float), env.axis_point()
    teleport(env.mug, p, q)                        # turned about its origin: where its axis is now
    a = env.axis_point()
    c = env.coaster.get_pose().p
    teleport(env.mug, [float(c[0] + p[0] - a[0]), float(c[1] + p[1] - a[1]), float(p[2] - a[2] + c[2] + 0.012)], q)


def pen_into_cup(world):
    from dapm_bench.tasks.base import UPRIGHT

    env = world.env
    p = env.cup.get_pose().p
    teleport(env.pen, [float(p[0]), float(p[1]), float(p[2] + 0.035)], UPRIGHT)


def pull_tray_retrieve(world):
    env = world.env
    teleport(env.object, _above(env.plate, 0.02))


def turntable_pick(world):
    env = world.env
    teleport(env.items[env.target], _above(env.plate, 0.02))


#: tasks whose solved state is judged at once, without letting physics run (a lifted basket would fall)
NO_SETTLE = {"find_then_lift"}

SOLVE = {name: fn for name, fn in globals().items() if callable(fn) and not name.startswith("_")
         and name not in ("teleport",)}
