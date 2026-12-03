"""Test solution of hang_mug: the mug put with its handle round the middle of the hook (teleported); it then hangs."""

#: the mug swings on the hook before it settles
SETTLE_S = 1.5


def solve(world):
    import numpy as np
    import sapien

    from dapm_bench.tasks.base import quat_mul, quat_z
    from dapm_bench.tasks.hang_mug import MUG_Q

    env = world.env
    root, tip = env.hook()
    d = (tip - root)[:2] / np.linalg.norm((tip - root)[:2])
    h = np.array([-d[1], d[0]]) * (1.0 if env.side > 0 else -1.0)     # the handle across the hook
    q = quat_mul(quat_z(float(np.arctan2(-h[0], h[1]))), MUG_Q)
    entity = env.mug.actor
    entity.set_pose(sapien.Pose([0.0, 0.0, 1.3], q))
    target = root + (tip - root) * 0.5
    p = np.asarray(entity.get_pose().p, float) + (target - env.handle_point())
    entity.set_pose(sapien.Pose([float(v) for v in p], q))
