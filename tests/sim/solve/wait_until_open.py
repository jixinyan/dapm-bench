"""Test solution of wait_until_open: the item stood on the plate (teleported; the door need not be open)."""


def solve(world):
    from helpers import teleport

    env = world.env
    p = env.plate.get_pose().p
    teleport(env.item, [float(p[0]), float(p[1]), float(p[2] + 0.06)])


SETTLE_S = 1.0
