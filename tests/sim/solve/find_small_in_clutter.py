"""Test solution of find_small_in_clutter: the described item onto the plate."""

from helpers import teleport


def solve(world):
    env = world.env
    p = env.plate.get_pose().p
    teleport(env.item, [float(p[0]), float(p[1]), float(p[2]) + 0.03])
