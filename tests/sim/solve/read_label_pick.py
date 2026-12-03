"""Test solution of read_label_pick: the described can onto the plate."""

from helpers import teleport


def solve(world):
    env = world.env
    p = env.plate.get_pose().p
    teleport(env.cans[env.target], [float(p[0]), float(p[1]), float(p[2]) + 0.02])
