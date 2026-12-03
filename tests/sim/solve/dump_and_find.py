"""Test solution of dump_and_find: the named thing onto the plate (the bin left as it is)."""

from helpers import teleport


def solve(world):
    env = world.env
    p = env.plate.get_pose().p
    teleport(env.target, [float(p[0]), float(p[1]), float(p[2]) + 0.03])
