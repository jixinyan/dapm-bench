"""Test solution of behind_occluders: the item onto the plate (its book left where it is)."""

from helpers import teleport


def solve(world):
    env = world.env
    p = env.plate.get_pose().p
    teleport(env.item, [float(p[0]), float(p[1]), float(p[2]) + 0.03])
