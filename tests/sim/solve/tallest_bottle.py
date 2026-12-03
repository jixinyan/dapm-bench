"""Test solution of tallest_bottle: the tallest bottle onto the plate, standing."""

from helpers import teleport

SETTLE_S = 1.0


def solve(world):
    env = world.env
    b = env.bottles[env.target]
    p, q = env.plate.get_pose().p, b.get_pose().p
    bottom = env.box(b)["min"][2]
    teleport(b, [float(p[0]), float(p[1]), float(q[2]) - bottom + float(p[2]) + 0.015])
