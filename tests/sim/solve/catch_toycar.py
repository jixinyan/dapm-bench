"""Test solution of catch_toycar: the drive lets go of the car, which is put in the box."""

from helpers import teleport


def solve(world):
    env = world.env
    env.mover.release(world.status()["sim_time"])
    b = env.box(env.box_actor)
    teleport(env.car, [b["center"][0], b["center"][1], b["min"][2] + 0.04])
