"""Test solution of which_cup_full: the full cup onto the coaster, and its item dropped back into it from just above
its rim (an item teleported where it rests inside the cup was thrown out of it)."""

from helpers import teleport

SETTLE_S = 1.0


def solve(world):
    env = world.env
    cup, c = env.cups[env.full], env.coaster.get_pose().p
    target = [float(c[0]), float(c[1]), float(env.box(env.coaster)["max"][2]) + 0.004]
    teleport(cup, target)
    top = env.box(cup)["max"][2]
    for item, k in zip(env.items, env.item_cup):
        if k == env.full:
            teleport(item, [target[0], target[1], top + 0.03])
