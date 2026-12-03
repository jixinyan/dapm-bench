"""Test solution of close_with_item: the drawer shut, the marker teleported into it lying along a diagonal."""

SETTLE_S = 0.8


def solve(world):
    import numpy as np

    from helpers import teleport

    env = world.env
    cab, d = env.cabinets[0], env.place[1]
    cab.set_travel(d, 0.0)
    box = cab.inside_box(d)
    centre = np.array([box["center"][0], box["center"][1], box["min"][2] + env.item_radius() + 0.003])
    teleport(env.item, env.item_origin_for(centre, env.item_quat(45.0)), env.item_quat(45.0))
