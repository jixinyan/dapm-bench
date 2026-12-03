"""Test solution of buried_in_basket: the target teleported from the bottom of the box onto the plate."""


def solve(world):
    from dapm_bench.tasks._hide import settle_at

    env = world.env
    p = env.xyz(env.plate)
    settle_at(env, env.target, p[:2], env.box(env.plate)["min"][2] + 0.012)
