"""Test solution of under_cups: the item teleported onto the plate."""


def solve(world):
    from dapm_bench.tasks._hide import settle_at

    env = world.env
    p = env.xyz(env.plate)
    settle_at(env, env.item, p[:2], env.box(env.plate)["min"][2] + 0.012)
