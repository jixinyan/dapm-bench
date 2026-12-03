"""Test solution of pair_matching: the two items of one pair teleported onto the plate; the cups stay where they
are, over the other items."""


def solve(world):
    from dapm_bench.tasks._hide import settle_at

    env = world.env
    pair = [i for i, k in enumerate(env.kind_of) if k == env.kind_of[0]]
    p = env.xyz(env.plate)
    z = env.box(env.plate)["min"][2] + 0.012
    for i, dx in zip(pair, (-0.035, 0.035)):
        settle_at(env, env.items[i], (p[0] + dx, p[1]), z)
