"""Test solution of place_in_microwave: the cup stood on the coaster inside the microwave (teleported)."""


def solve(world):
    from dapm_bench.tasks._doors import settle_on

    env = world.env
    k = env.world_vertices(env.coaster)
    c = (k.min(axis=0) + k.max(axis=0)) / 2
    settle_on(env, env.cup, (float(c[0]), float(c[1])), float(k[:, 2].max()) + 0.001)
