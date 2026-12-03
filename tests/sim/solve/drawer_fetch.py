"""Test solution of drawer_fetch: the item teleported onto the plate, lying as it lay in its drawer."""


def solve(world):
    from dapm_bench.tasks._cabinet import settle_on

    env = world.env
    p = env.xyz(env.plate)
    settle_on(env, env.item, p[:2], env.box(env.plate)["min"][2] + 0.012)
