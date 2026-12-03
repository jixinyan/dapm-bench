"""Test solution of drawer_roll_retrieve: the named round item teleported onto the plate."""

#: a round item rolls a little on the plate's dish before it rests
SETTLE_S = 1.0


def solve(world):
    from dapm_bench.tasks._cabinet import settle_on

    env = world.env
    p = env.xyz(env.plate)
    settle_on(env, env.item, p[:2], env.box(env.plate)["min"][2] + 0.012)
