"""Test solution of fewest_in_drawers: the loose block teleported, standing, onto the free floor of the drawer with
the fewest blocks (the drawer stays closed)."""


def solve(world):
    from dapm_bench.tasks._cabinet import settle_on

    env = world.env
    x, y, floor = env.free_spot(env.fewest)
    settle_on(env, env.loose, (x, y), floor + 0.002)
