"""Test solution of shell_game: let the shuffle run to its end (nothing can be moved before), then teleport the
item onto the plate."""

SETTLE_S = 0.6


def solve(world):
    from dapm_bench.tasks._hide import settle_at

    env = world.env
    world.wait_until(env.shuffle_end + 1.0)
    assert env.freed
    p = env.xyz(env.plate)
    settle_at(env, env.item, p[:2], env.box(env.plate)["min"][2] + 0.012)
