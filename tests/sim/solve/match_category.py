"""Test solution of match_category: the matching pot's lid teleported onto the table in front of the row, the loose
thing set in that pot, on what the pot already holds (set on the pot's floor it would overlap that; dropped from
the rim, it can bounce out)."""

SETTLE_S = 1.0


def put_in(env, k: int) -> None:
    """Set the loose thing in pot ``k``, resting on top of what lies in it."""
    from dapm_bench.tasks._hide import settle_at

    pot = env.pots.pots[k]
    c = pot.center()
    tops = [float(env.world_vertices(a)[:, 2].max()) for a in env.contents if env.pots.slot_of(a) == k]
    settle_at(env, env.loose, (float(c[0]), float(c[1])), max(tops + [pot.floor_z()]) + 0.003)


def solve(world):
    from dapm_bench.tasks._hide import settle_at, table_top

    env = world.env
    pot = env.pots.pots[env.target_pot]
    settle_at(env, pot.lid, env.aside[env.target_pot], table_top(env) + 0.001)
    put_in(env, env.target_pot)
