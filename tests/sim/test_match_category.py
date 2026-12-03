"""match_category: every pot holds a different kind, the loose thing is of the target pot's kind; putting it into
another pot does not count, and a lid not fully on is a clue."""

import pytest

from helpers import opened, teleport
from test_lidded_pots import dev_seed

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_kinds_differ_and_loose_matches_one(tier):
    with opened("match_category", dev_seed("match_category", tier, 0), tier) as world:
        world.start("paused", 1.0)
        env = world.env
        n = 3 if tier == "easy" else 4
        assert len(env.kinds) == len(set(env.kinds)) == n
        assert env.kind == env.kinds[env.target_pot]
        assert [env.pots.slot_of(a) for a in env.contents] == list(range(n))
        assert env.pots.slot_of(env.loose) is None
        assert env.passive_ok({}, {}) == (True, "ok")


def test_wrong_pot_does_not_count():
    from dapm_bench.tasks._hide import settle_at, table_top
    from solve.match_category import put_in

    with opened("match_category", dev_seed("match_category", "easy", 1), "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        wrong = (env.target_pot + 1) % len(env.pots.pots)
        for k in (wrong, env.target_pot):
            settle_at(env, env.pots.pots[k].lid, env.aside[k], table_top(env) + 0.001)
        for k, success in ((wrong, False), (env.target_pot, True)):
            # the pot's own thing taken out (a dropped-in thing settles beside it, which a teleport cannot do),
            # the loose thing set in its place
            c = env.pots.pots[k].center()
            teleport(env.contents[k], [float(c[0]), float(c[1]) - 0.3, float(c[2]) + 0.3])    # off the table
            put_in(env, k)
            world.wait_until(world.status()["sim_time"] + 1.0)
            assert env.pots.slot_of(env.loose) == k
            assert env.check_success() is success
