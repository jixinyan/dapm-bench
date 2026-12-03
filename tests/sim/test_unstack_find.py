"""unstack_find (and the cup stack of tasks/_pots.py): the stack stands nested and steady, the item fits its slot
and is covered; taking the cups above it off reveals it, lifting a lower cup takes the ones above with it, and a
tilted cup is a clue."""

import numpy as np
import pytest

from helpers import opened, teleport
from test_lidded_pots import dev_seed

pytestmark = pytest.mark.sim


def hold_up(world, cup, dz, steps=25):
    """Raise a cup ``dz`` in small steps (kinematic, a stand-in for an arm lifting it), letting physics push what
    rests on it."""
    from dapm_bench.tasks._hide import set_kinematic

    p = np.asarray(cup.get_pose().p, float)
    set_kinematic(cup, True)
    for i in range(steps):
        teleport(cup, [p[0], p[1], p[2] + dz * (i + 1) / steps])
        world.wait_until(world.status()["sim_time"] + 0.02)
    world.wait_until(world.status()["sim_time"] + 0.3)


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_stack_hides_and_unstacking_reveals(tier):
    with opened("unstack_find", dev_seed("unstack_find", tier, 0), tier) as world:
        world.start("paused", 1.0)
        world.wait_until(1.0)
        env = world.env
        st, k = env.stack, env.target_slot
        assert st.n == (3 if tier == "easy" else 4) and len(st.slots()) == st.n
        assert all(st.in_place(j) for j in range(st.n))
        assert st.cover_of(env.item) == k and st.hidden(k) and not st.revealed(k)
        order = st.reveal_info(k)["cups"]
        assert [c["cup"] for c in order] == list(range(st.n - 1, k - 1, -1))
        for c in order:                       # take them off, top first, and set them aside
            cup = st.cups[c["cup"]]
            hold_up(world, cup, 0.15)
            p = np.asarray(cup.get_pose().p, float)
            teleport(cup, [p[0] + 0.3, p[1] - 0.25, p[2]])
        assert st.revealed(k) and st.cover_of(env.item) is None


def test_lifting_a_lower_cup_takes_the_upper_ones():
    with opened("unstack_find", dev_seed("unstack_find", "easy", 1), "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        st = env.stack
        top0 = st.top(st.n - 1)[2]
        hold_up(world, st.cups[0], 0.10)
        assert st.top(st.n - 1)[2] > top0 + 0.05       # the cups above rode up on it
        assert not st.hidden(0)


def test_tilted_cup_is_a_clue():
    from dapm_bench.tasks.base import quat_mul

    with opened("unstack_find", dev_seed("unstack_find", "easy", 2), "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        assert env.passive_ok({}, {}) == (True, "ok")
        top = env.stack.cups[-1]
        q = quat_mul([float(np.cos(0.05)), float(np.sin(0.05)), 0.0, 0.0], list(top.get_pose().q))
        teleport(top, list(top.get_pose().p), q)
        assert env.passive_ok({}, {})[1] == f"clue:cup_{env.stack.n - 1}_tilted"
