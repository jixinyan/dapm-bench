"""turntable_shells: the cups and the item ride the turntable together (level, the item still covered), the arms
start clear (grippers open), and an item beside the plate does not count."""

import numpy as np
import pytest

from helpers import opened

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_cups_ride_with_the_item(tier):
    with opened("turntable_shells", 0, tier) as world:
        world.start("paused", 1.0)
        env = world.env
        tt, k = env.turntable, env.target_cup
        t0 = world.status()["sim_time"]
        az0 = [tt.azimuth(env.cups.axis_xy(j)) for j in range(3)]
        world.wait_until(t0 + 10.0)
        turned = np.degrees(tt.omega) * (tt.running(world.status()["sim_time"]) - tt.running(t0))
        for j in range(3):
            d = (np.degrees(tt.azimuth(env.cups.axis_xy(j)) - az0[j]) - turned + 180) % 360 - 180
            assert abs(d) < 3.0, (j, d)
            assert env.cups.resting(j)
        assert env.cups.cover_of(env.item) == k
        assert env.grippers_open()


def test_it_stops_and_goes():
    with opened("turntable_shells", 2, "hard") as world:
        world.start("paused", 1.0)
        tt = world.env.turntable
        assert tt.pauses and tt.pauses[0][0] < 10.0
        a, b = tt.pauses[0]
        assert tt.speed((a + b) / 2) == 0.0 and tt.speed(b + tt.ramp + 0.1) == 1.0
        assert abs(tt.running(b) - tt.running(a)) < 1e-9
        world.wait_until((a + b) / 2)
        info = world.oracle()
        assert info["deg_per_s_now"] == 0.0 and info["steady_until"] == b


def test_item_beside_the_plate_does_not_count():
    from dapm_bench.tasks._hide import settle_at

    with opened("turntable_shells", 1, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        p = env.xyz(env.plate)
        settle_at(env, env.item, (p[0] - 0.14, p[1] - 0.05), env.box(env.plate)["min"][2] + 0.002)
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.check_success() is False
