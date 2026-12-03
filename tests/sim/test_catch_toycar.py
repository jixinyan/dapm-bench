"""catch_toycar: the car waits hidden until START_S, then drives its route (behind the screen, into reach); the
route differs per seed; only a car released by the drive and resting in the box counts."""

import numpy as np
import pytest

pytestmark = pytest.mark.sim


def test_car_waits_then_follows_its_route():
    from dapm_bench.tasks.catch_toycar import START_S
    from test_tasks import built_seeds

    for _, world in built_seeds("catch_toycar", "easy", want=1):
        env = world.env
        p0 = np.asarray(env.car.actor.get_pose().p, float)
        world.wait_until(START_S - 2.0)
        assert np.hypot(*(np.asarray(env.car.actor.get_pose().p, float) - p0)[:2]) < 0.005
        t = START_S + 6.0
        world.wait_until(t)
        p = np.asarray(env.car.actor.get_pose().p, float)
        want = env.mover.xy_at(world.status()["sim_time"])
        assert np.hypot(p[0] - want[0], p[1] - want[1]) < 0.01
        assert np.hypot(*(p - p0)[:2]) > 0.1
        # the route goes behind the screen and into reach
        stops = [tuple(g.a) for g in env.legs if g.stop]
        assert any(env.stations.index(s) in env.hidden_ids for s in stops)
        assert any(env.stations.index(s) in env.reach_ids for s in stops)


def test_routes_differ_between_seeds():
    from test_tasks import built_seeds

    routes = []
    for _, world in built_seeds("catch_toycar", "hard", want=2):
        routes.append([(round(g.t0, 2), g.b) for g in world.env.legs[:6]])
    assert routes[0] != routes[1]


def test_car_in_the_box_still_driven_is_not_success():
    """Put in the box by a teleport while the drive still holds it: the drive pulls it back out."""
    from helpers import teleport
    from test_tasks import built_seeds

    for _, world in built_seeds("catch_toycar", "easy", want=1):
        env = world.env
        b = env.box(env.box_actor)
        teleport(env.car, [b["center"][0], b["center"][1], b["min"][2] + 0.04])
        world.wait_until(0.6)
        assert env.check_success() is False


def test_car_beside_the_box_is_not_success():
    from helpers import teleport
    from test_tasks import built_seeds

    for _, world in built_seeds("catch_toycar", "easy", want=1):
        env = world.env
        env.mover.release(0.0)
        b = env.box(env.box_actor)
        teleport(env.car, [b["center"][0], b["max"][1] + 0.06, b["min"][2] + 0.03])
        world.wait_until(0.6)
        assert env.check_success() is False
