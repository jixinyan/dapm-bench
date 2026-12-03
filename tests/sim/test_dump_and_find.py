"""dump_and_find: the pile sits in the bin with the named thing at the bottom; a near miss does not count."""

import pytest

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_named_thing_at_the_bottom_of_the_bin(tier):
    from test_tasks import built_seeds

    for _, world in built_seeds("dump_and_find", tier, want=2):
        env = world.env
        assert 2 <= len(env.things) <= env.N_THINGS[tier]
        # all in the bin, the pile's top no higher than the tier lets it stand (easy: below the rim)
        assert all(env.in_bin(a) for a in env.things)
        bottoms = [env.box(a)["min"][2] for a in env.things]
        assert bottoms[0] <= min(bottoms) + 0.005          # on the bin's floor (a flat thing may slide down beside it)
        top = max(env.box(a)["max"][2] for a in env.things)
        assert top < env.box(env.bin)["max"][2] - env.RIM_ROOM[tier] + 0.005
        # the cards lie right on it, over all of it
        t, c = env.box(env.things[0]), env.box(env.things[1])
        assert env.target_model == "073_rubikscube" and env.things[1] is not env.target
        assert c["min"][0] <= t["min"][0] + 0.005 and c["max"][0] >= t["max"][0] - 0.005
        assert c["min"][1] <= t["min"][1] + 0.005 and c["max"][1] >= t["max"][1] - 0.005
        assert c["min"][2] > t["max"][2] - 0.01
        assert env.tilt_deg(env.bin) < 5


def test_target_beside_the_plate_is_not_success():
    from helpers import teleport
    from test_tasks import built_seeds

    for _, world in built_seeds("dump_and_find", "easy", want=1):
        env = world.env
        p = env.plate.get_pose().p
        teleport(env.target, [float(p[0]), float(p[1]) + 0.16, float(p[2]) + 0.03])
        world.wait_until(0.6)
        assert env.check_success() is False
