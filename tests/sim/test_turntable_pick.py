"""turntable_pick: the turntable follows its stop-go schedule, the target rides along, oracle_info is plain JSON and
tells only the rate now, and the target goes behind the screen once a turn."""

import json

import numpy as np
import pytest

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_target_rides_the_turntable_on_its_schedule(tier):
    """The disc turns stop and go (its rate changes every few seconds, within the tier's top rate) and what stands
    on it rides along; oracle_info tells only the rate now."""
    from test_tasks import built_seeds

    from dapm_bench.tasks.turntable_pick import DEG_PER_S

    for _, world in built_seeds("turntable_pick", tier, want=1):
        env = world.env
        info = world.oracle()
        assert json.loads(json.dumps(info)) == info
        rates = {round(w, 6) for _, w in env.turntable.schedule}
        assert len(rates) >= 3 and max(abs(np.degrees(w)) for w in rates) <= DEG_PER_S[tier] + 1e-3
        assert abs(info["deg_per_s"]) <= DEG_PER_S[tier] + 1e-3
        t0 = world.status()["sim_time"]
        a0 = env.azimuth_deg(env.target)
        world.wait_until(t0 + 12.0)
        t1 = world.status()["sim_time"]
        a1 = env.azimuth_deg(env.target)
        turned = (a1 - a0 + 180) % 360 - 180
        want = np.degrees(env.turntable.angle(t1) - env.turntable.angle(t0))
        assert abs(((turned - want) + 180) % 360 - 180) <= 4.0, (turned, want)
        # the disc is where its schedule says
        q = np.asarray(env.turntable.actor.actor.get_pose().q, float)
        want_q = np.asarray(env.turntable.pose_at(t1).q, float)
        assert min(np.abs(q - want_q).max(), np.abs(q + want_q).max()) < 0.02


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_target_goes_behind_the_screen_every_turn(tier):
    """On every dev seed the named object is out of the head camera's sight for part of each turn (fewer than
    MAX_VISIBLE_PX pixels) and in plain view for another part: tracking it is the task."""
    import json
    from pathlib import Path

    from dapm_bench.tasks.base import MAX_VISIBLE_PX
    from dapm_bench.validate.visibility import visible_pixels
    from helpers import opened

    seeds = json.loads((Path(__file__).resolve().parents[2] / "dapm_bench" / "seeds" /
                        "turntable_pick.json").read_text())[tier]["dev"]
    for seed in seeds:
        with opened("turntable_pick", seed, tier) as world:
            world.start("paused", 1.0)
            env = world.env
            # sample once every 15 degrees the disc turns, over its first full turn (or 400 s)
            tt, px, mark = env.turntable, [], 0.0
            for t in np.arange(0.0, 400.0, 0.5):
                turned = abs(np.degrees(tt.angle(t) - tt.angle(0.0)))
                if turned >= mark:
                    world.wait_until(float(t))
                    px.append(visible_pixels(world, ["head"], env.key_entity_ids())["head"])
                    mark += 15.0
                if turned >= 360.0:
                    break
            assert min(px) < MAX_VISIBLE_PX and max(px) > 10 * MAX_VISIBLE_PX, (seed, px)
