import math
import time

import numpy as np
import pytest

from helpers import joints, opened

pytestmark = pytest.mark.sim


def test_arm_reaches_target_realtime():
    with opened() as world:
        world.start("realtime", 1.0)
        wall0 = time.monotonic()
        goal = joints(world, "left") + np.array([0.3, 0, 0, 0, 0, 0])
        t_done = world.command("left", goal, 1.0)
        world.wait_until(t_done + 0.3)
        assert np.max(np.abs(joints(world, "left") - goal)) < 0.03
        wall = time.monotonic() - wall0
        sim = world.status()["sim_time"]
        assert abs(sim - wall) / wall < 0.15


def test_render_freezes_world():
    with opened() as world:
        world.start("realtime", 1.0)
        world.command("left", joints(world, "left") + 0.3, 1.0)
        s0 = world.status()["sim_time"]
        t0 = time.monotonic()
        world.observe(["head", "left_wrist", "right_wrist"], robot_mask=True, depth=True, charge=False)
        rendered = time.monotonic() - t0
        s1 = world.status()["sim_time"]
        assert rendered > 0.05
        assert s1 - s0 < 0.25 * rendered


def test_an_agents_render_costs_the_world_at_most_its_charge():
    """Three cameras: the world may run on 0.3 s for the render (RENDER_CHARGE_S each), not the whole render."""
    from dapm_bench.sim.world import RENDER_CHARGE_S

    with opened() as world:
        world.start("realtime", 1.0)
        time.sleep(0.5)
        s0, f0 = world.status()["sim_time"], world.clock.frozen_s
        t0 = time.monotonic()
        world.observe(["head", "left_wrist", "right_wrist"], robot_mask=True, depth=True)
        rendered = time.monotonic() - t0
        time.sleep(0.3)                       # the physics catches up
        moved = world.status()["sim_time"] - s0
        frozen = world.clock.frozen_s - f0
        assert abs(frozen - max(0.0, rendered - 3 * RENDER_CHARGE_S)) < 0.05
        assert moved < min(rendered, 3 * RENDER_CHARGE_S) + 0.3 + 0.1


def test_step_follows_sim_time():
    with opened() as world:
        world.start("realtime", 1.0)
        time.sleep(1.0)
        st = world.status()
        assert st["step"] == math.floor(st["sim_time"] / 0.2 + 1e-9) and st["step"] >= 4


def test_paused_mode_only_moves_on_wait():
    with opened() as world:
        world.start("paused", 1.0)
        time.sleep(0.5)
        assert world.status()["sim_time"] == 0.0
        world.wait_until(0.4)
        assert world.status()["sim_time"] >= 0.4 - 1e-9


def test_time_limit_sets_over():
    with opened() as world:
        world.time_limit_s = 1.0
        world.start("realtime", 1.0)
        world.wait_until(5.0)  # returns once the episode is over
        st = world.status()
        assert st["over"] is True and st["success"] is False and st["sim_time"] < 1.5


def test_success_requires_hold():
    with opened() as world:
        world.start("paused", 1.0)
        world.env.check_success = lambda: world.clock.sim_time >= 1.0  # the scene "succeeds" from t = 1.0
        world.wait_until(1.3)
        assert world.status()["success"] is False
        world.wait_until(1.6)
        st, res = world.status(), world.result()
        assert st["success"] is True and st["over"] is True and abs(res["success_time_s"] - 1.0) < 0.11


def test_success_must_hold_continuously():
    with opened() as world:
        world.start("paused", 1.0)
        world.env.check_success = lambda: 1.0 <= world.clock.sim_time < 1.3 or world.clock.sim_time >= 2.0
        world.wait_until(1.9)
        assert world.status()["success"] is False
        world.wait_until(2.6)
        assert world.status()["success"] is True and abs(world.result()["success_time_s"] - 2.0) < 0.11


def test_lag_flag_when_rtf_too_high():
    with opened() as world:
        world.start("realtime", 50.0)
        time.sleep(2.0)
        assert world.status()["lagged"] is True
        assert world.result()["max_lag_s"] > 0.5


def test_a_physics_error_ends_the_episode_with_the_reason():
    """An exception in the physics thread must not leave a world that silently stands still."""
    import time

    with opened() as world:
        def boom(t, dt):
            raise RuntimeError("scripted motion failed")

        world.env.on_step = boom
        world.start("realtime", 1.0)
        deadline = time.monotonic() + 5
        while not world.over and time.monotonic() < deadline:
            time.sleep(0.05)
        assert world.over
        assert "scripted motion failed" in world.status()["error"]
        assert "scripted motion failed" in world.result()["error"]
        assert world.result()["frozen_s"] >= 0.0


def test_pictures_record_what_they_show_of_the_key_information():
    """find_in_bins: the target is hidden at the start; teleported onto the plate, the head camera shows it."""
    from dapm_bench.tasks.base import MAX_VISIBLE_PX
    from helpers import teleport

    with opened("find_in_bins", 0, "easy") as world:
        world.start("paused", 1.0)
        key = world.observe(["head", "left_wrist"], robot_mask=False, depth=False)["_key"]
        assert key["applies"] is True and set(key["px"]) == {"head", "left_wrist"}
        assert max(key["px"].values()) < MAX_VISIBLE_PX
        p = world.env.plate.get_pose().p
        teleport(world.env.target, [float(p[0]), float(p[1]), float(p[2]) + 0.04])
        world.wait_until(world.status()["sim_time"] + 0.4)
        assert world.observe(["head"], robot_mask=False, depth=False)["_key"]["px"]["head"] >= MAX_VISIBLE_PX


def test_the_trace_follows_the_grasp_points_every_fifth_of_a_second():
    from helpers import teleport  # noqa: F401  (same helpers as the other tests)

    with opened("find_in_bins", 0, "easy") as world:
        world.start("paused", 1.0)
        world.wait_until(1.0)
        rows = world.trace
        assert 4 <= len(rows) <= 6 and all("error" not in r for r in rows), rows[:2]
        assert abs(rows[1]["t"] - rows[0]["t"] - 0.2) < 1e-6
        left, right = rows[-1]["ee"]["left"], rows[-1]["ee"]["right"]
        assert left[0] < 0 < right[0] and 0.8 < left[2] < 1.2      # each grasp point on its side, above the table
        assert set(rows[-1]["grip"]) == {"left", "right"}
