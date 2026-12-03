"""pen_into_cup: a marker standing beside the cup, or lying across its mouth, is not in it."""

import pytest

from helpers import opened

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_marker_across_the_mouth_is_not_in(tier):
    import numpy as np
    import sapien

    with opened("pen_into_cup", 1, tier) as world:
        world.start("paused", 1.0)
        env = world.env
        rim = env.rim()
        centre, axis, _ = env.pen_line()
        p = np.asarray(env.pen.get_pose().p, float)
        entity = env.pen.actor
        entity.set_pose(sapien.Pose([float(v) for v in p - centre + rim + [0.0, 0.0, 0.02]], list(entity.get_pose().q)))
        world.wait_until(world.status()["sim_time"] + 1.0)
        assert env.check_success() is False


def test_the_grasp_slip_waits_for_a_lift_then_turns_the_marker_about_the_fingers_axis():
    """GraspSlip: no turn while the marker lies on the table; held clear of it, the marker pivots about the fingers'
    closing axis through the grasp point by the episode's angle (the physics is not stepped here)."""
    import numpy as np

    from helpers import teleport

    with opened("pen_into_cup", 0, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        slip = env.slip
        assert 32.0 <= abs(np.degrees(slip.angle)) <= 40.0           # easy
        link = env.robot.left_gripper[0][0].get_child_link()
        centre, axis, _ = env.pen_line()
        across = np.cross(axis, [0.0, 0.0, 1.0])
        across /= np.linalg.norm(across)
        slip._pinch = lambda: (link, centre, across)            # as if two fingers held it at its middle
        for k in range(20):                                       # on the table: never starts
            slip.step(k * 0.004, 0.004)
        assert slip.started_at is None and slip.slipped_deg == 0.0
        teleport(env.pen, np.asarray(env.pen.get_pose().p, float) + [0.0, 0.0, 0.12])
        lifted, a0, _ = env.pen_line()
        slip._pinch = lambda: (link, lifted, across)
        t = 0.0
        while abs(slip.slipped_deg) < abs(np.degrees(slip.angle)) - 1e-6 and t < 2.0:
            t += 0.004
            slip.step(t, 0.004)
        assert abs(slip.slipped_deg - np.degrees(slip.angle)) < 1e-6
        c, a, _ = env.pen_line()
        assert np.linalg.norm(c - lifted) < 1e-4                  # it turned about its middle
        turned = np.degrees(np.arccos(np.clip(float(a @ a0), -1.0, 1.0)))   # (a tilt from upright folds at 90)
        assert abs(turned - abs(np.degrees(slip.angle))) < 0.5
        assert abs(float(a @ across)) < 1e-3                      # within the plane across the fingers' axis
