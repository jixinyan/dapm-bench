"""close_with_item: not done at the start; a drawer pushed shut onto the marker lying across it is not done (the
drawer stops short of its closed limit); the marker slides once when first let go over the drawer; the instruction
does not depend on the hidden slide."""

import pytest

from helpers import opened

pytestmark = pytest.mark.sim


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_goal_false_at_start(tier):
    with opened("close_with_item", 0, tier) as world:
        world.start("paused", 1.0)
        env = world.env
        cab, d = env.cabinets[0], env.place[1]
        assert not cab.is_closed(d) and cab.open_fraction(d) > 0.95      # the drawer starts open, empty
        assert env.where(env.item) is None                               # the marker lies on the table
        world.wait_until(1.0)
        assert env.check_success() is False


def _lay(env, centre, quat):
    from helpers import teleport

    teleport(env.item, env.item_origin_for(centre, quat), quat)


def _shut(world, cab, d):
    """Drive the drawer shut through its damper (as a push would), then let it be."""
    cab.drive(d, -0.15)
    world.wait_until(world.status()["sim_time"] + 2.5)
    cab.drive(d, 0.0)
    world.wait_until(world.status()["sim_time"] + 0.6)


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_wrong_outcome_fails(tier):
    """The marker leaning from the drawer's floor over its back wall (as one let go hanging from the hand falls over
    its lower end), the drawer driven shut: it jams on the marker against the cabinet short of its closed limit, and
    the task is not done."""
    import numpy as np

    from dapm_bench.tasks.base import quat_mul

    with opened("close_with_item", 1, tier) as world:
        world.start("paused", 1.0)
        env = world.env
        cab, d = env.cabinets[0], env.place[1]
        box = cab.inside_box(d)
        r, (_, _, length) = env.item_radius(), env.item_line()
        tilt = np.radians(35.0)
        u, n = np.array([0.0, np.cos(tilt), np.sin(tilt)]), np.array([0.0, -np.sin(tilt), np.cos(tilt)])
        foot = np.array([box["center"][0], box["max"][1] - 0.10, box["min"][2] + 0.002])   # 10 cm before the back
        centre = foot + u * length / 2 + n * (r + 0.002)
        quat = quat_mul([float(np.cos(tilt / 2)), float(np.sin(tilt / 2)), 0.0, 0.0], env.item_quat(90.0))
        _lay(env, centre, quat)
        world.wait_until(world.status()["sim_time"] + 1.0)
        assert env.where(env.item) == tuple(env.place) and not env.item_inside()   # in the drawer, sticking out
        _shut(world, cab, d)
        assert not cab.is_closed(d)
        assert env.check_success() is False


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_marker_resting_on_the_walls_is_not_inside(tier):
    """The marker laid over the drawer along the pull (longer than the drawer is deep, it rests on the walls above the
    floor), the drawer driven shut: not done, whether or not the drawer above lets it pass."""
    import numpy as np

    with opened("close_with_item", 1, tier) as world:
        world.start("paused", 1.0)
        env = world.env
        cab, d = env.cabinets[0], env.place[1]
        box = cab.inside_box(d)
        centre = np.array([box["center"][0], box["center"][1], box["max"][2] + env.item_radius() + 0.01])
        _lay(env, centre, env.item_quat(90.0))
        world.wait_until(world.status()["sim_time"] + 1.0)
        assert env.where(env.item) == tuple(env.place) and not env.item_inside()
        _shut(world, cab, d)
        assert env.check_success() is False


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_right_outcome_succeeds(tier):
    """The marker lying along a diagonal in the middle of the drawer (the only way it lies flat there), the drawer
    driven shut: done."""
    import numpy as np

    with opened("close_with_item", 0, tier) as world:
        world.start("paused", 1.0)
        env = world.env
        cab, d = env.cabinets[0], env.place[1]
        box = cab.inside_box(d)
        centre = np.array([box["center"][0], box["center"][1], box["min"][2] + env.item_radius() + 0.003])
        _lay(env, centre, env.item_quat(45.0))
        world.wait_until(world.status()["sim_time"] + 0.6)
        assert env.item_inside()
        _shut(world, cab, d)
        world.wait_until(world.status()["sim_time"] + 0.3)
        assert cab.is_closed(d) and env.check_success() is True


def test_the_marker_lies_flat_in_the_drawer_only_along_a_diagonal():
    """It is longer than the drawer is deep and wide; along a diagonal it fits with room to spare."""
    import numpy as np

    with opened("close_with_item", 3, "easy") as world:
        env = world.env
        cab, d = env.cabinets[0], env.place[1]
        box = cab.inside_box(d)
        inside = np.subtract(box["max"][:2], box["min"][:2])
        _, _, length = env.item_line()
        assert length > max(inside) + 0.003
        assert (length + 2 * env.item_radius()) / np.sqrt(2.0) < min(inside) - 0.01


def test_instruction_independent_of_hidden_value():
    """The slide (turn and move, each either way) is drawn per episode; the instruction is one sentence for all."""
    texts, turns, shifts = set(), set(), set()
    for tier in ("easy", "hard"):
        for seed in range(8):
            try:
                with opened("close_with_item", seed, tier) as world:
                    turns.add(round(world.env.slide_turn_deg, 1))
                    shifts.add(round(world.env.slide_shift_m, 3))
                    texts.add(world.instruction)
            except Exception as exc:  # noqa: BLE001 - RoboTwin rejects seeds whose scene does not settle
                if "unstable" not in type(exc).__name__.lower():
                    raise
    assert len(turns) >= 4 and any(t > 0 for t in turns) and any(t < 0 for t in turns)
    assert any(m > 0 for m in shifts) and any(m < 0 for m in shifts)
    assert texts == {"Put the marker in the open drawer and close the drawer."}


def _heading(axis):
    import numpy as np

    return float(np.degrees(np.arctan2(axis[1], axis[0])))


def _let_go(world, env):
    """Pretend a gripper pinched the marker for a few reads, then let it go; step until the task has decided."""
    env.pinched = lambda: True
    world.wait_until(world.status()["sim_time"] + 0.1)
    env.pinched = lambda: False
    world.wait_until(world.status()["sim_time"] + 0.6)


def test_the_marker_slides_once_when_let_go_over_the_drawer():
    """Let go lying along the diagonal in the drawer, the marker slides (turned by the episode's turn, moved along its
    length) onto the walls, sticking up; let go there again, it stays."""
    import numpy as np

    with opened("close_with_item", 0, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        cab, d = env.cabinets[0], env.place[1]
        box = cab.inside_box(d)
        centre = np.array([box["center"][0], box["center"][1], box["min"][2] + env.item_radius() + 0.003])
        _lay(env, centre, env.item_quat(45.0))
        world.wait_until(world.status()["sim_time"] + 0.5)
        assert env.item_inside() and env.slid_at is None
        c0, a0, _ = env.item_line()
        slid, slide = [], env.slide
        env.slide = lambda: (slide(), slid.append(env.item_line()))
        _let_go(world, env)
        assert env.slid_at is not None and len(slid) == 1               # the fingers are far: it slid at once
        c1, a1, _ = slid[0]                                              # straight after the slide, before it falls
        turned = (_heading(a1) - _heading(a0) + 90.0) % 180.0 - 90.0
        assert abs(turned - env.slide_turn_deg) < 1.0
        assert abs(np.linalg.norm((c1 - c0)[:2]) - abs(env.slide_shift_m)) < 0.002
        world.wait_until(world.status()["sim_time"] + 1.0)
        assert not env.item_inside()                                     # across the walls, sticking up
        assert float(env.world_vertices(env.item)[:, 2].max()) > box["max"][2] + 0.005
        _lay(env, centre, env.item_quat(45.0))                           # taken again and laid in again
        world.wait_until(world.status()["sim_time"] + 0.5)
        _let_go(world, env)
        world.wait_until(world.status()["sim_time"] + 0.5)
        assert env.item_inside()                                         # no second slide
        _shut(world, cab, d)
        assert env.check_success() is True


def test_letting_go_on_the_table_does_not_use_up_the_slide():
    with opened("close_with_item", 0, "easy") as world:
        world.start("paused", 1.0)
        env = world.env
        world.wait_until(0.5)
        _let_go(world, env)
        assert env.slid_at is None and env._released_at is None
