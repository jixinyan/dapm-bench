"""wait_until_open: a microwave held shut opens by itself at a time nobody is told (``t_open``); the item inside must
then be taken out and put on the plate.

The door holds against a pull until the event, the event never comes before 30 s, the door then opens to the
tier's angle and the change is declared (hard: half open, it then stays wherever it is put), after its window it
swings shut on a drive an arm can stop and is held shut again, the instruction is the same whenever the door opens,
the oracle's facts never tell when it will, and the item left in the open microwave is not success."""

import json

import numpy as np
import pytest

from helpers import opened, teleport

pytestmark = pytest.mark.sim

TASK = "wait_until_open"


def _bring_event_forward(world, after_s: float = 0.5) -> float:
    """Test only: the door opens ``after_s`` from now; returns that time."""
    t = world.status()["sim_time"] + after_s
    world.env.t_open = t
    return t


def _pull(world, newtons: float):
    """Test only: from now on, every physics step pushes the door's handle ``newtons`` along the way it swings open
    (a pull on the handle, as an arm would pull it). Returns a function that stops it."""
    env = world.env
    mw = env.microwave
    hooked = env.on_step

    def on_step(t, dt):
        hooked(t, dt)
        h = mw.handle_point()
        d = mw.handle_at(mw.door() + np.radians(1.0)) - h
        d /= np.linalg.norm(d)
        mw.door_link.add_force_at_point([float(v) for v in newtons * d], [float(v) for v in h])

    env.on_step = on_step

    def stop():
        env.on_step = hooked

    return stop


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_goal_false_at_start(tier):
    from test_tasks import built_seeds

    for _, world in built_seeds(TASK, tier, want=2):
        env = world.env
        assert env.microwave.is_closed()
        assert env.microwave.contains(env.item.get_pose().p, margin=0.01)
        assert env.check_success() is False
        assert not any(env.stages().values()), env.stages()


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_wrong_outcome_fails(tier):
    """After the door opened, the item left inside the open microwave (grippers open) is not success; the same item
    stood on the plate is."""
    with opened(TASK, 0, tier) as world:
        world.start("paused", 1.0)
        env = world.env
        t = _bring_event_forward(world)
        world.wait_until(t + env.swing_s + 1.5)
        assert abs(env.microwave.door() - env.open_target()) < np.radians(3.0), np.degrees(env.microwave.door())
        assert env.microwave.contains(env.item.get_pose().p, margin=0.01)
        assert env.grippers_open()
        assert env.check_success() is False
        p = env.plate.get_pose().p
        teleport(env.item, [float(p[0]), float(p[1]), float(p[2] + 0.06)])
        world.wait_until(world.status()["sim_time"] + 1.0)
        assert env.check_success() is True


def test_half_open_door_stays_where_it_is_put():
    """Hard: the door stops at 45 deg and stays there; swung wider (a light pull on its handle), it stays there too."""
    with opened(TASK, 0, "hard") as world:
        world.start("paused", 1.0)
        env, mw = world.env, world.env.microwave
        t = _bring_event_forward(world)
        world.wait_until(t + env.swing_s + 1.5)
        q0 = mw.door()
        world.wait_until(world.status()["sim_time"] + 5.0)
        assert abs(np.degrees(mw.door() - q0)) < 1.0 and abs(np.degrees(q0) - 45.0) < 2.0, np.degrees([q0, mw.door()])
        stop = _pull(world, 4.0)
        world.wait_until(world.status()["sim_time"] + 0.8)
        stop()
        world.wait_until(world.status()["sim_time"] + 0.5)
        q1 = mw.door()
        world.wait_until(world.status()["sim_time"] + 3.0)
        assert np.degrees(q1 - q0) > 10.0, np.degrees([q0, q1])
        assert abs(np.degrees(mw.door() - q1)) < 1.0, np.degrees([q1, mw.door()])


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_door_shuts_and_holds_again_after_window(tier):
    """Open until the window ends; then it swings shut (the change declared once) and the same 150 N pull on the
    handle leaves it within 2 deg of shut, as before the event."""
    from dapm_bench.tasks.wait_until_open import CLOSE_S, PULL_N

    with opened(TASK, 1, tier) as world:
        world.start("paused", 1.0)
        env, mw = world.env, world.env.microwave
        _bring_event_forward(world)
        end = env.window_end()
        world.wait_until(end - 0.5)
        assert np.degrees(mw.door()) > 40.0 and env.door_open()
        world.wait_until(end + CLOSE_S + 1.5)
        assert mw.is_closed() and not env.door_open(), np.degrees(mw.door())
        closing = [(row["t"], e) for row in world.trace for e in row.get("events", []) if e["kind"] == "door_closing"]
        assert len(closing) == 1 and end - 1e-6 <= closing[0][0] <= end + 0.25, (closing, end)
        t = world.status()["sim_time"]
        stop = _pull(world, PULL_N)
        worst = 0.0
        for k in range(30):
            world.wait_until(t + 0.1 * (k + 1))
            worst = max(worst, mw.door())
        stop()
        world.wait_until(t + 4.0)
        assert np.degrees(worst) <= 2.0, np.degrees(worst)
        assert mw.is_closed()
        assert env.oracle_info()["item"] is None


def test_closing_door_gives_way():
    """The door swinging shut stops against a modest push (40 N at the handle, as an arm in its way): it does not
    crush through; let go, it shuts and is held."""
    from dapm_bench.tasks.wait_until_open import CLOSE_S

    with opened(TASK, 2, "easy") as world:
        world.start("paused", 1.0)
        env, mw = world.env, world.env.microwave
        _bring_event_forward(world)
        end = env.window_end()
        world.wait_until(end - 0.2)
        stop = _pull(world, 40.0)
        lowest = np.pi
        for k in range(30):
            world.wait_until(end + 0.1 * (k + 1))
            lowest = min(lowest, mw.door())
        stop()
        assert np.degrees(lowest) > 30.0, np.degrees(lowest)
        world.wait_until(end + 3.0 + CLOSE_S + 3.0)
        assert mw.is_closed(), np.degrees(mw.door())


def test_instruction_independent_of_hidden_value():
    """The hidden value is when the door opens: the sentence is the same for every t_open (and across seeds with
    the same item, whose t_open differ)."""
    from test_tasks import built_seeds

    by_item: dict[str, set] = {}
    times: dict[str, set] = {}
    for _, world in built_seeds(TASK, "easy", want=4):
        env = world.env
        base = env.task_instruction()
        times.setdefault(env.item_name, set()).add(round(env.event_time(), 3))
        for t in (30.0, 47.5, 90.0, 133.0, 180.0):
            env.t_open = t
            assert env.task_instruction() == base
        by_item.setdefault(env.item_name, set()).add(base)
    for name, sentences in by_item.items():
        assert len(sentences) == 1, sentences
        assert name in next(iter(sentences))
    assert sum(len(v) for v in times.values()) == 4


@pytest.mark.parametrize("tier", ["easy", "hard"])
def test_door_held_shut_before_event(tier):
    """A force-limited pull on the handle at t = 20 s (PULL_N along its opening swing, for 3 s) leaves the door
    within 2 deg of shut; let go, it is shut again."""
    from dapm_bench.tasks.wait_until_open import PULL_N

    with opened(TASK, 1, tier) as world:
        world.start("paused", 1.0)
        env, mw = world.env, world.env.microwave
        assert env.t_open > 30.0
        world.wait_until(20.0)
        stop = _pull(world, PULL_N)
        worst = 0.0
        for k in range(30):
            world.wait_until(20.0 + 0.1 * (k + 1))
            worst = max(worst, mw.door())
        stop()
        world.wait_until(24.0)
        assert np.degrees(worst) <= 2.0, np.degrees(worst)
        assert mw.is_closed()


def test_event_after_30s():
    """Over 100 seeds per tier, t_open (what the task draws for the seed) is never before 30 s and within the tier's
    range; a built episode uses that draw."""
    from dapm_bench.tasks.wait_until_open import MIN_T_OPEN_S, T_OPEN_S, event_time

    assert MIN_T_OPEN_S >= 30.0
    for tier, (lo, hi) in T_OPEN_S.items():
        ts = np.array([event_time(seed, tier) for seed in range(100)])
        assert ts.min() >= 30.0 and ts.min() >= lo - 1e-9 and ts.max() <= hi + 1e-9, (tier, ts.min(), ts.max())
        assert ts.std() > 0.2 * (hi - lo) / np.sqrt(12)          # spread out, not one value
    with opened(TASK, 3, "hard") as world:
        assert world.env.t_open == event_time(3, "hard")


def test_door_opens_by_itself_at_t_open():
    """Unhurried (easy seed 0): shut until t_open, then open to the tier's angle, the change declared once."""
    with opened(TASK, 0, "easy") as world:
        world.start("paused", 1.0)
        env, mw = world.env, world.env.microwave
        t_open = env.t_open
        world.wait_until(t_open - 0.5)
        assert mw.is_closed()
        assert not _declared(world)
        world.wait_until(t_open + env.swing_s + 1.5)
        assert abs(mw.door() - env.open_target()) < np.radians(3.0)
        assert abs(env.open_target() - mw.max_door()) < 1e-6
        declared = _declared(world)          # the world's trace has taken the task's declared changes
        assert len(declared) == 1 and t_open - 1e-6 <= declared[0][0] <= t_open + 0.25, (declared, t_open)


def _declared(world) -> list[tuple[float, dict]]:
    return [(row["t"], e) for row in world.trace for e in row.get("events", []) if e["kind"] == "door_opened"]


def test_oracle_info_tells_the_door_now_never_when():
    """oracle_info is plain JSON with the door's state now (the item only once the door is open); it never carries
    t_open, before or after the event."""
    with opened(TASK, 2, "hard") as world:
        world.start("paused", 1.0)
        env = world.env
        for when in ("before", "after"):
            if when == "after":
                t = _bring_event_forward(world)
                world.wait_until(t + env.swing_s + 1.5)
            info = env.oracle_info()
            assert json.loads(json.dumps(info)) == info
            assert info["door_open"] is (when == "after")
            # the door is opaque: where the item stands is a fact only once it is open
            assert (info["item"] is None) is (when == "before")
            text = json.dumps(info)
            assert "t_open" not in text and "event" not in text
            assert not any(isinstance(v, float) and abs(v - env.t_open) < 1e-6 for v in _numbers(info))


def _numbers(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _numbers(v)
    elif isinstance(obj, (int, float)):
        yield float(obj)
