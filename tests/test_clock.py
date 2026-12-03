from dapm_bench.sim.clock import PacedClock


def fake_now(start=0.0):
    wall = [start]
    return wall, (lambda: wall[0])


def test_clock_paces_at_rtf():
    wall, now = fake_now()
    clock = PacedClock(rtf=0.5, now=now)
    wall[0] = 1.0
    for _ in range(125):  # 125 * 1/250 = 0.5 s of simulated time = 1.0 s of wall time at rtf 0.5
        clock.tick()
    assert abs(clock.ahead_s()) < 1e-6


def test_clock_ahead_when_wall_has_not_moved():
    wall, now = fake_now()
    clock = PacedClock(rtf=1.0, now=now)
    for _ in range(25):
        clock.tick()
    assert abs(clock.ahead_s() - 0.1) < 1e-6
    assert clock.lag_s == 0.0


def test_freeze_excluded():
    wall, now = fake_now()
    clock = PacedClock(rtf=1.0, now=now)
    with clock.freeze():
        wall[0] = 2.0
    assert abs(clock.ahead_s()) < 1e-6


def test_freeze_nested_counts_once():
    wall, now = fake_now()
    clock = PacedClock(rtf=1.0, now=now)
    with clock.freeze():
        with clock.freeze():
            wall[0] = 1.0
        wall[0] = 2.0
    assert abs(clock.ahead_s()) < 1e-6


def test_lag_reported():
    wall, now = fake_now()
    clock = PacedClock(rtf=1.0, now=now)
    wall[0] = 1.0
    assert abs(clock.lag_s - 1.0) < 1e-6
    for _ in range(250):
        clock.tick()
    assert abs(clock.lag_s) < 1e-6


def test_sim_time_counts_ticks():
    _, now = fake_now()
    clock = PacedClock(rtf=1.0, dt=0.01, now=now)
    for _ in range(7):
        clock.tick()
    assert abs(clock.sim_time - 0.07) < 1e-9


def test_freeze_charge_lets_that_much_wall_time_count():
    """A render may cost the world up to charge_s (as a real camera's frame would); only the rest is frozen."""
    wall, now = fake_now()
    clock = PacedClock(rtf=1.0, now=now)
    with clock.freeze(charge_s=0.1):
        wall[0] = 0.3
    assert abs(clock.frozen_s - 0.2) < 1e-9
    assert abs(clock.target_sim_time() - 0.1) < 1e-9
    with clock.freeze(charge_s=0.1):     # quicker than the charge: nothing frozen, the world moved 0.05 s
        wall[0] = 0.35
    assert abs(clock.frozen_s - 0.2) < 1e-9


def test_freeze_charge_of_the_outermost_block_only():
    wall, now = fake_now()
    clock = PacedClock(rtf=1.0, now=now)
    with clock.freeze():
        with clock.freeze(charge_s=5.0):
            wall[0] = 1.0
    assert abs(clock.frozen_s - 1.0) < 1e-9
