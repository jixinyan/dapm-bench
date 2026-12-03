import numpy as np

from dapm_bench.sim.arms import STEP_S, V_MAX, ArmTrack


def test_constants_match_hexashell_step():
    assert STEP_S == 0.2 and abs(V_MAX - 0.15 / 0.2) < 1e-12


def test_arm_duration_and_midpoint():
    arm = ArmTrack(np.zeros(6), 1.0)
    t_done = arm.command(np.full(6, 0.3), 1.0, t_now=0.0)
    assert abs(t_done - 0.4) < 1e-9
    assert np.allclose(arm.target(0.2)[0], 0.15)
    assert not arm.done(0.39) and arm.done(0.4)


def test_small_move_takes_one_step():
    arm = ArmTrack(np.zeros(6), 1.0)
    t_done = arm.command(np.full(6, 0.01), 1.0, t_now=5.0)
    assert abs(t_done - (5.0 + STEP_S)) < 1e-9


def test_retarget_starts_from_current_point():
    arm = ArmTrack(np.zeros(6), 1.0)
    arm.command(np.full(6, 0.3), 1.0, t_now=0.0)
    t2 = arm.command(np.zeros(6), 0.0, t_now=0.2)  # mid-way back from 0.15
    assert abs(t2 - 0.4) < 1e-9
    assert np.allclose(arm.target(0.2)[0], 0.15)
    q, grip = arm.target(10.0)
    assert np.allclose(q, 0.0) and grip == 0.0 and arm.done(10.0)


def test_target_before_command_holds_start():
    arm = ArmTrack(np.arange(6, dtype=float), 0.5)
    q, grip = arm.target(3.0)
    assert np.allclose(q, np.arange(6)) and grip == 0.5 and arm.done(3.0)


def test_command_copies_input():
    arm = ArmTrack(np.zeros(6), 1.0)
    goal = np.full(6, 0.3)
    arm.command(goal, 1.0, t_now=0.0)
    goal[:] = 9.0
    assert np.allclose(arm.target(1.0)[0], 0.3)
