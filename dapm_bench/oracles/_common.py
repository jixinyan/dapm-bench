# Shared cells of every oracle (feasibility solver). experiments/compare.py (method "oracle") runs these first,
# then dapm_bench/oracles/<task>.py. Cells run in HexaShell's sandbox: robot, np, math and the robot errors are
# given; open() reaches only the workspace, where log() writes oracle.log (the feasibility runner prints it).
# O() returns the task's oracle_info() now: true poses, for proving the task doable by real arm motion only.
# %%
import json
import time as _time

TABLE_Z = 0.741


def log(*parts):
    with open("oracle.log", "a") as f:
        f.write(" ".join(str(p) for p in parts) + "\n")


def O():
    """The task's privileged facts now (see the task's oracle_info)."""
    return robot._call("oracle", (), {})


def near_arm(x):
    """The arm on the side of world x (the left arm works at x < 0)."""
    return "left" if x < 0 else "right"


def other(arm):
    return "right" if arm == "left" else "left"


def try_goto(arm, xyz, **kw):
    """goto that logs and returns the Move, or None when it raised (unreachable, blocked, dropped)."""
    try:
        m = robot.goto(arm, [float(v) for v in xyz], **kw)
        if not m.ok:
            log("goto not ok", arm, [round(float(v), 3) for v in xyz], kw, m.notes)
        return m
    except (NotExecuted, Blocked, Dropped) as e:
        log("goto failed", arm, [round(float(v), 3) for v in xyz], kw, type(e).__name__, str(e)[:300])
        return None


def pick_top(arm, center, top_z, yaw=0.0, depth=0.015, above=0.10):
    """Grasp straight down: open above the object, go down to ``depth`` below its top, close, lift ``above``.
    Returns True when the gripper holds something."""
    x, y = float(center[0]), float(center[1])
    z = max(float(top_z) - depth, TABLE_Z + 0.012)
    if try_goto(arm, (x, y, top_z + above), pitch=90, yaw=yaw, grip="open") is None:
        return False
    if try_goto(arm, (x, y, z), pitch=90, yaw=yaw, gentle=True) is None:
        return False
    g = robot.gripper(arm, "close")
    try_goto(arm, (x, y, top_z + above), gentle=True)
    log("pick_top", arm, [round(x, 3), round(y, 3), round(z, 3)], "holding", g.holding)
    return bool(g.holding)


def place_top(arm, xyz, above=0.10, release_dz=0.03):
    """Carry what the arm holds above ``xyz`` (the surface point it goes on), lower it, let go, lift away."""
    x, y, z = (float(v) for v in xyz)
    try_goto(arm, (x, y, z + above), gentle=True)
    try_goto(arm, (x, y, z + release_dz), gentle=True)
    robot.gripper(arm, "open")
    try_goto(arm, (x, y, z + above))


def pull_level(arm, handle, dy=-0.15, yaw=90.0):
    """Grasp a handle facing the robot with the fingers level (pitch 0) and pull it ``dy`` along y."""
    x, y, z = (float(v) for v in handle)
    if try_goto(arm, (x, y - 0.08, z), pitch=0, yaw=yaw, grip="open") is None:
        return False
    if try_goto(arm, (x, y, z), pitch=0, yaw=yaw, gentle=True) is None:
        return False
    robot.gripper(arm, "close")
    m = try_goto(arm, (x, y + dy, z), path="line", gentle=True, contact=True)
    robot.gripper(arm, "open")
    try_goto(arm, (x, y + dy - 0.06, z))
    return m is not None


def lift_off(arm, knob, height=0.12, yaw=0.0):
    """Grasp a knob (a lid's) from above and lift it ``height``; keeps holding."""
    x, y, z = (float(v) for v in knob)
    if try_goto(arm, (x, y, z + 0.08), pitch=90, yaw=yaw, grip="open") is None:
        return False
    if try_goto(arm, (x, y, z), pitch=90, yaw=yaw, gentle=True) is None:
        return False
    robot.gripper(arm, "close")
    return try_goto(arm, (x, y, z + height), gentle=True, contact=True) is not None


def wait_s(seconds):
    """Let ``seconds`` of simulated time pass (by the server's clock, whatever robot.wait's step is)."""
    until = O()["t"] + float(seconds)
    while O()["t"] < until:
        robot.wait(1)


log("oracle start", O().get("t"))
