# Core primitives of the generic oracle. interpret.py runs the plan the task's area base class builds from the
# live facts (dapm_bench/core/task.py ``plan``); every op is OPS[name](args, facts). Helpers copied from the demo
# oracles are marked with their source. No fixed camera arm: a step takes the arm that reaches; a look takes the
# arm that holds nothing. Runs after _common.py; defines functions only (no O() call at load).
# %%
OPS = {}
#: pick variants by args["how"]; plugin primitive cells add theirs (prim_drawer: "from_drawer", ...)
PICKERS = {}
S = {"i": 0, "holding": None, "below": None}   # below: grasp point over the held item's bottom
#: a blind policy's settings (core/blind.py; set by the blind script's own cell): the prims follow it, never looking
BLIND = {}
#: a blind policy's belief of where the target is now, by policy name: fn(obj, facts) -> obj (the prims add theirs)
BLIND_TARGET = {}
YAWS = (90.0, 0.0, 45.0, -45.0, 135.0)
STEP_T = 0.2                     # simulated seconds of one step of the robot's budget
_CLK = {}


def ok(m):
    return m is not None and getattr(m, "ok", False)


def go_by(arm, d, **kw):
    """goto by (dx, dy, dz) from where the arm is; the Move, or None when it raised. (oracles/pull_tray_retrieve.py)"""
    try:
        return robot.goto(arm, None, by=[float(v) for v in d], **kw)
    except (NotExecuted, Blocked, Dropped) as e:
        log("go_by failed", arm, d, type(e).__name__, str(e)[:200])
        return None


def first_ok(arm, xyz, options, **kw):
    """The first (pitch, yaw) of ``options`` whose goto to xyz a dry run accepts. (oracles/pull_tray_retrieve.py)"""
    for pitch, yaw in options:
        m = try_goto(arm, xyz, pitch=pitch, yaw=yaw, dry_run=True, **kw)
        if m is not None and m.ok:
            return pitch, yaw
    return None


def first_reachable(arm, poses):
    """The first (xyz, angles) of ``poses`` the arm reaches, by dry run, or None. (oracles/act_on_state.py)"""
    for xyz, ang in poses:
        try:
            m = robot.goto(arm, [float(v) for v in xyz], dry_run=True, **ang)
        except Exception as e:  # noqa: BLE001
            log("dry run failed", arm, [round(float(v), 3) for v in xyz], ang, type(e).__name__)
            continue
        if m.reached:
            return xyz, ang
    return None


def reachable(arm, xyz, ang):
    """Whether the arm reaches the pose xyz at the angles, by whatever path (a dry run). (oracles/drawer_fetch.py)"""
    try:
        return bool(robot.goto(arm, [float(v) for v in xyz], dry_run=True, path="swing", **ang).reached)
    except Exception as e:  # noqa: BLE001
        log("dry run failed", arm, [round(float(v), 3) for v in xyz], ang, type(e).__name__)
        return False


def close_grip(arm):
    """Close the gripper; True when it holds something. The API raises Blocked ("NOT closed") when the fingertips
    rest on something, which ended whole demo oracle cells: close again (it closes anyway), and a second refusal
    is a miss, not a crash. (oracles/buried_in_basket.py)"""
    for attempt in range(2):
        try:
            return bool(robot.gripper(arm, "close").holding)
        except Exception as e:  # noqa: BLE001
            log("close refused" + (", closing again:" if attempt == 0 else ":"), arm, str(e)[:80])
    return False


def open_grip(arm):
    """Open the gripper; when the API refuses (Blocked: the fingers press on something), back up 2 cm and open
    again. True when it opened."""
    for attempt in range(2):
        try:
            robot.gripper(arm, "open")
            return True
        except Exception as e:  # noqa: BLE001
            log("open refused" + (", backing up:" if attempt == 0 else ":"), arm, str(e)[:80])
            go_by(arm, (0.0, 0.0, 0.02))
    return False


def approach(arm, xyz, yaws=YAWS, pitch=90, grip="open"):
    """Go to ``xyz`` (above something) with the first yaw of ``yaws`` the arm reaches it at and can go straight
    down 6 cm from; returns the yaw, or None. (oracles/shell_game.py)"""
    for yaw in yaws:
        m = robot.goto(arm, [float(v) for v in xyz], pitch=pitch, yaw=yaw, path="swing", dry_run=True)
        if not m.reached:
            continue
        if try_goto(arm, xyz, pitch=pitch, yaw=yaw, path="swing", grip=grip) is None:
            continue
        down = robot.goto(arm, [float(xyz[0]), float(xyz[1]), float(xyz[2]) - 0.06], pitch=pitch, yaw=yaw,
                          dry_run=True)
        if down.reached:
            return yaw
        log("approach: no straight descent at yaw", yaw, down.notes[:1])
    return None


def clock():
    """Simulated time: the facts' t; when the facts stop changing (frozen), that t plus the robot's steps since.
    (oracles/shell_game.py)"""
    t = float(O()["t"])
    step = int(robot.task.step or 0)
    if _CLK.get("t") != t:
        _CLK.update(t=t, step=step)
        return t
    return t + (step - _CLK["step"]) * STEP_T


def wait_until(t_goal, limit_s=300.0):
    """(oracles/shell_game.py)"""
    t0 = clock()
    while clock() < min(float(t_goal), t0 + limit_s):
        robot.wait(1)


def choose_arm(xyz):
    """The arm on the side of world x, or the other one when a dry run says the near one cannot reach above xyz."""
    near = near_arm(float(xyz[0]))
    above = [float(xyz[0]), float(xyz[1]), float(xyz[2]) + 0.10]
    for arm in (near, other(near)):
        if any(reachable(arm, above, dict(pitch=90, yaw=y)) for y in (90.0, 0.0)):
            return arm
    return near


def free_arm(xyz):
    """An arm that holds nothing, the near one first (for looking)."""
    if S["holding"]:
        return other(S["holding"])
    return choose_arm(xyz)


def grasp_rotation(pitch, yaw):
    """The gripper's rotation at (pitch, yaw, roll 0): columns are its pointing, closing and top axes.
    (oracles/drawer_fetch.py)"""
    p, y = math.radians(pitch), math.radians(90.0 + yaw)
    rz = np.array([[math.cos(y), -math.sin(y), 0.0], [math.sin(y), math.cos(y), 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]])
    return rz @ ry


#: the wrist camera in the gripper's frame from the grasp point, and how far below the fingers it looks
CAM_OFFSET = np.array([-0.073, 0.032, 0.065])
CAM_DOWN_DEG = 23.0


def look_at(arm, target, headings=(90.0, 60.0, 120.0), elevations=(70, 60, 50), dists=(0.32, 0.26, 0.38)):
    """Bring the arm's wrist camera to look at ``target`` from ``dist`` away, down at ``elevation`` degrees, along
    ``heading`` (degrees from +x), the first pose the arm reaches; take a look. Returns (grasp point, angles) or
    None. (oracles/drawer_fetch.py)"""
    t = np.asarray(target, float)
    for e in elevations:
        for d in dists:
            for h in headings:
                v = np.array([math.cos(math.radians(e)) * math.cos(math.radians(h)),
                              math.cos(math.radians(e)) * math.sin(math.radians(h)), -math.sin(math.radians(e))])
                ang = dict(pitch=round(e - CAM_DOWN_DEG, 1), yaw=round(h - 90.0, 1), roll=0)
                g = t - d * v - grasp_rotation(ang["pitch"], ang["yaw"]) @ CAM_OFFSET
                if g[2] < TABLE_Z + 0.05:
                    continue
                if reachable(arm, g, ang):
                    if try_goto(arm, g, grip="open", **ang) is None:
                        try_goto(arm, g, grip="open", path="swing", **ang)
                    robot.look(f"{arm}_wrist")
                    log("looked", arm, [round(float(v), 3) for v in g], ang, "at", [round(float(v), 3) for v in t])
                    return g, ang
    log("look: no pose reaches", arm, [round(float(v), 3) for v in t])
    return None


def look_into(arm, point, height=0.0):
    """A wrist camera looking steeply down into something at ``point`` (its floor), raised ``height``."""
    p = (float(point[0]), float(point[1]), float(point[2]) + float(height))
    side = 1.0 if p[0] > 0 else -1.0
    return look_at(arm, p, headings=(90.0, 90.0 - side * 30.0, 90.0 - side * 60.0), elevations=(80, 70, 60))


def pick_box(arm, obj, depth=0.015, above=0.10):
    """Grasp a box-shaped object straight down across its narrow side; True when held."""
    c, top = obj["center"], float(obj["max"][2])
    wide_x = (obj["max"][0] - obj["min"][0]) >= (obj["max"][1] - obj["min"][1])
    yaws = (0.0, 90.0, 45.0, -45.0) if wide_x else (90.0, 0.0, 45.0, -45.0)
    yaw = approach(arm, (c[0], c[1], top + above), yaws=yaws)
    if yaw is None:
        return False
    z = max(top - depth, TABLE_Z + 0.012)
    try_goto(arm, (c[0], c[1], z), pitch=90, yaw=yaw, gentle=True)
    held = close_grip(arm)
    S["below"] = z - float(obj["min"][2]) if held else None
    try_goto(arm, (c[0], c[1], top + above), gentle=True)
    log("pick_box", arm, [round(float(v), 3) for v in c], "holding", held)
    return held


def pick_low(arm, it, table_z=None, now=None):
    """Grasp a small item lying on the table straight down across its long side, the approach reach-checked;
    True when held (``now()``, the item's facts now, checks it came up, unless the facts are frozen: then the
    grip decides, as for a blind policy). (oracles/shell_game.py)"""
    table_z = TABLE_Z if table_z is None else table_z
    t_before = float(O()["t"])
    x, y, _ = it["center"]
    g = float(it.get("grip_yaw", 0.0))
    yaw = approach(arm, (x, y, it["max"][2] + 0.10), yaws=(g, g + 180.0 if g < 0 else g - 180.0), grip=0.55)
    if yaw is None:
        return False
    z = max(it["min"][2] + 0.5 * (it["max"][2] - it["min"][2]), table_z + 0.004)
    for dz in (0.0, 0.004, 0.008, 0.012, 0.016, 0.02):
        if try_goto(arm, (x, y, z + dz), pitch=90, yaw=yaw, gentle=True) is not None:
            break
    held = close_grip(arm)
    S["below"] = z - float(it["min"][2]) if held else None
    try_goto(arm, (x, y, it["max"][2] + 0.10), gentle=True)
    if now is not None and float(O()["t"]) == t_before:
        now = None                          # the facts did not move with the arm (frozen): trust the grip
    risen = now()["min"][2] - it["min"][2] if now is not None else None
    log("pick_low", arm, [round(x, 3), round(y, 3), round(z, 3)], "holding", held, "risen", risen)
    if risen is not None and risen < 0.03:
        robot.gripper(arm, "open")
        try_goto(arm, (x, y, it["max"][2] + 0.10))
        return False
    return held


PICKERS["top"] = lambda arm, obj, facts: pick_box(arm, obj)
PICKERS["low"] = lambda arm, obj, facts: pick_low(arm, obj, facts.get("table_z"),
                                                  now=None if BLIND else lambda: O()["target"])


def blind_object(obj, facts):
    """The object where the blind policy believes it is (BLIND_TARGET), else as given."""
    fn = BLIND_TARGET.get(BLIND.get("policy"))
    return fn(obj, facts) if fn else obj


def shifted(obj, dx=0.0, dy=0.0):
    """A box moved by (dx, dy)."""
    return {**obj, **{k: [float(obj[k][0]) + dx, float(obj[k][1]) + dy, *obj[k][2:]]
                      for k in ("center", "min", "max") if k in obj}}


def op_look(args, facts):
    at = args["at"]
    arm = free_arm(at)
    if args.get("from") == "above":
        look_into(arm, at)
    else:
        look_at(arm, at)


def op_pick(args, facts):
    obj, how = args["object"], args.get("how", "top")
    picker = PICKERS.get(how)
    if picker is None:
        log("no picker for", how)
        return
    obj = blind_object(obj, facts)
    arm = choose_arm(obj["center"])
    for attempt in range(2):
        if picker(arm, obj, facts):
            S["holding"] = arm
            return
        robot.gripper(arm, "open")
        obj = blind_object(O().get("target", obj), facts)     # the facts now (frozen: the same again)
    log("pick failed", arm, how)


def op_place(args, facts):
    """Carry the held item over the destination's rim, lower it until its bottom is 1 cm above ``at`` (the
    surface it goes on), let go. Without a known grasp height: release 4 cm above ``at``."""
    arm = S["holding"] or choose_arm(args["at"])
    x, y, z = (float(v) for v in args["at"])
    rim = float(facts.get("destination", {}).get("rim_z", z))
    if S.get("below") is None:
        place_top(arm, (x, y, z), above=max(0.12, rim - z + 0.06), release_dz=0.04)
    else:
        grasp_z = z + S["below"] + 0.01
        place_top(arm, (x, y, grasp_z), above=max(0.08, rim + 0.03 - z - 0.01), release_dz=0.0)
    S["holding"] = S["below"] = None
    robot.home(arm)


def op_wait_until(args, facts):
    wait_until(args["t"])


def op_observe_held(args, facts):
    """Look at what the holding arm holds, with the other arm's wrist camera."""
    target = facts.get("target")
    if S["holding"] and target:
        look_at(other(S["holding"]), target["center"], headings=(90.0, 45.0, 135.0))


def op_home(args, facts):
    robot.home(args.get("arm") or "left")


OPS.update(look=op_look, pick=op_pick, place=op_place, wait_until=op_wait_until, observe_held=op_observe_held,
           home=op_home)
