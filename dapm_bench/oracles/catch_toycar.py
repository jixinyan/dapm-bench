# catch_toycar: a tracking oracle. It watches the car (its pose now, and the leg it is on: where it is heading, when it
# gets there, how long it will stand there) and, when the car is heading for, or standing at, a stop within reach
# with time enough to get there, it hovers just above that spot with the fingers across the car's length, goes down
# as the car stops, pinches it (the drive lets go), lifts it and drops it in the box. Time comes from the robot's
# own step count, so with stale facts it keeps acting on the old state (the deletion check).
# %%
S = {"held": False, "arm": None, "grip_dz": None}
LEAD_S = 2.5          # the least time to get an arm above a stop
MIN_STOP_S = 1.2      # a stop shorter than this is not tried
HOVER = 0.05          # above the grasp height while waiting


def now():
    """Simulated time from the robot's step count (0.2 s a step)."""
    return robot.state().step * 0.2


def sleep_until(t):
    while now() < t - 0.1:
        robot.wait(max(1, min(25, int((t - now()) / 0.2))))


def go_by(arm, d, **kw):
    try:
        return robot.goto(arm, None, by=[float(v) for v in d], **kw)
    except (NotExecuted, Blocked, Dropped) as e:
        log("go_by failed", arm, d, type(e).__name__, str(e)[:200])
        return None


def holding(arm):
    """The gripper's own sense: closed on something (None: the fingers stopped wide open on something wide)."""
    return robot.state()[arm].holding is not False


def reach_station(info, xy):
    return min(math.hypot(xy[0] - s[0], xy[1] - s[1]) for s in (info["stations"][k] for k in info["reach_ids"])) < 0.03


def target_stop(info):
    """(x, y, arrive time, leave time, heading) of a stop within reach the car is heading for or standing at, with
    time enough to get there; None if there is none now."""
    r, t = info["route"], now()
    if r["moving"]:
        if reach_station(info, r["dest"]) and r["then_stops_s"] >= MIN_STOP_S and r["arrive_t"] - t >= LEAD_S:
            return r["dest"][0], r["dest"][1], r["arrive_t"], r["arrive_t"] + r["then_stops_s"], r["heading_deg"]
        return None
    c = info["car"]["center"]
    if reach_station(info, c) and r["here_until"] - t >= LEAD_S + MIN_STOP_S:
        return c[0], c[1], t + LEAD_S, r["here_until"], r["heading_deg"]
    return None


def grasp_at(arm, x, y, z, until):
    """Go down at (x, y) and pinch; True when the arm holds the car up off the table."""
    try_goto(arm, (x, y, z), path="line", contact=True)
    robot.gripper(arm, "close")
    go_by(arm, (0, -0.03, 0.10), path="line", gentle=True, contact=True)
    ok = holding(arm)
    log("closed at", round(now(), 2), "stop ends", round(until, 2), "holding", ok)
    return ok


def pick_loose(info):
    """The drive has let go of the car (a pinch that did not hold): take it where it lies."""
    car = info["car"]
    c = car["center"]
    z = max(car["max"][2] - 0.012, car["min"][2] + 0.012)
    for arm in (near_arm(c[0]), other(near_arm(c[0]))):
        for yaw in (info["route"]["heading_deg"] + 90, 0, 90, 45, -45):
            yaw = (yaw + 90) % 180 - 90
            m = try_goto(arm, (c[0], c[1], z), pitch=90, yaw=yaw, dry_run=True)
            if m is not None and m.ok:
                try_goto(arm, (c[0], c[1], z + 0.06), pitch=90, yaw=yaw, grip="open", path="swing")
                if grasp_at(arm, c[0], c[1], z, now()):
                    S["arm"], S["grip_dz"] = arm, float(z - car["min"][2])
                    return True
                robot.gripper(arm, "open")
                go_by(arm, (0, 0, 0.06))
                return False
    return False


def attempt():
    """One try: True caught, False missed, None nothing to try now."""
    info = O()
    if not info["route"]["driven"]:
        return pick_loose(info)
    stop = target_stop(info)
    if stop is None:
        return None
    x, y, t_in, t_out, heading = stop
    car = info["car"]
    z = max(car["max"][2] - 0.012, car["min"][2] + 0.012)
    yaw = (heading + 90 + 90) % 180 - 90
    for arm in (near_arm(x), other(near_arm(x))):
        m1 = try_goto(arm, (x, y, z + HOVER), pitch=90, yaw=yaw, dry_run=True)
        m2 = try_goto(arm, (x, y, z), pitch=90, yaw=yaw, dry_run=True)
        if m1 is not None and m1.ok and m2 is not None and m2.ok:
            break
    else:
        return None
    log("plan", arm, "stop", round(t_in, 2), "-", round(t_out, 2), "at", np.round([x, y, z], 3).tolist(),
        "yaw", round(yaw, 1), "now", round(now(), 2))
    try_goto(arm, (x, y, z + HOVER + 0.06), pitch=90, yaw=yaw, grip="open", path="swing")
    try_goto(arm, (x, y, z + HOVER), pitch=90, yaw=yaw, path="line")
    sleep_until(t_in + 0.15)
    if grasp_at(arm, x, y, z, t_out):
        S["arm"], S["grip_dz"] = arm, float(z - car["min"][2])
        return True
    robot.gripper(arm, "open")
    go_by(arm, (0, 0, 0.06))
    return False


info = O()
log("start t", round(now(), 2), "car", info["car"]["center"], "box", info["box"]["center"])
# both arms ready above the near table, fingers down (lines from here keep clear of the wrists' singularity)
for a, sx in (("left", -1.0), ("right", 1.0)):
    try_goto(a, (sx * 0.18, -0.08, TABLE_Z + 0.22), pitch=90, yaw=0, path="swing")
S["deadline"] = now() + 240.0
S["tries"] = 0

# %%
while not S["held"] and S["tries"] < 4 and now() < S["deadline"]:
    r = attempt()
    if r is None:
        robot.wait(2)
        continue
    S["tries"] += 1
    S["held"] = r

# %%
if S["held"]:
    A = S["arm"]
    b = O()["box"]
    bx, by_ = b["center"][0], b["center"][1]
    try_goto(A, (bx, by_, b["max"][2] + S["grip_dz"] + 0.08), gentle=True)
    try_goto(A, (bx, by_, b["max"][2] + S["grip_dz"] + 0.02), gentle=True)
    robot.gripper(A, "open")
    go_by(A, (0, 0, 0.08))
    log("dropped in the box")
robot.home("both")
robot.wait(5)
