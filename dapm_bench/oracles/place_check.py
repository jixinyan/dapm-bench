# place_check: the arm on the bottle's side grasps it level round its body from the front, carries it to the coaster
# and lets go there - open loop, from the start's facts and the gripper's own reading. Then the oracle looks again
# (re-reads the facts once the bottle has had time to settle). If the bottle stands on the coaster, done; if it fell
# (and maybe rolled), an arm grasps it from above across its axis, lifts it, turns it so its cap points away from the
# robot, tilts the hand level so the bottle hangs upright, and stands it on the coaster; a bottle lying too far away
# for a grasp from above is first carried, lying, to beside the coaster. Then it looks again.
# %%
S = {"tries": 0}


def go_by(arm, d, **kw):
    try:
        return robot.goto(arm, None, by=[float(v) for v in d], **kw)
    except (NotExecuted, Blocked, Dropped) as e:
        log("go_by failed", arm, d, type(e).__name__, str(e)[:200])
        return None


def reachable(arm, xyz, **kw):
    """A dry run accepts the pose (exactly or as a near miss) from where the hand is now."""
    m = try_goto(arm, xyz, dry_run=True, **kw)
    return m is not None and m.reached


def settled(seconds=1.5):
    """Let the bottle come to rest, then the facts now."""
    wait_s(seconds)
    return O()


def standing(info):
    """Upright and on the coaster (what the goal asks, but the release)."""
    co, xyz = info["coaster"], info["bottle_xyz"]
    off = math.hypot(xyz[0] - co["center"][0], xyz[1] - co["center"][1])
    return info["tilt_deg"] <= info["max_tilt_deg"] - 2 and off < info["coaster_r"] and \
        info["bottle"]["min"][2] < co["max"][2] + 0.012


def release_on_coaster(arm, grip_dz, yaw):
    """Carry the held, upright bottle over the coaster, set it down, let go, back the open hand out along its
    fingers."""
    info = O()
    co = info["coaster"]
    px, py, top = co["center"][0], co["center"][1], co["max"][2]
    try_goto(arm, (px, py, top + grip_dz + 0.06), gentle=True)
    try_goto(arm, (px, py, top + grip_dz + 0.012), gentle=True, contact=True)
    robot.gripper(arm, "open")
    back_out(arm, yaw)
    wait_s(1.5)
    robot.home(arm)


def ahead_of(yaw):
    """The level direction the fingers point at pitch 0 and this yaw."""
    r = math.radians(yaw)
    return np.array([-math.sin(r), math.cos(r), 0.0])


def back_out(arm, yaw):
    """Back the open hand out along its fingers, as far as the arm goes on a straight line (16 cm down to 7 cm:
    the fingers clear the bottle from about 6 cm), then up, so that the arm's way home does not sweep the bottle.
    Absolute targets: a hand tilted a little to stand the bottle straight may be just out of reach further back,
    and goto then takes the nearest reachable pose."""
    here = np.asarray(robot.state()[arm].at, float)
    for d in (0.16, 0.12, 0.09, 0.07):
        if try_goto(arm, here - d * ahead_of(yaw), path="line") is not None:
            break
    try_goto(arm, np.asarray(robot.state()[arm].at, float) + [0.0, 0.0, 0.08], path="line")


info = O()
b = info["bottle"]
c, top, bottom = b["center"], b["max"][2], b["min"][2]
ARM = near_arm(c[0])
log("bottle at", np.round(c, 3).tolist(), "h", round(top - bottom, 3), "coaster", np.round(info["coaster"]["center"], 3).tolist(),
    "r", round(info["coaster_r"], 3))

# %%
def level_grasps(c, z, arms):
    """(arm, yaw, back, dz) of level grasps round a standing bottle at (c, z) that dry runs accept: fingers pointing
    ahead or turned inwards, coming in from ``back`` metres behind the grasp point."""
    for arm in arms:
        inward = -1.0 if arm == "left" else 1.0              # yaw > 0 turns the fingers towards -x
        for yaw in (0.0, inward * 20.0, inward * 35.0):
            for back in (0.12, 0.08):
                for dz in (0.0, 0.02, -0.02):
                    r = math.radians(yaw)
                    ahead = np.array([-math.sin(r), math.cos(r), 0.0])
                    g = np.array([c[0], c[1], z + dz])
                    if reachable(arm, g - back * ahead, pitch=0, yaw=yaw, path="swing") and \
                            reachable(arm, g, pitch=0, yaw=yaw, path="swing"):
                        yield arm, yaw, back, dz
                        break


def take_standing(info, arms):
    """Grasp the standing bottle level round its body (from its own facts), lift it a little and set it on the
    coaster. True when the gripper closed on something."""
    b = info["bottle"]
    c, top, bottom = b["center"], b["max"][2], b["min"][2]
    z = bottom + min(0.11, 0.45 * (top - bottom))
    for arm, yaw, back, dz in level_grasps(c, z, arms):
        r = math.radians(yaw)
        ahead = np.array([-math.sin(r), math.cos(r), 0.0])
        g = np.array([c[0], c[1], z + dz])
        if try_goto(arm, g - back * ahead, pitch=0, yaw=yaw, grip="open", path="swing") is None:
            continue
        if not reachable(arm, g, path="auto"):                # no way in from where the hand came to
            log("level grasp: no way in", arm, yaw, back, dz)
            continue
        log("level grasp", arm, yaw, back, dz, np.round(g, 3).tolist())
        try_goto(arm, g, path="auto", gentle=True, contact=True)
        grip = robot.gripper(arm, "close")
        go_by(arm, (0, 0, 0.03), path="line", gentle=True, contact=True)
        log("holding", grip.holding)
        if not grip.holding:
            robot.gripper(arm, "open")
            robot.home(arm)
            return False
        go_by(arm, tuple(-0.05 * ahead + np.array([0.0, 0.0, 0.04])), path="line", gentle=True)
        release_on_coaster(arm, z + dz - bottom, yaw)
        return True
    log("level grasp: none")
    robot.home("both")
    return False


# open loop: the start's facts and the gripper's own reading only
take_standing(O(), (ARM, other(ARM)))

# %%
# look again: does it stand? If not, find it and stand it up (a few times at most)
info = settled(2.0)
log("after the release: bottle at", np.round(info["bottle"]["center"], 3).tolist(), "tilt", round(info["tilt_deg"], 1),
    "standing", standing(info))


def back_of_hand(angles):
    """The direction the back of the hand faces (link6's z axis) at (pitch, yaw, roll) degrees: the hand's rotation
    is Rz(90 + yaw) Ry(pitch) Rx(roll)."""
    p, y, r = (math.radians(v) for v in angles)
    v = (0.0, -math.sin(r), math.cos(r))
    v = (v[0] * math.cos(p) + v[2] * math.sin(p), v[1], -v[0] * math.sin(p) + v[2] * math.cos(p))
    t = math.radians(90.0) + y
    return np.array([v[0] * math.cos(t) - v[1] * math.sin(t), v[0] * math.sin(t) + v[1] * math.cos(t), v[2]])


def turn_options(arm):
    return (0.0, -30.0, 30.0, -60.0, 60.0) if arm == "left" else (0.0, 30.0, -30.0, 60.0, -60.0)


def restand(info):
    """Grasp the lying bottle from above across its axis at its middle, lift it, carry it over the coaster, turn it
    (about the vertical) so its cap points away from the robot, tilt the hand level so the bottle hangs upright, and
    stand it on the coaster.

    At pitch 90 the back of the hand points along the level heading of its yaw (roll 0) - or against it (roll 180);
    tilting the hand to pitch 0 at the same yaw and roll turns that direction straight up. So the roll that stands
    the bottle cap up follows from where its cap points in the hand (read after the grasp: the driver may take the
    fingers half a turn round)."""
    b, up, base = info["bottle"], np.asarray(info["bottle_up"], float), np.asarray(info["bottle_xyz"], float)
    c = np.asarray(b["center"], float)
    co = info["coaster"]["center"]
    cap = math.degrees(math.atan2(up[1], up[0]))            # where the cap points on the table
    yaw0 = (cap + 180.0) % 180.0 - 90.0                       # the fingers close across the axis (yaw = closing)
    axis = np.array([up[0], up[1], 0.0])
    axis /= max(1e-9, float(np.linalg.norm(axis)))
    # the middle of the bottle, else a little along it towards the robot (the arms reach the far side less)
    grasps = sorted((c + axis * t for t in (0.0, 0.04, -0.04)), key=lambda p: (abs(p[1] - c[1]) > 0, p[1]))
    choice, why = None, []
    near = near_arm(c[0])
    for g in grasps:
        g = np.array([g[0], g[1], c[2]])
        grip_dz = float((g - base) @ up)                      # from the bottom along the axis to the grasp
        # high enough that the bottle, hanging upright under the level hand, clears the coaster
        over = (co[0], co[1], info["coaster"]["max"][2] + grip_dz + 0.04)
        for a in (near, other(near)):
            checks = (("above", reachable(a, g + [0, 0, 0.05], pitch=90, yaw=yaw0, path="swing")),
                      ("grasp", reachable(a, g, pitch=90, yaw=yaw0, path="swing")),
                      ("over", reachable(a, over, pitch=90, yaw=yaw0, path="swing")))
            bad = [n for n, good in checks if not good]
            if not bad:
                choice = (a, g, grip_dz, over)
                break
            why.append(f"{a}@{np.round(g[:2], 3).tolist()}:{'+'.join(bad)}")
        if choice:
            break
    log("restand: lying, cap at", round(cap, 1), "deg, grasp yaw", round(yaw0, 1), "choice",
        None if choice is None else (choice[0], np.round(choice[1], 3).tolist(), round(choice[2], 3)), "refused", why)
    if choice is None:
        return None
    arm, g, grip_dz, over = choice
    try_goto(arm, g + [0, 0, 0.05], pitch=90, yaw=yaw0, grip="open", path="swing")
    try_goto(arm, g, path="line", gentle=True, contact=True)
    grip = robot.gripper(arm, "close")
    go_by(arm, (0, 0, 0.05), path="line", gentle=True, contact=True)
    i = O()
    held = i["bottle"]["min"][2] > b["min"][2] + 0.02
    log("restand: holding", grip.holding, "lifted", held)
    if not held:
        robot.gripper(arm, "open")
        robot.home(arm)
        return False
    try_goto(arm, over, gentle=True)
    i = O()
    angles = robot.state()[arm].angles
    cap_up = float(np.asarray(i["bottle_up"], float) @ back_of_hand(angles)) > 0
    roll = 0.0 if cap_up else 180.0
    # a turn that stands it up over the coaster, best one from which the open hand can also back out all the way
    plans = [y1 for y1 in turn_options(arm)
             if reachable(arm, over, pitch=90, yaw=y1, roll=roll, path="swing") and
             reachable(arm, over, pitch=0, yaw=y1, roll=roll, path="swing")]
    low = np.array([co[0], co[1], info["coaster"]["max"][2] + grip_dz + 0.012])
    clear = [y1 for y1 in plans if reachable(arm, low - 0.16 * ahead_of(y1), pitch=0, yaw=y1, roll=roll,
                                             path="swing")]
    plan = (clear or plans or [None])[0]
    log("restand: hand at", angles, "cap along the back of the hand", cap_up, "roll", roll, "turn to", plan)
    if plan is None:
        try_goto(arm, (g[0], g[1], g[2] + 0.01), gentle=True)
        robot.gripper(arm, "open")
        robot.home(arm)
        return False
    try_goto(arm, over, pitch=90, yaw=plan, roll=roll, gentle=True, path="swing")
    try_goto(arm, over, pitch=0, yaw=plan, roll=roll, gentle=True, path="swing")
    i = O()
    log("restand: turned upright, tilt", round(i["tilt_deg"], 1), "bottom", round(i["bottle"]["min"][2], 3))
    straighten(arm, i)
    release_on_coaster(arm, grip_dz, plan)
    return True


def straighten(arm, info, tries=2):
    """The bottle hangs a little askew in the fingers: turn the hand (pitch about the fingers' closing axis, roll
    about their pointing direction) by the rotation that takes the bottle's axis to the vertical."""
    for _ in range(tries):
        u = np.asarray(info["bottle_up"], float)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(u[2])))))
        if tilt < 3.0:
            return
        p, y, r = robot.state()[arm].angles
        k = np.cross(u, [0.0, 0.0, 1.0])
        k /= max(1e-9, float(np.linalg.norm(k)))
        t = math.radians(90.0 + y)
        closing = np.array([-math.sin(t), math.cos(t), 0.0])   # the axis a change of pitch turns about
        d_pitch, d_roll = tilt * float(k @ closing), tilt * float(k @ pointing(p, y))
        here = robot.state()[arm].at
        m = try_goto(arm, here, pitch=p + d_pitch, yaw=y, roll=r + d_roll, gentle=True)
        info = O()
        log("straighten: tilt", round(tilt, 1), "pitch", round(d_pitch, 1), "roll", round(d_roll, 1), "->",
            round(info["tilt_deg"], 1), "moved", m is not None)


def pointing(pitch, yaw):
    """The direction the fingers point at (pitch, yaw), roll 0."""
    p, y = math.radians(pitch), math.radians(yaw)
    return np.array([-math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), -math.sin(p)])


def bring_near(info):
    """A lying bottle out of reach from straight above (too far from the robot): grasp it across its axis at
    whatever tilt reaches it, carry it lying to a spot beside the coaster on the robot's side and set it down there
    (from where it can be stood up)."""
    b = info["bottle"]
    c = np.asarray(b["center"], float)
    up = np.asarray(info["bottle_up"], float)
    co = info["coaster"]["center"]
    cap = math.degrees(math.atan2(up[1], up[0]))
    axis = np.array([up[0], up[1], 0.0])
    axis /= max(1e-9, float(np.linalg.norm(axis)))
    near = near_arm(c[0])
    choice = None
    for pitch in (75.0, 60.0, 45.0):
        for yaw in ((cap - 90.0 + 180.0) % 360.0 - 180.0, (cap + 90.0 + 180.0) % 360.0 - 180.0):
            for t in (0.0, -0.04, 0.04):
                g = np.array([c[0], c[1], c[2]]) + axis * t
                back = g - 0.08 * pointing(pitch, yaw)
                for a in (near, other(near)):
                    side = -1.0 if a == "left" else 1.0
                    spot = np.array([co[0] + side * 0.15, co[1] - 0.04, c[2]])
                    if reachable(a, back, pitch=pitch, yaw=yaw, roll=0, path="swing") and \
                            reachable(a, g, pitch=pitch, yaw=yaw, roll=0, path="swing") and \
                            reachable(a, spot + [0, 0, 0.06], pitch=pitch, yaw=yaw, roll=0, path="swing"):
                        choice = (a, pitch, yaw, g, back, spot)
                        break
                if choice:
                    break
            if choice:
                break
        if choice:
            break
    log("bring near: bottle at", np.round(c, 3).tolist(), "cap at", round(cap, 1), "choice",
        None if choice is None else (choice[0], choice[1], round(choice[2], 1), np.round(choice[3], 3).tolist()))
    if choice is None:
        return False
    arm, pitch, yaw, g, back, spot = choice
    try_goto(arm, back, pitch=pitch, yaw=yaw, roll=0, grip="open", path="swing")
    try_goto(arm, g, path="line", gentle=True, contact=True)
    grip = robot.gripper(arm, "close")
    go_by(arm, (0, 0, 0.05), path="line", gentle=True, contact=True)
    held = O()["bottle"]["min"][2] > b["min"][2] + 0.02
    log("bring near: holding", grip.holding, "lifted", held)
    if held:
        try_goto(arm, spot + [0, 0, 0.06], gentle=True, path="swing")
        try_goto(arm, spot + [0, 0, 0.005], gentle=True, contact=True)
    robot.gripper(arm, "open")
    go_by(arm, (0, 0, 0.08), path="line")
    robot.home(arm)
    return held


def regrasp_upright(info):
    """A bottle that stands off the coaster: grasp it level again and set it on the coaster (checked by the facts)."""
    c = info["bottle"]["center"]
    if not take_standing(info, (near_arm(c[0]), other(near_arm(c[0])))):
        return False
    return True


while not standing(info) and S["tries"] < 6:
    S["tries"] += 1
    if info["tilt_deg"] > 45:
        done = restand(info)
        if done is None:                                      # out of reach from straight above
            done = bring_near(info)
    else:
        done = regrasp_upright(info)
    info = settled(2.0)
    log("try", S["tries"], "did", done, "bottle at", np.round(info["bottle"]["center"], 3).tolist(), "tilt",
        round(info["tilt_deg"], 1), "standing", standing(info))
robot.home("both")
wait_s(1.0)
