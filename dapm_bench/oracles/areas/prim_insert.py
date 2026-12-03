# Insert primitives of the generic oracle: grasp a long item (a marker) from above across its middle (pick how
# "across"); then, holding it, turn the hand level so it stands in the fingers, read how it leans in the hand (the
# facts now: "held"), tilt the hand against the lean, aim its lower end at the receptacle's mouth, lower it in
# along its axis and let go (op "insert"). Copied from the demo's oracles/pen_into_cup.py (vendor/SOURCES.md). With
# the start's facts only (the frozen oracle) "held" is None: it assumes no lean, as the demo oracle does. Runs after
# prim_core.py; defines functions only. Waits count simulated time by prim_core.clock (frozen facts keep "t").
# %%
LEVEL_YAWS = (0, -20, 20, -40, 40, -60, 60)


def reaches(arm, p, **kw):
    """(oracles/pen_into_cup.py)"""
    try:
        return bool(robot.goto(arm, [float(v) for v in p], dry_run=True, **kw).reached)
    except Exception:  # noqa: BLE001
        return False


def pick_across(arm, obj, facts):
    """Grasp the marker from above across it, the fingers closing on its middle line (or as low as they clear the
    table), at ``pen["grasp_at"]`` of its length from the end that points up once the hand is level (0.5: its
    middle), and lift it. True when held. (oracles/pen_into_cup.py)"""
    pen, table = facts["pen"], float(facts["table_z"])
    a = np.array(pen["axis"])
    # the end that points up once the gripper is level: the third axis of a top grasp at yaw Y is (-sin Y, cos Y)
    u = a if abs(math.degrees(math.atan2(-a[0], a[1]))) <= 90 else -a
    f = float(pen.get("grasp_at", 0.5))
    c = np.array(pen["center"]) + u * (0.5 - f) * float(pen["length"])
    yaw = math.degrees(math.atan2(-u[0], u[1]))
    top = float(pen["top_z"])
    z_grip = max(float(c[2]), table + 0.0145)
    try_goto(arm, (float(c[0]), float(c[1]), top + 0.10), pitch=90, yaw=yaw, grip="open")
    try_goto(arm, (float(c[0]), float(c[1]), z_grip), pitch=90, yaw=yaw, gentle=True)
    held = close_grip(arm)
    below = (1.0 - f) * float(pen["length"])
    # up until the part below the fingers clears the table even hanging straight down (a grasp that gives way)
    try_goto(arm, (float(c[0]), float(c[1]), max(top + 0.12, table + below + 0.03)), gentle=True)
    S["insert"] = {"arm": arm, "yaw": yaw, "below": below, "grasp": [float(v) for v in c], "top": top}
    log("pick across", arm, "yaw", round(yaw, 1), "held", held)
    return held


def lean_deg(up, yaw):
    """How far the marker's top leans along the fingers' pointing direction (deg); pitching the hand down by d
    turns the marker's top that way by d. (oracles/pen_into_cup.py)"""
    h = math.radians(yaw)
    fwd = np.array([-math.sin(h), math.cos(h), 0.0])
    return math.degrees(math.atan2(float(up @ fwd), float(up[2])))


def in_hand(arm):
    """The marker's middle, upward axis and length as the facts now show it in this hand, or None."""
    h = O().get("held")
    if not h:
        return None
    c, a, n = np.array(h["center"], float), np.array(h["axis"], float), float(h["length"])
    p = np.array(robot.state()[arm].at, float)
    t = float(np.clip((p - c) @ (a / (np.linalg.norm(a) + 1e-12)), -n / 2, n / 2))
    if np.linalg.norm(p - (c + t * a / (np.linalg.norm(a) + 1e-12))) > 0.06:        # this hand: anywhere along it
        return None
    return np.array(h["center"]), np.array(h["axis"]), float(h["length"])


def op_insert(args, facts):
    st = S.get("insert")
    if not st or S["holding"] != st["arm"]:
        log("insert: nothing held")
        return
    arm, Y, below, g, top = st["arm"], st["yaw"], st["below"], st["grasp"], st["top"]
    rim = np.array(facts["receptacle"]["mouth"], float)
    table = float(facts["table_z"])
    above_cup = [float(rim[0]), float(rim[1]), float(rim[2] + below + 0.03)]
    in_cup = [float(rim[0]), float(rim[1]), float(rim[2] + below - 0.045)]
    level = next((yw for yw in LEVEL_YAWS if reaches(arm, above_cup, pitch=0, yaw=yw, roll=0)
                  and reaches(arm, in_cup, pitch=0, yaw=yw, roll=0)), 0)
    # turn the marker upright between where it lay and the cup, its lower end clear of the table
    turn = None
    for z_turn in (table + below + 0.05, table + below + 0.08):
        for f in (0.0, 0.2, 0.4, 0.6, 0.8):
            p = [float(g[0] + f * (rim[0] - g[0])), float(g[1] + f * (rim[1] - g[1])), float(z_turn)]
            if reaches(arm, p, pitch=0, yaw=level, roll=0) and reaches(arm, p, pitch=90, yaw=Y):
                turn = p
                break
        if turn is not None:
            break
    log("level yaw", level, "turn at", turn)
    robot.home(other(arm))            # the other arm (it may have looked at the hand) makes way for the turning hand
    if turn is not None:
        # over the turn point no lower than it: the marker may hang straight down from a grasp that gave way
        try_goto(arm, (turn[0], turn[1], max(top + 0.12, turn[2])), pitch=90, yaw=Y, gentle=True)
        try_goto(arm, turn, pitch=90, yaw=Y, gentle=True)
        for k in (1, 2, 3):           # turn level in three steps, the marker swinging less
            try_goto(arm, turn, pitch=90 - 30 * k, yaw=Y + (level - Y) * k / 3, roll=0, gentle=True, path="swing")
        wait_until(clock() + 0.5)
    pitch, yaw = 0.0, float(level)
    seen = in_hand(arm)
    blind = BLIND.get("policy") == "lean"
    if seen is not None or blind:
        angles = robot.state()[arm].angles
        lean = float(BLIND["lean_deg"]) if blind else lean_deg(seen[1], angles[1])   # blind: the assumed slip
        want = float(angles[0]) - lean
        yaws = sorted({float(level + d) for d in (0, -20, 20, -40, 40)} | {float(v) for v in LEVEL_YAWS},
                      key=lambda v: abs(v - level))
        found = None
        for part in (1.0, 0.9, 0.8, 0.7, 0.55, 0.4):
            found = next(((want * part, yw) for yw in yaws if reaches(arm, above_cup, pitch=want * part, yaw=yw, roll=0)
                          and reaches(arm, in_cup, pitch=want * part, yaw=yw, roll=0)), None)
            if found:
                break
        if found:
            pitch, yaw = found
        log("in hand: pitch to", round(want, 1), "using", found)
    else:
        log("the marker is not seen in the hand: assume it hangs straight")
    try_goto(arm, above_cup, pitch=pitch, yaw=yaw, roll=0, gentle=True)
    wait_until(clock() + 0.3)
    seen = in_hand(arm)
    if seen is not None:
        centre, up, length = seen
        low = centre - up * length / 2
        # the lower end 3 cm above the rim, the marker's line crossing the rim's height at the mouth's middle
        go_by(arm, rim + up * (0.03 / max(up[2], 0.2)) - low, path="line", gentle=True)
        down = up * (0.075 / max(up[2], 0.2))
        for depth in (0.10, 0.09, 0.08, 0.075):
            d = up * (depth / max(up[2], 0.2))
            try:
                if robot.goto(arm, None, by=[float(v) for v in -d], path="line", dry_run=True).reached:
                    down = d
                    break
            except Exception:  # noqa: BLE001
                pass
        go_by(arm, -down, path="line", gentle=True, contact=True)
    else:
        try_goto(arm, in_cup, gentle=True, contact=True)
    robot.gripper(arm, "open")
    wait_until(clock() + 0.5)
    h = math.radians(robot.state()[arm].angles[1])
    go_by(arm, np.array([math.sin(h), -math.cos(h), 0.0]) * 0.08)     # away from where the fingers point
    go_by(arm, (0, 0, 0.10))
    S["holding"] = None
    S["insert"] = None


PICKERS["across"] = pick_across
OPS["insert"] = op_insert
