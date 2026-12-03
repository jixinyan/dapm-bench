# Tray primitives of the generic oracle: hook the closed fingers inside a tray's near rim and pull it towards the
# robot a few cm at a time, re-reading the facts after each pull, until a condition holds (the object within reach)
# or the pull limit; the pick of an object that stood on it, upright or tipped over. Copied from the demo's
# oracles/pull_tray_retrieve.py (vendor/SOURCES.md). Runs after prim_core.py; defines functions only.
# %%
def op_hook_pull(args, facts):
    """Pull the tray until ``O()["conds"][args["until"]]`` holds or ``max_pull`` (m) is reached, its near edge
    kept 2.5 cm off the destination. (oracles/pull_tray_retrieve.py)"""
    tray = facts["tray"]
    puller = near_arm(tray["center"][0])
    if S["holding"] == puller:
        puller = other(puller)
    side = 1.0 if puller == "right" else -1.0
    x_hook = tray["center"][0] + side * 0.03
    y_hook = tray["min"][1] + 0.045                     # inside the near rim (its wall is 2 cm thick)
    z_hook = tray["min"][2] + 0.036                     # the fingertips just above the floor, below the rim
    max_pull, until = float(args.get("max_pull", 0.30)), args.get("until")
    dest = facts.get("destination", {}).get("box")
    try_goto(puller, (x_hook, y_hook - 0.10, z_hook + 0.15), pitch=60, yaw=0, grip="close", path="swing")
    log("hook", puller, [round(x_hook, 3), round(y_hook, 3), round(z_hook, 3)])
    try_goto(puller, (x_hook, y_hook, z_hook + 0.06), pitch=60, yaw=0)
    try_goto(puller, (x_hook, y_hook, z_hook), path="line", contact=True)
    # slowly, a few cm at a time, watching the object: the hook slips a little on the rim, so how far is not known
    # a blind "fixed_pull" policy reckons from the start's facts less what it pulled, never looking
    blind = BLIND.get("policy") == "fixed_pull"
    done = 0.0
    while done < max_pull:
        i = facts if blind else O()
        gone = done if blind else 0.0
        if until and i.get("conds", {}).get(until):
            break
        room = i["tray"]["min"][1] - gone - (dest["max"][1] + 0.025) if dest else max_pull
        step = min(0.04, room, i["target"]["center"][1] - gone - float(i.get("near_y", 0.04)), max_pull - done)
        if step < 0.005:
            break
        if try_goto(puller, (x_hook, y_hook - done - step, z_hook), path="line", gentle=True, contact=True) is None:
            break
        done += step
        log("pulled", round(done, 3))
    S["pulled"] = done
    go_by(puller, (0, -0.03, 0.12), path="line")
    robot.gripper(puller, "open")
    robot.home(puller)
    robot.wait(5)


def pick_off_tray(arm, obj, facts):
    """Grasp an object that stood on the tray: a short upright one from above, a tall upright one from the
    robot's side low on its body, a lying one across its axis; lift it. True when held. Records the grasp height
    over its bottom. (oracles/pull_tray_retrieve.py)"""
    c = obj["center"]
    h = obj["max"][2] - obj["min"][2]
    tilt = float(facts.get("object_tilt_deg", 0.0))
    if tilt < 30 and h < 0.15:
        z = obj["min"][2] + max(0.03, min(h - 0.03, 0.12))
        opts = first_ok(arm, (c[0], c[1], z), ((90, 0), (75, 0), (60, 0), (45, 0)))
    elif tilt < 30:
        z = obj["min"][2] + 0.07
        opts = first_ok(arm, (c[0], c[1], z), ((15, 0), (0, 0), (30, 0), (45, 0)))
    else:
        up = facts["object_up"]
        axis = math.degrees(math.atan2(up[1], up[0]))
        across = ((axis + 90) + 90) % 180 - 90           # pitch 90: yaw 0 closes the fingers along x
        z = c[2]
        opts = first_ok(arm, (c[0], c[1], z), ((90, across), (75, 0), (60, 0)))
    log("tray pick", arm, "tilt", round(tilt, 1), "height", round(h, 3), "opts", opts)
    if opts is None:
        return False
    pitch, yaw = opts
    rad = math.radians(pitch)
    back = np.array([0.0, -math.cos(rad), math.sin(rad)]) * 0.10
    g = np.array([c[0], c[1], z])
    try_goto(arm, g + back * 0.8, pitch=pitch, yaw=yaw, grip="open", path="swing")
    try_goto(arm, g, path="line", gentle=True, contact=True)
    held = close_grip(arm)
    go_by(arm, (0, -0.04, 0.10), path="line", gentle=True, contact=True)
    try:
        held = robot.state()[arm].holding is not False      # None: stopped wide open on something wide
    except Exception:  # noqa: BLE001 - keep the close's answer
        pass
    S["below"] = z - obj["min"][2] if held else None
    return held


BLIND_TARGET["fixed_pull"] = lambda obj, facts: shifted(obj, 0.0, -float(S.get("pulled", 0.0)))
OPS["hook_pull"] = op_hook_pull
PICKERS["upright"] = pick_off_tray
PICKERS["tipped"] = pick_off_tray
