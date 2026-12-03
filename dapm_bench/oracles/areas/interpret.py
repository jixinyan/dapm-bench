# The generic oracle (design §3.3): the area base class turns the live facts into a plan of steps; this cell runs
# step i of the plan it reads before step i. With live facts (method "oracle") it is the area's sufficient oracle;
# with the server's frozen facts (method "oracle_frozen") every step comes from the start's facts: P3 open loop,
# P4 stale belief, P5 frozen world. Runs after _common.py, prim_core.py and the plugins' prim cells.
# %%
_facts = O()
_n = len(_facts.get("plan", []))
log("plan", _n, "steps:", [s["op"] for s in _facts.get("plan", [])])
while S["i"] < _n:
    _facts = O()
    _step = _facts["plan"][S["i"]]
    _fn = OPS.get(_step["op"])
    if _fn is None:
        log("unknown op", _step["op"])
        break
    log("step", S["i"], _step["op"], _step.get("phase", ""))
    try:
        _fn(_step.get("args", {}), _facts)
    except Exception as e:  # noqa: BLE001 - a failed step is logged; the next one may still succeed
        log("step failed", S["i"], _step["op"], type(e).__name__, str(e)[:300])
    S["i"] += 1
for _arm in ("left", "right"):
    try:
        robot.home(_arm)
    except Exception as e:  # noqa: BLE001
        log("home failed", _arm, type(e).__name__)
log("done", O().get("t"))
