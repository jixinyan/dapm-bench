"""Blind-solvability of a template: could a policy that never looks after the start solve it?

The demo's blind audit (2026-11-24) found most
P3-P5 tasks solvable that way, and the frozen-oracle deletion test (V9) blind to it: pressing or funnelling, waiting a
fixed time, correcting by a perturbation's mean, probing by touch, guessing among few options. A template is
release-ready only when

* a single guess succeeds with probability <= MAX_BLIND_RATE (at least 5 equally likely options, or a measured
  guess rate that low): ``guess_rate``;
* revealing or grasping again costs something (one guess, a reveal limit, a time penalty): ``free_retries``;
* the best constant correction of a perturbation succeeds on <= MAX_BLIND_RATE of its draws (a random sign and a
  span of at least 5 tolerances): ``mean_compensation`` (``tolerance_undeclared`` without a tolerance);
* and, for P3-P5, measured blind-policy runs (``validate/blind.py`` records ``{tier: {"blind": {policy: {"runs",
  "solved"}}}}``) each solve at most that share.
"""

from __future__ import annotations

MAX_BLIND_RATE = 0.2
#: areas whose blindness only measured runs can settle (their latent is how the world or the grasp turns out)
MEASURED_AREAS = ("P3", "P4", "P5")
#: concealment configuration that makes a further reveal cost something
RETRY_COSTS = ("one_guess", "max_reveals", "reveal_penalty_s")


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def mean_compensation_rate(span, tol: float, signed: bool, steps: int = 2000) -> float:
    """The largest share of a uniform perturbation in ``span`` (lo, hi; with ``signed``, either sign at even odds)
    that one constant correction brings within ``tol``."""
    lo, hi = float(min(span)), float(max(span))
    pieces = [(lo, hi, 0.5), (-hi, -lo, 0.5)] if signed else [(lo, hi, 1.0)]
    width = hi - lo
    left, right = min(p[0] for p in pieces) - tol, max(p[1] for p in pieces) + tol
    best = 0.0
    for i in range(steps + 1):
        c = left + (right - left) * i / steps
        mass = sum(w * (_overlap(c - tol, c + tol, a, b) / width if width > 0 else float(abs(c - a) <= tol))
                   for a, b, w in pieces)
        best = max(best, mass)
    return best


def blind_risks(area, tier: str, variant: str | None = None) -> dict:
    """What a blind policy could exploit in this template tier (empty: nothing found analytically). Only P3-P5,
    as the demo's audit: in P1/P2 the passive start-state check is the deletion test and IS credits no success
    without the key information."""
    if area.template.area not in MEASURED_AREAS:
        return {}
    v = variant or area.variants()[0]
    plugins = area.plugins(tier, v)
    out: dict = {}
    zs = area.z_values(tier, v)
    con = plugins.get("concealment")
    if con is not None and con.type in ("ClosedPlace", "Cover") and len(con.z_values()) > 1 \
            and not any(con.get(k) for k in RETRY_COSTS):
        out["free_retries"] = True
    change = plugins.get("change")
    # a Swap never ends the item where it started, which the start shows: the guess is among the others
    options = len(zs) - 1 if change is not None and change.type == "Swap" else len(zs)
    if zs and zs != [None] and len(zs) > 1 and 1.0 / options > MAX_BLIND_RATE + 1e-9:
        out["guess_rate"] = 1.0 / options
    off = plugins.get("offsets")
    if off is not None and off.type == "GraspSlip":
        tol = off.get("tolerance_deg")
        if tol is None:
            out["tolerance_undeclared"] = True
        else:
            rate = mean_compensation_rate(off.get("slip_deg"), float(tol), signed=True)
            if rate > MAX_BLIND_RATE + 1e-9:
                out["mean_compensation"] = rate
    return out


#: policies rated together, as one uniform choice among them (a guess at one of the places)
GUESS_POLICIES = ("place",)


def blind_rates(runs: dict) -> dict[str, float]:
    """Solved share per measured policy; a guessing family (GUESS_POLICIES) rated as one uniform guess, the mean
    of its members' rates."""
    groups: dict[str, list[float]] = {}
    for name, p in runs.items():
        if not p.get("runs"):
            continue
        family = p.get("settings", {}).get("policy", name)
        key = family if family in GUESS_POLICIES else name
        groups.setdefault(key, []).append(p["solved"] / p["runs"])
    return {k: sum(v) / len(v) for k, v in groups.items()}


def blind_ok(area, tier: str, record: dict | None, variant: str | None = None) -> bool:
    """No analytic risk, every measured policy at or under MAX_BLIND_RATE, and (P3-P5) at least one measured."""
    if blind_risks(area, tier, variant):
        return False
    rates = list(blind_rates((record or {}).get("blind", {})).values())
    if any(r > MAX_BLIND_RATE + 1e-9 for r in rates):
        return False
    return bool(rates) or area.template.area not in MEASURED_AREAS


def blind_policies(area, tier: str, variant: str | None = None) -> dict[str, dict]:
    """The standard blind policies (the demo's: press/funnel, fixed time, mean compensation, guess/touch) that apply
    to this template tier, by plugin type, as ``{name: BLIND settings}`` for the generic oracle's prims. Only P3-P5:
    in P1/P2 the start's facts already hold the answer. Each runs as an oracle_frozen job."""
    if area.template.area not in MEASURED_AREAS:
        return {}
    v = variant or area.variants()[0]
    plugins = area.plugins(tier, v)
    out: dict[str, dict] = {}
    change, con, off = plugins.get("change"), plugins.get("concealment"), plugins.get("offsets")
    if change is not None and change.type == "PullTray":
        out["fixed_pull"] = {"policy": "fixed_pull"}            # pull as far as the start says, grasp where it rode
    if con is not None and con.type == "Cover":
        for k in range(len(con.z_values())):                    # guess a place (the swaps end at a fixed time)
            out[f"place_{k}"] = {"policy": "place", "place": k}
    if off is not None and off.type == "GraspSlip":
        lo, hi = (float(x) for x in off.get("slip_deg"))
        m = round((lo + hi) / 2, 3)
        out["mean"] = {"policy": "lean", "lean_deg": 0.0}         # the signed slip's mean: no correction
        out["side_plus"] = {"policy": "lean", "lean_deg": m}       # a guess at its side, by the mean magnitude
        out["side_minus"] = {"policy": "lean", "lean_deg": -m}
    return out
