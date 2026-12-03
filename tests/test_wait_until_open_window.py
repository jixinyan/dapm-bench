"""wait_until_open's event schedule, from the task's declared constants (no simulator): no fixed start time, taken
without looking, finds the door open in time more than 20% of the time, and the watching oracle has its window."""

import ast
from pathlib import Path

import numpy as np

TASK = Path(__file__).resolve().parents[1] / "dapm_bench" / "tasks" / "wait_until_open.py"
#: the watching oracle's time from the door starting to open to the item out of the cavity (s), measured on the dev
#: seeds (server traces of `feasible --record`): easy 10.0-11.0, hard 33.4-34.8 (it pushes the half-open door wider)
ORACLE_OPEN_TO_OUT_S = {"easy": 11.0, "hard": 35.0}
TIME_LIMIT_S = 600.0


def _constants() -> dict:
    """The task module's top-level constants that are literals."""
    out = {}
    for node in ast.parse(TASK.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def best_blind_rate(lo: float, hi: float, window: float, t_reach: float = 0.0, step: float = 0.05) -> float:
    """max over T of P(t_open <= T <= t_open + window - t_reach), t_open ~ U(lo, hi): a policy that starts at T, blind,
    and needs t_reach of open door to get the item out. Brute force over T (step s)."""
    usable = max(0.0, window - t_reach)
    best = 0.0
    for t in np.arange(lo - 1.0, hi + window + 1.0, step):
        # t_open must lie in [t - usable, t]
        a, b = max(lo, t - usable), min(hi, t)
        best = max(best, max(0.0, b - a) / (hi - lo))
    return float(best)


def test_blind_timed_policy_succeeds_at_most_20_percent():
    c = _constants()
    for tier in ("easy", "hard"):
        lo, hi = c["T_OPEN_S"][tier]
        w = c["OPEN_WINDOW_S"][tier]
        rate = best_blind_rate(lo, hi, w)                 # even one needing no time at all to take the item out
        assert rate <= 0.2 + 1e-9, (tier, rate)
        assert abs(rate - w / (hi - lo)) < 1e-3, (tier, rate)
        assert best_blind_rate(lo, hi, w, ORACLE_OPEN_TO_OUT_S[tier]) < rate


def test_window_fits_the_watching_oracle_and_the_episode():
    c = _constants()
    assert c["MIN_T_OPEN_S"] >= 30.0
    for tier in ("easy", "hard"):
        lo, hi = c["T_OPEN_S"][tier]
        w = c["OPEN_WINDOW_S"][tier]
        assert lo >= 30.0
        # the oracle gets the item out well inside the window (a margin of at least 10 s, and 1.5x)
        assert w >= ORACLE_OPEN_TO_OUT_S[tier] + 10.0 and w >= 1.5 * ORACLE_OPEN_TO_OUT_S[tier], tier
        # the latest opening leaves the window and time to carry the item to the plate inside the time limit
        assert hi + w + 60.0 <= TIME_LIMIT_S, tier
