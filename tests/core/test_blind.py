"""Blind-solvability risks of templates (the demo's blind audit, 2026-11-24): what a policy that never looks after
the start could solve."""

import pytest

from dapm_bench.core.blind import MAX_BLIND_RATE, blind_ok, blind_risks, mean_compensation_rate
from dapm_bench.core.registry import area_task


def test_a_signed_slip_is_half_solved_by_its_mean_magnitude():
    assert mean_compensation_rate((32.0, 40.0), 24.0, signed=True) == pytest.approx(0.5, abs=0.01)
    assert mean_compensation_rate((-45.0, 45.0), 4.5, signed=False) == pytest.approx(0.1, abs=0.01)


def test_the_ports_show_their_blind_risks():
    # the item never ends where it started (seen at the start): a guess among the other places
    assert blind_risks(area_task("T39_track_covered.swaps_plate"), "easy") == {"guess_rate": pytest.approx(1 / 2)}
    assert blind_risks(area_task("T39_track_covered.swaps_six"), "easy") == {}
    assert blind_risks(area_task("T39_track_covered.swaps_six"), "hard") == {}
    for task in ("T39_track_covered.swaps_six_basket",):
        for tier in ("easy", "hard"):
            assert blind_risks(area_task(task), tier) == {}, (task, tier)
    # P1/P2: the passive start-state check is their deletion test and IS credits no success without the key
    # information, so the audit's rules (P3-P5) do not apply
    assert blind_risks(area_task("T11_fetch_from_closed.drawer_plate"), "easy") == {}
    assert blind_risks(area_task("T03_choose_by_marking.in_drawer_plate"), "easy") == {}
    assert blind_ok(area_task("T11_fetch_from_closed.drawer_plate"), "hard", {})
    assert blind_risks(area_task("T24_insert.pen_cup"), "easy")["mean_compensation"] == pytest.approx(0.5, abs=0.01)
    assert blind_risks(area_task("T32_retrieve_after_disturbance.tray_plate"), "hard") == {}


def test_blind_ok_needs_measured_runs_for_change_areas():
    t32 = area_task("T32_retrieve_after_disturbance.tray_plate")
    assert not blind_ok(t32, "hard", {})                                   # P4: only a measured run decides
    ok = {"blind": {"fixed_pull": {"runs": 5, "solved": 1}, "touch_probe": {"runs": 5, "solved": 0}}}
    assert blind_ok(t32, "hard", ok)
    bad = {"blind": {"fixed_pull": {"runs": 3, "solved": 2}}}
    assert not blind_ok(t32, "hard", bad)
    assert not blind_ok(area_task("T39_track_covered.swaps_plate"), "easy", ok)   # an analytic risk stays
    assert MAX_BLIND_RATE == 0.2


def test_standard_blind_policies_per_plugin_type():
    from dapm_bench.core.blind import blind_policies

    assert blind_policies(area_task("T32_retrieve_after_disturbance.tray_plate"), "hard") == \
        {"fixed_pull": {"policy": "fixed_pull"}}
    assert blind_policies(area_task("T39_track_covered.swaps_plate"), "easy") == \
        {f"place_{k}": {"policy": "place", "place": k} for k in range(3)}
    lean = blind_policies(area_task("T24_insert.pen_cup"), "easy")
    # the signed slip's mean (no correction) and a guess at its side (the mean magnitude, either sign)
    assert lean == {"mean": {"policy": "lean", "lean_deg": 0.0},
                    "side_plus": {"policy": "lean", "lean_deg": 36.0}, "side_minus": {"policy": "lean", "lean_deg": -36.0}}
    assert blind_policies(area_task("T11_fetch_from_closed.drawer_plate"), "easy") == {}   # P2: start facts answer


def test_a_blind_script_sets_its_policy_before_the_interpreter():
    from dapm_bench.core.oracle_script import blind_script_text

    text = blind_script_text("T32_retrieve_after_disturbance.tray_plate", {"policy": "fixed_pull"})
    assert text.index('BLIND.update({"policy": "fixed_pull"})') < text.index("# The generic oracle")
    assert text.index("def op_hook_pull") < text.index("BLIND.update")


def test_a_guessing_policy_is_rated_as_one_uniform_guess():
    from dapm_bench.core.blind import blind_rates

    runs = {f"place_{k}": {"runs": 3, "solved": s, "settings": {"policy": "place", "place": k}}
            for k, s in enumerate((1, 0, 0, 0, 0))}
    runs["fixed_pull"] = {"runs": 3, "solved": 0, "settings": {"policy": "fixed_pull"}}
    assert blind_rates(runs) == {"place": pytest.approx(1 / 15), "fixed_pull": 0.0}   # place_0 alone: 1/3


#: the largest slip the across-grasp near the marker's end was seen to hold (try_oracle, 2026-11-24: +42.3 and
#: -42.6 deg held, +44.2 deg and more fell out of the fingers)
HELD_SLIP_DEG = 42.5
#: the lean the pen cup still funnels in: the frozen oracle (no correction) solved slips of -8.7, -9.0, +9.9 and
#: -13.6 deg
FUNNEL_DEG = 13.5


def test_t24_slip_variants_cannot_pass_the_blind_rule_within_the_slip_the_grasp_holds():
    """A blind-safe span needs >= 5x the tolerance (45 deg); the grasp holds 42.5: the risk shows and keeps them out."""
    for task in ("T24_insert.pen_end",):
        a = area_task(task)
        for tier in ("easy", "hard"):
            off = a.plugins(tier, a.variants()[0])["offsets"]
            assert max(off.get("slip_deg")) <= HELD_SLIP_DEG, (task, tier)
            assert off.get("tolerance_deg") >= FUNNEL_DEG, (task, tier)
            assert blind_risks(a, tier)["mean_compensation"] > 0.2, (task, tier)


def test_a_narrowed_pen_cup_makes_the_slip_blind_safe_within_the_slip_the_grasp_holds():
    """pen_end_narrow: the pen cup narrowed (receptacle_width) so that its tolerance is at most a fifth of the slip's
    span, and the slip stays within what the grasp holds: no analytic risk."""
    a = area_task("T24_insert.pen_end_narrow")
    for tier in ("easy", "hard"):
        off = a.plugins(tier, "pen_end_narrow")["offsets"]
        lo, hi = off.get("slip_deg")
        assert hi <= HELD_SLIP_DEG and hi - lo >= 5 * off.get("tolerance_deg"), tier
        assert blind_risks(a, tier, "pen_end_narrow") == {}, tier
    easy, hard = (a.plugins(t, "pen_end_narrow")["skill"].get("receptacle_width") for t in ("easy", "hard"))
    assert 0 < hard < easy < 1.0                        # the hard tier's mouth is the narrower
