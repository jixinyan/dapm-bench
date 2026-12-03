"""V0 over the shipped templates (dapm_bench/templates/*.yaml)."""

from dapm_bench.core import registry
from dapm_bench.core.lint import lint


def test_every_template_lints_clean():
    ts = {n: t for n, t in registry.templates().items() if not t.withheld}
    assert ts, "no templates shipped"
    assert {n: lint(t) for n, t in ts.items()} == {n: [] for n in ts}


def test_the_ports_are_registered_as_bench_tasks():
    from dapm_bench.tasks import CAPABILITY

    for name in ("T11_fetch_from_closed", "T11_fetch_from_closed.drawer_plate", "T11_fetch_from_closed.drawer_coaster"):
        assert CAPABILITY[name] == "act_to_perceive"


def test_t39_frozen_and_live_plans_lift_different_cups():
    from dapm_bench.core.registry import area_task

    for task in ("T39_track_covered.swaps_plate", "T39_track_covered.swaps_six_basket"):
        a = area_task(task)
        for tier in ("easy", "hard"):
            d = a.draft(tier, 1000)
            lift = [[s for s in a.plan(a.fake_facts(d, changed=c), d) if s.op == "lift_cover"][0]
                    for c in (False, True)]
            assert lift[0].args["cover"] != lift[1].args["cover"]
            assert [s.op for s in a.plan(a.fake_facts(d, changed=False), d)] == \
                [s.op for s in a.plan(a.fake_facts(d, changed=True), d)]


def test_t32_plan_pulls_looks_picks_places():
    from dapm_bench.core.registry import area_task

    for task in ("T32_retrieve_after_disturbance.tray_plate", "T32_retrieve_after_disturbance.tray_box"):
        a = area_task(task)
        for tier in ("easy", "hard"):
            d = a.draft(tier, 0)
            for changed in (False, True):
                assert [s.op for s in a.plan(a.fake_facts(d, changed), d)] == ["hook_pull", "look", "pick", "place"]


def test_t03_plan_only_looks_picks_places():
    from dapm_bench.core.registry import area_task

    for task in ("T03_choose_by_marking.in_drawer_plate", "T03_choose_by_marking.in_drawer_basket"):
        a = area_task(task)
        for tier in ("easy", "hard"):
            d = a.draft(tier, 1000)
            assert [s.op for s in a.plan(a.fake_facts(d, False), d)] == ["look", "pick", "place"]
            assert set(a.key_roles(d)) == {r for r in d.roles if r == "target" or r.startswith("other_")}


def test_t24_insert_reads_the_held_pen_only_after_the_change():
    from dapm_bench.core.registry import area_task

    for task in ("T24_insert.pen_cup", "T24_insert.pen_end"):
        a = area_task(task)
        for tier in ("easy", "hard"):
            d = a.draft(tier, 0)
            plans = [a.plan(a.fake_facts(d, c), d) for c in (False, True)]
            assert [s.op for s in plans[0]] == ["pick", "observe_held", "insert"]
            assert plans[0][2].args["held"] != plans[1][2].args["held"]
    a = area_task("T24_insert.pen_cup")
    assert [a.draft(t, 0).roles["receptacle"]["noun"] for t in ("easy", "hard")] == ["cup", "pen cup"]


def test_each_template_has_three_variants_two_of_them_m1_or_harder():
    from dapm_bench.core.registry import area_task

    for name, t in registry.templates().items():
        assert len(t.variants) == 3, name
        a = area_task(name)
        strengths = [a._strength(a.plugins("easy", v).values()) for v in t.variants]
        assert sum(s != "M0" for s in strengths) >= 2, (name, strengths)
