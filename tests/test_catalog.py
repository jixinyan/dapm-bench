from dapm_bench.tasks import V1, bench_tasks
from dapm_bench.tasks.catalog import CATALOG, DEFERRED, DEMO, FAMILIES, PLANNED
from dapm_bench.tools.coverage import coverage, coverage_markdown


def test_every_family_but_f3_3_has_a_demo_task():
    # close_with_item, F3.3's only task, failed the deletion test (frozen oracle 2/4 easy, 1/4 hard) and is deferred
    assert len(FAMILIES) == 14
    assert coverage(DEMO)["missing_families"] == ["F3.3"]


def test_catalog_area_matches_registry():
    for t in DEMO:
        info = CATALOG[t]
        assert info.area == V1[t]
        assert info.family in FAMILIES and FAMILIES[info.family][0] == info.area


def test_demo_v0_1_has_4_to_5_tasks_per_area_except_p3_and_excludes_planned_and_deferred():
    assert len(DEMO) == 22 and "close_with_item" in DEFERRED
    per_area = {}
    for t in DEMO:
        per_area[CATALOG[t].area] = per_area.get(CATALOG[t].area, 0) + 1
    p3 = CATALOG["pen_into_cup"].area
    assert len(per_area) == 5 and per_area[p3] == 3, per_area
    assert all(4 <= n <= 5 for a, n in per_area.items() if a != p3), per_area
    assert set(DEFERRED) <= set(CATALOG)
    assert set(DEMO).isdisjoint(PLANNED) and set(DEMO).isdisjoint(DEFERRED)
    assert set(DEMO) | set(DEFERRED) | set(PLANNED) == set(V1)


def test_bench_tasks_expands_demo():
    assert bench_tasks(["demo"]) == list(DEMO)


def test_coverage_markdown_lists_each_family():
    md = coverage_markdown(coverage(DEMO))
    for fid in FAMILIES:
        assert fid in md
    for t in DEMO:
        assert t in md
