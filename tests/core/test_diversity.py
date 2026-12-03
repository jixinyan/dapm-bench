import pytest

from dapm_bench.core.diversity import (DELTA_DUP, Candidate, coverage, coverage_markdown, d_fac, d_img, d_par,
                                        distance, gates, nearest, vendi)


def test_distance_basics():
    a = Candidate("a", "T", {"variant": "x", "z": 0, "distractor_models": ["m1", "m2"]}, {"p": 0.2}, None)
    b = Candidate("b", "T", {"variant": "x", "z": 1, "distractor_models": ["m1"]}, {"p": 0.6, "q": 0.1}, None)
    assert distance(a, a) == 0.0
    assert d_fac(a, b) == pytest.approx((0 + 1 + 0.5) / 3) and d_par(a, b) == pytest.approx((0.4 + 1) / 2)
    assert distance(a, b) == pytest.approx((0.4 * d_fac(a, b) + 0.3 * d_par(a, b)) / 0.7)


def test_image_term_joins_when_both_have_embeddings():
    a = Candidate("a", "T", {"z": 0}, {}, [1.0, 0.0])
    b = Candidate("b", "T", {"z": 0}, {}, [0.0, 1.0])
    assert d_img(a, b) == pytest.approx(1.0) and distance(a, b) == pytest.approx(0.3)
    assert d_img(a, Candidate("c", "T", {}, {}, None)) is None


def test_nearest_skips_itself():
    a = Candidate("a", "T", {"z": 0}, {}, None)
    assert nearest(a, [a]) == (float("inf"), None)
    assert nearest(a, [a, Candidate("b", "T", {"z": 0}, {}, None)]) == (0.0, "b")


def test_vendi_bounds():
    same = [Candidate(str(i), "T", {"z": 0}, {}, None) for i in range(4)]
    apart = [Candidate(str(i), "T", {"z": i, "variant": str(i)}, {"p": float(i % 2)}, None) for i in range(4)]
    assert vendi(same) == pytest.approx(1.0) and vendi(apart) > 2.0 and vendi([]) == 0.0


def test_gates_fail_a_one_cell_area(three_manifests, templates_fixture):
    cov = coverage(templates_fixture, three_manifests)
    g = gates(cov)
    assert cov["areas"]["P2"]["n_cell"] == 1 and cov["areas"]["P2"]["J"] is None
    assert g["areas"]["P2"]["cells"]["pass"] is False and g["areas"]["P2"]["cells"]["threshold"] == 5
    assert cov["suite"]["fetch_share"] == 1.0 and g["suite"]["fetch_share"]["pass"] is False
    assert cov["templates"]["T99@0.0.1"]["n"] == 3 and 0 < cov["templates"]["T99@0.0.1"]["vendi"] <= 3
    md = coverage_markdown(cov, g)
    assert "P2" in md and "cells" in md and "FAIL" in md


def test_asset_coverage_counts_pool_models(three_manifests, templates_fixture):
    cov = coverage(templates_fixture, three_manifests)
    item = cov["templates"]["T99@0.0.1"]["asset_coverage"]["item"]
    assert 0 < item <= 3 / 15                                # drawer_items: 7 + 3 + 2 + 4 = 16 ids, 3 used at most


def test_near_duplicates_are_counted(three_manifests, templates_fixture):
    twin = dict(three_manifests[0], id="twin")
    cov = coverage(templates_fixture, three_manifests + [twin])
    assert cov["templates"]["T99@0.0.1"]["near_duplicates"] >= 1 and DELTA_DUP == 0.15


def test_tools_coverage_reports_manifests(three_manifests, fixture_dir, tmp_path):
    import json

    from dapm_bench.tools.coverage import suite_report
    for m in three_manifests:
        (tmp_path / f"{m['id']}.json").write_text(json.dumps(m))
    text = suite_report(tmp_path, templates_dir=fixture_dir)
    assert text.startswith("# Coverage report (v1.0 gates)") and "T99@0.0.1" in text


def test_tools_coverage_gates_only_the_release_set(three_manifests, fixture_dir, tmp_path):
    import json

    from dapm_bench.tools.coverage import suite_report
    out = dict(three_manifests[2], release={"included": False, "excluded_because": ["blind: guess_rate 0.5"]})
    for m in three_manifests[:2] + [out]:
        (tmp_path / f"{m['id']}.json").write_text(json.dumps(m))
    text = suite_report(tmp_path, templates_dir=fixture_dir)
    assert "\n2 instances;" in text
    assert f"Left out of the release set: 1 ({out['task']} {out['tier']}: blind: guess_rate 0.5)" in text
