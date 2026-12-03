import json
from collections import Counter

from dapm_bench.core.generate import Verdict, generate, record_update, write_manifests
from dapm_bench.core.strata import TEST_OFFSET, attempt_of


def test_quotas_met_and_balanced(p2_area):
    rec = {}
    res = generate(p2_area, "easy", "dev", 10, lambda d: Verdict(True, embedding=[1.0, d.seed % 7, 1.0]), rec)
    sides = Counter(p2_area.stratum_of("easy", s).side for s in res.accepted)
    assert len(res.accepted) == 10 and sides == {"left": 5, "right": 5} and res.stopped is None
    variants = Counter(p2_area.stratum_of("easy", s).variant for s in res.accepted)
    assert variants == {"plate": 2, "basket": 8}                  # M0 <= 20%


def test_a_stratum_that_never_validates_is_reported_not_retried_forever(p2_area):
    res = generate(p2_area, "easy", "dev", 4,
                   lambda d: Verdict(d.stratum.side == "right", code="unreachable"), {}, max_attempts=5)
    assert res.accepted and all(p2_area.stratum_of("easy", s).side == "right" for s in res.accepted)
    assert res.exhausted and all(e["yield"] == 0.0 for e in res.exhausted)
    assert len(res.attempts) <= 4 * 5 + 4


def test_infra_faults_stop_without_rejecting(p2_area):
    rec = {}
    res = generate(p2_area, "easy", "dev", 3, lambda d: Verdict(False, code="infra", infra=True), rec)
    record_update(rec, res, p2_area, "easy", "dev")
    assert res.stopped == "infra" and rec.get("rejected", {}) == {} and rec.get("dev", []) == []


def test_identical_images_are_near_duplicates(p2_area_without_randomness):
    res = generate(p2_area_without_randomness, "easy", "dev", 2, lambda d: Verdict(True, embedding=[1.0, 0.0]), {},
                   max_attempts=3)
    assert "near_duplicate" in {a.code for a in res.attempts} and len(res.accepted) == 1


def test_resume_fills_only_what_is_missing(p2_area):
    rec = {}
    record_update(rec, generate(p2_area, "easy", "dev", 3, lambda d: Verdict(True), rec), p2_area, "easy", "dev")
    dropped = rec["dev"].pop(0)                                   # say the oracle could not solve it
    rec.setdefault("rejected", {})[str(dropped)] = "infeasible: x"
    again = generate(p2_area, "easy", "dev", 3, lambda d: Verdict(True), rec)
    assert len(again.accepted) == 1 and again.accepted[0] != dropped
    assert p2_area.stratum_of("easy", again.accepted[0]) == p2_area.stratum_of("easy", dropped)


def test_test_seeds_live_above_the_offset_and_avoid_dev(p2_area):
    res = generate(p2_area, "easy", "test", 2, lambda d: Verdict(True), {})
    assert len(res.accepted) == 2 and all(attempt_of(s) >= TEST_OFFSET for s in res.accepted)


def test_record_update_writes_what_status_and_manifests_read(p2_area):
    rec = {}
    res = generate(p2_area, "hard", "dev", 2, lambda d: Verdict(True, embedding=[0.5, 0.5], measured={"k": 1}), rec)
    record_update(rec, res, p2_area, "hard", "dev")
    s = str(rec["dev"][0])
    assert rec["template_version"] == "0.0.1" and rec["strata"][s]["variant"] in ("plate", "basket")
    assert rec["draft_sha"][s] == p2_area.draft("hard", int(s)).sha() and rec["embedding"][s] == [0.5, 0.5]
    assert rec["measured"][s] == {"k": 1}


def test_manifests_only_for_feasible_seeds(p2_area, tmp_path):
    rec = {}
    record_update(rec, generate(p2_area, "easy", "dev", 2, lambda d: Verdict(True), rec), p2_area, "easy", "dev")
    rec["feasible"] = {str(rec["dev"][0]): "solved"}
    rec["timing"] = {str(rec["dev"][0]): 120.0}
    paths = write_manifests(p2_area, "easy", "dev", rec, root=tmp_path)
    assert len(paths) == 1
    m = json.loads(paths[0].read_text())
    assert m["template"] == "T99@0.0.1" and m["area"] == "P2" and m["split"] == "dev" and m["seed"] == rec["dev"][0]
    assert m["limits"] == {"T_max_s": 600.0, "T_star_s": 120.0} and m["validation"]["V7"] == "solved"
    assert m["cell"] == {"unknown": "location", "means": "open", "decision": "fetch"} and m["tags"]["z"] is not None


def test_manifests_of_seeds_no_longer_solved_are_removed(p2_area, tmp_path):
    rec = {}
    record_update(rec, generate(p2_area, "easy", "dev", 2, lambda d: Verdict(True), rec), p2_area, "easy", "dev")
    a, b = rec["dev"][:2]
    rec["feasible"] = {str(a): "solved", str(b): "solved"}
    assert len(write_manifests(p2_area, "easy", "dev", rec, root=tmp_path)) == 2
    other_tier = tmp_path / "dev" / p2_area.task / f"{p2_area.task}-hard-7.json"
    other_tier.write_text("{}")
    rec["feasible"] = {str(a): "solved"}                         # b failed a later V7 (or a revalidation)
    paths = write_manifests(p2_area, "easy", "dev", rec, root=tmp_path)
    left = sorted(p.name for p in (tmp_path / "dev" / p2_area.task).iterdir())
    assert left == sorted([paths[0].name, other_tier.name])       # the other tier's files are not this call's


def test_manifests_say_whether_the_tier_is_in_the_release_and_why_not(p2_area, fixtures, tmp_path):
    from dapm_bench.core.areas import area_class

    rec = {}
    record_update(rec, generate(p2_area, "easy", "dev", 1, lambda d: Verdict(True), rec), p2_area, "easy", "dev")
    rec["feasible"] = {str(rec["dev"][0]): "solved"}
    m = json.loads(write_manifests(p2_area, "easy", "dev", rec, root=tmp_path)[0].read_text())
    assert m["release"] == {"included": True, "excluded_because": []}
    p5 = area_class(fixtures["P5_fixture"])                   # three cups: a guess wins 1 in 2
    rec5 = {}
    record_update(rec5, generate(p5, "easy", "dev", 1, lambda d: Verdict(True), rec5), p5, "easy", "dev")
    rec5["feasible"] = {str(rec5["dev"][0]): "solved"}
    m5 = json.loads(write_manifests(p5, "easy", "dev", rec5, root=tmp_path)[0].read_text())
    assert m5["release"] == {"included": False, "excluded_because": ["blind: guess_rate 0.5"]}


def test_manifests_list_the_tiers_unmet_checks_as_reasons_to_leave_it_out(p2_area, tmp_path):
    rec = {}
    record_update(rec, generate(p2_area, "easy", "dev", 1, lambda d: Verdict(True), rec), p2_area, "easy", "dev")
    rec["feasible"] = {str(rec["dev"][0]): "solved"}
    m = json.loads(write_manifests(p2_area, "easy", "dev", rec, root=tmp_path, unmet=("deletion",))[0].read_text())
    assert m["release"] == {"included": False, "excluded_because": ["not ready: deletion"]}


def test_a_withheld_template_leaves_its_tiers_out_of_the_release(fixture_dir, tmp_path):
    from dapm_bench.core.areas import area_class
    from dapm_bench.core.template import load_template

    (tmp_path / "t.yaml").write_text((fixture_dir / "P2_fixture.yaml").read_text() + 'withheld: "redesign pending"\n')
    area = area_class(load_template(tmp_path / "t.yaml"))
    rec = {}
    record_update(rec, generate(area, "easy", "dev", 1, lambda d: Verdict(True), rec), area, "easy", "dev")
    rec["feasible"] = {str(rec["dev"][0]): "solved"}
    m = json.loads(write_manifests(area, "easy", "dev", rec, root=tmp_path / "m")[0].read_text())
    assert m["release"] == {"included": False, "excluded_because": ["withheld: redesign pending"]}
