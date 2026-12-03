import json

from dapm_bench.validate.status import bench_status, status_markdown, tier_status

GOAL = "inserted(pen, cup) and released"


def rec(dev=(0, 1, 2), solved=None, deletion=None, recheck=None):
    solved = list(dev) if solved is None else solved
    r = {"dev": list(dev), "rejected": {}, "feasible": {str(s): "solved" for s in solved}}
    if deletion is not None:
        r["deletion"] = deletion
    if recheck is not None:
        r["recheck"] = recheck
    return r


def dels(*oks, error_at=()):
    return {str(i): ({"ok": ok, "why": "x", "error": "boom"} if i in error_at else {"ok": ok, "why": "x"})
            for i, ok in enumerate(oks)}


def ts(record, area="reason_to_act", passive=False, goal=GOAL):
    return tier_status("t", "easy", record, area, passive, goal)


def test_ready_tier():
    r = ts(rec(deletion=dels(False, False, False)))
    assert r["ready"] and r["missing"] == [] and r["dev"] == 3 and r["deletion_rate"] == 0.0


def test_unsolved_dev_seed_blocks():
    r = ts(rec(solved=[0, 1], deletion=dels(False, False, False)))
    assert "feasible" in r["missing"] and not r["ready"]


def test_p1_without_passive_check_blocks():
    r = ts(rec(recheck={"0": "ok", "1": "ok", "2": "ok"}), area="perceive_to_act", passive=False)
    assert "deletion" in r["missing"]
    ok = ts(rec(recheck={"0": "ok", "1": "ok", "2": "ok"}), area="perceive_to_act", passive=True)
    assert ok["ready"]


def test_frozen_rate_above_limit_blocks():
    r = ts(rec(deletion=dels(True, False, False)))
    assert r["deletion_rate"] == round(1 / 3, 3) and "deletion" in r["missing"]
    r5 = ts(rec(dev=(0, 1, 2, 3, 4), deletion=dels(True, False, False, False, False)))
    assert "deletion" not in r5["missing"]


def test_errored_deletion_runs_do_not_count():
    r = ts(rec(deletion=dels(False, False, False, error_at=(1,))))
    assert "deletion" in r["missing"]


def test_p2_drifted_seed_blocks():
    r = ts(rec(recheck={"0": "passive:head=97", "1": "ok", "2": "ok"}), area="act_to_perceive", passive=True)
    assert "recheck" in r["missing"]


def test_missing_tier_or_keys_tolerated():
    for record in (None, {}):
        r = ts(record)
        assert not r["ready"] and r["dev"] == 0


def test_bench_status_reads_seed_files(tmp_path):
    (tmp_path / "pen_into_cup.json").write_text(json.dumps({"easy": rec(deletion=dels(False, False, False))}))
    rows = bench_status(["pen_into_cup"], seeds_dir=tmp_path)
    assert [(r["task"], r["tier"]) for r in rows] == [("pen_into_cup", "easy"), ("pen_into_cup", "hard")]
    assert "pen_into_cup" in status_markdown(rows)
    assert rows[1]["ready"] is False
