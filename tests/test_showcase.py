import json

from dapm_bench.tasks.catalog import CATALOG, DEMO, FAMILIES
from dapm_bench.tools.showcase import build_showcase, main


def _rows(tasks, ready=True):
    return [{"task": t, "tier": tier, "dev": 3, "checks": {"goal": True, "seeds": True, "feasible": ready,
                                                           "deletion": True, "recheck": True},
             "deletion_rate": None, "ready": ready, "missing": [] if ready else ["feasible"]}
            for t in tasks for tier in ("easy", "hard")]


def _page(tmp_path, tasks=None, media=None, results=None, ready=True):
    tasks = tasks or list(DEMO)
    return build_showcase(tasks, media or {}, _rows(tasks, ready), results, tmp_path).read_text()


def test_page_lists_every_task_and_family(tmp_path):
    html = _page(tmp_path)
    for t in DEMO:
        assert f'id="task-{t}"' in html
    for fid, (_, name) in FAMILIES.items():
        assert fid in html and name in html


def test_missing_media_shows_placeholder(tmp_path):
    media = {"drawer_fetch/easy": {"seed": 1, "instruction": "Get it.", "success": True}}
    html = _page(tmp_path, ["drawer_fetch", "behind_occluders"], media)
    assert "no video yet" in html and "no start sheet yet" in html


def test_instruction_is_escaped(tmp_path):
    media = {"drawer_fetch/easy": {"instruction": "put <b>x</b> & go", "goal": "a<b"}}
    html = _page(tmp_path, ["drawer_fetch"], media)
    assert "&lt;b&gt;x&lt;/b&gt; &amp; go" in html and "<b>x</b>" not in html


def test_no_external_scripts(tmp_path):
    html = _page(tmp_path)
    assert "<script src=" not in html and "http://" not in html and "https://" not in html


def test_media_relative_and_results(tmp_path):
    media = {"drawer_fetch/easy": {"render": "media/a.png", "video": "media/a.mp4", "instruction": "i"}}
    res = {"rows": [{"task": "drawer_fetch", "tier": "easy", "seed": 1, "method": "hexashell", "S": 1, "IS": 0,
                     "SP": 0.5, "T_succ": 12.5, "T_IA": 3, "N_img": 4}],
           "areas": [{"method": "hexashell", "area": "act_to_perceive", "n": 4, "IS_rate": 0.25, "ci_low": 0.05,
                      "ci_high": 0.7}]}
    html = _page(tmp_path, ["drawer_fetch"], media, res)
    assert 'src="media/a.mp4"' in html and 'poster="media/a.png"' in html and 'preload="none"' in html
    assert "hexashell" in html and "12.5" in html and "0.25" in html
    assert "hexashell" in _page(tmp_path, ["drawer_fetch"], media, res["rows"])


def test_not_ready_badge_and_cli(tmp_path):
    assert "feasible" in _page(tmp_path, ["drawer_fetch"], ready=False)
    m = tmp_path / "m.json"
    m.write_text(json.dumps({}))
    out = tmp_path / "o"
    main(["--tasks", "drawer_fetch", "--media", str(m), "--out", str(out), "--no-status"])
    assert (out / "index.html").exists()


def test_tiers_with_different_instructions_show_both(tmp_path):
    media = {"drawer_fetch/easy": {"instruction": "Fetch the item.", "goal": "g1"},
             "drawer_fetch/hard": {"instruction": "Fetch the one under the left pot.", "goal": "g2"}}
    html = _page(tmp_path, ["drawer_fetch"], media)
    assert "Fetch the item." in html and "under the left pot" in html and "g1" in html and "g2" in html
    same = {"drawer_fetch/easy": {"instruction": "Same."}, "drawer_fetch/hard": {"instruction": "Same."}}
    assert _page(tmp_path, ["drawer_fetch"], same).count("Same.") == 1


def test_media_paths_are_escaped_in_src_and_poster(tmp_path):
    media = {"drawer_fetch/easy": {"render": 'a"<b.png', "video": 'v"<.mp4'}}
    html = _page(tmp_path, ["drawer_fetch"], media)
    assert 'a"<b' not in html and 'v"<' not in html
    assert 'poster="a&quot;&lt;b.png"' in html and 'src="v&quot;&lt;.mp4"' in html


def test_non_string_missing_does_not_raise(tmp_path):
    rows = [{"task": "drawer_fetch", "tier": "easy", "ready": False, "missing": [1, None]}]
    html = build_showcase(["drawer_fetch"], {}, rows, None, tmp_path).read_text()
    assert "missing: 1, None" in html


def test_cli_points_media_into_the_manifests_folder(tmp_path):
    """media.py writes file names relative to media.json's folder; the page lives in --out."""
    out = tmp_path / "showcase"
    media_dir = out / "media"
    media_dir.mkdir(parents=True)
    (media_dir / "media.json").write_text(json.dumps({"drawer_fetch/easy": {
        "seed": 0, "render": "drawer_fetch_easy.png", "video": "drawer_fetch_easy.mp4"}}))
    main(["--tasks", "drawer_fetch", "--media", str(media_dir / "media.json"), "--out", str(out), "--no-status"])
    html = (out / "index.html").read_text()
    assert 'src="media/drawer_fetch_easy.png"' in html and 'src="media/drawer_fetch_easy.mp4"' in html
