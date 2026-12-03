import json

import pytest

from helpers import opened

pytestmark = pytest.mark.sim


def test_check_episode_on_builtin_task_is_ok():
    from dapm_bench.validate.seeds import check_episode

    with opened() as world:  # a RoboTwin task: no key information of ours, so nothing can be visible
        world.start("paused", 1.0)
        assert check_episode(world) == (True, "no key information")


def test_validate_writes_seed_file(tmp_path):
    from dapm_bench.validate.seeds import validate

    out = tmp_path / "seeds.json"
    record = validate("place_empty_cup", "easy", start=0, tries=2, need=1, out_path=out)
    data = json.loads(out.read_text())
    assert data["easy"]["dev"] == record["dev"] == [0]  # need=1: stops after the first accepted seed


def test_render_episode_writes_contact_sheet(tmp_path):
    from dapm_bench.tools.render_scenes import render_episode

    with opened() as world:
        world.start("paused", 1.0)
        png = render_episode(world, tmp_path / "sheet.png", title="place_empty_cup seed 0")
        assert png.exists() and png.stat().st_size > 10_000
        assert world.status()["sim_time"] == 0.0
