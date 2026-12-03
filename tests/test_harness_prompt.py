import importlib
from pathlib import Path

import pytest

from dapm_bench.harness.hexa import PROMPTS, REALTIME_RULE, hexashell_root, register_bench, realtime_prompt_dir

STILL = "the simulation\n  stands still while you think"


@pytest.fixture
def P():
    from hexashell.benches.robotwin import protocol

    yield protocol
    protocol.eval_list.cache_clear()
    protocol.seed_list.cache_clear()
    importlib.reload(protocol)


def test_register_bench_patches_tables(P):
    register_bench(["find_in_bins"], {"find_in_bins": [3, 4]}, {"find_in_bins": 600.0})
    assert P.check_task("find_in_bins") == "find_in_bins"
    assert P.step_limit("find_in_bins") == 3000
    assert P.seeds("find_in_bins", "learn") == [3, 4]
    P.check_seed("find_in_bins", 3)  # a development seed: accepted
    assert "adjust_bottle" in P.tasks()  # RoboTwin's own tasks stay


def test_register_bench_rounds_step_limit_up(P):
    register_bench(["t"], {"t": []}, {"t": 0.3})
    assert P.step_limit("t") == 2


def test_original_rule_text_is_what_we_replace():
    from conftest import HEXASHELL

    text = (HEXASHELL / "prompts" / "robotwin" / "01_rules.md").read_text(encoding="utf-8")
    assert STILL in text


def test_realtime_prompt_dir(tmp_path):
    out = realtime_prompt_dir(tmp_path)
    assert out.is_absolute() and out.is_dir()
    rules = (out / "01_rules.md").read_text(encoding="utf-8")
    assert STILL not in rules and REALTIME_RULE in rules
    names = sorted(p.name for p in out.glob("*.md"))
    assert names[-1] == "98_realtime.md" and "02_world.rgb.md" in names
    first_line = (out / "98_realtime.md").read_text(encoding="utf-8").splitlines()[0]
    assert first_line.startswith("#")


def test_extra_files_go_on_top(tmp_path):
    """An agent built on the harness adds its own prompt files; the single-agent baseline adds none."""
    mine = tmp_path / "mine.md"
    mine.write_text("# Mine\n", encoding="utf-8")
    out = realtime_prompt_dir(tmp_path / "p", {"99_mine.md": mine})
    names = sorted(p.name for p in out.glob("*.md"))
    assert names[-2:] == ["98_realtime.md", "99_mine.md"]
    assert not (realtime_prompt_dir(tmp_path / "q") / "99_mine.md").exists()


def test_hexashell_is_found_where_python_imports_it():
    """Its prompts and config sit beside the package, in whatever checkout Python imports it from."""
    import hexashell

    root = hexashell_root()
    assert (root / "hexashell").resolve() == Path(hexashell.__file__).resolve().parent
    assert (root / "prompts" / "robotwin" / "01_rules.md").is_file() and (root / "config" / "benches.yml").is_file()


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_realtime_prompt_has_no_paused_world_advice(tmp_path):
    """In real time thinking costs simulated time and time binds before replies do: none of HexaShell's
    paused-world advice may stay."""
    out = realtime_prompt_dir(tmp_path)
    text = _flat("\n".join(p.read_text(encoding="utf-8") for p in out.glob("*.md")))
    for paused in ("Thinking, looking and measuring use none", "the number of replies is the tighter limit",
                   "Replies are the scarce resource", "the step budget is rarely the limit",
                   "one step is one command to the arms"):
        assert paused not in text, paused
    rules = _flat((out / "01_rules.md").read_text(encoding="utf-8"))
    assert "keeps running while you think" in rules and "one step is 0.2 s of simulated time" in rules


@pytest.mark.parametrize("realtime", [True, False])
def test_prompt_states_the_bench_resolution(tmp_path, realtime):
    """Our cameras are 640 x 480 (RoboTwin's Large_D435); HexaShell's prompt says 320 x 240."""
    out = realtime_prompt_dir(tmp_path, realtime=realtime)
    text = _flat("\n".join(p.read_text(encoding="utf-8") for p in out.glob("*.md")))
    assert "320 x 240" not in text and "(240, 320, 3)" not in text
    assert "640 x 480" in text and "(480, 640, 3)" in text
    assert ("stands still while you think" in text) is (not realtime)




#: what the shared real-time note was when the baseline was run
REALTIME_SHA256 = "8a93fb08d4f2e63b6e6f04136efcef1426e0adbed0667dabbc5ae8ce9d51ed0d"


def test_realtime_note_unchanged():
    import hashlib

    assert hashlib.sha256((PROMPTS / "realtime.md").read_bytes()).hexdigest() == REALTIME_SHA256
