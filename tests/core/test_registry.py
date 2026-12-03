import os
import subprocess
import sys
from pathlib import Path

from dapm_bench.core import registry
from dapm_bench.core.oracle_script import script_parts

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ROOT = Path(__file__).resolve().parents[2]


def _py(code):
    env = {**os.environ, "DAPM_TEMPLATES_DIR": str(FIXTURES)}
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, env=env,
                          check=True).stdout.strip()


def test_template_tasks_join_the_registry():
    assert _py("from dapm_bench.tasks import CAPABILITY as C, is_registered as r, is_built as b; "
               "print(C['T99_fixture_fetch'], C['T99_fixture_fetch.basket'], r('T99_fixture_fetch'), "
               "b('T99_fixture_fetch.basket'))") == "act_to_perceive act_to_perceive True True"


def test_registry_import_stays_light():
    assert _py("import dapm_bench.tasks, sys; "
               "print(any(m.split('.')[0] in ('sapien', 'robotwin', 'hexashell') for m in sys.modules))") == "False"


def test_area_task_resolves_variants(monkeypatch):
    monkeypatch.setenv("DAPM_TEMPLATES_DIR", str(FIXTURES))
    registry.templates.cache_clear()
    try:
        a = registry.area_task("T99_fixture_fetch.basket")
        assert a.task == "T99_fixture_fetch.basket" and a.area == "P2"
        assert registry.is_template_task("T99_fixture_fetch") and not registry.is_template_task("T99_fixture_fetch.x")
        assert not registry.is_template_task("drawer_fetch")
    finally:
        registry.templates.cache_clear()


def test_oracle_script_for_a_template(monkeypatch):
    monkeypatch.setenv("DAPM_TEMPLATES_DIR", str(FIXTURES))
    registry.templates.cache_clear()
    try:
        parts = [p.name for p in script_parts("T99_fixture_fetch")]
        assert parts[0] == "_common.py" and parts[1] == "prim_core.py" and parts[-1] == "interpret.py"
        assert "prim_drawer.py" in parts and len(parts) == len(set(parts))
    finally:
        registry.templates.cache_clear()


def test_compare_writes_the_template_script(monkeypatch, tmp_path):
    import importlib.util
    monkeypatch.setenv("DAPM_TEMPLATES_DIR", str(FIXTURES))
    registry.templates.cache_clear()
    spec = importlib.util.spec_from_file_location("compare_t", ROOT / "experiments" / "compare.py")
    compare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare)
    oracles = tmp_path / "oracles"
    (oracles / "areas").mkdir(parents=True)
    for name in ("_common.py", "areas/prim_core.py", "areas/prim_drawer.py", "areas/interpret.py"):
        (oracles / name).write_text(f"# {name}\n")
    try:
        text = compare.oracle_script("T99_fixture_fetch", tmp_path / "job", oracles=oracles).read_text()
        assert [ln for ln in text.splitlines() if ln.startswith("#")] == \
            ["# _common.py", "# areas/prim_core.py", "# areas/prim_drawer.py", "# areas/interpret.py"]
    finally:
        registry.templates.cache_clear()
