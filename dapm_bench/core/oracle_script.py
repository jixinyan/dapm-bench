"""The oracle script of a template task: the shared cells, the core primitives, the primitive cells its plugins
need, then the plan interpreter (experiments/compare.py runs it with method "oracle" or "oracle_frozen")."""

from __future__ import annotations

from pathlib import Path

from .registry import area_task

ORACLES = Path(__file__).resolve().parents[1] / "oracles"


def script_parts(task: str, oracles: Path = ORACLES) -> list[Path]:
    a = area_task(task)
    needed = sorted({prim for v in a.variants() for tier in ("easy", "hard")
                     for p in a.plugins(tier, v).values() for prim in p.primitives})
    return [oracles / "_common.py", oracles / "areas" / "prim_core.py",
            *[oracles / "areas" / f"prim_{prim}.py" for prim in needed], oracles / "areas" / "interpret.py"]


def blind_script_text(task: str, settings: dict, oracles: Path = ORACLES) -> str:
    """The oracle script with a blind policy: the shared cells and primitives, a cell setting ``BLIND`` (the prims
    read it), then the interpreter. Run as an oracle_frozen job (core/blind.py ``blind_policies``)."""
    import json

    parts = script_parts(task, oracles)
    cell = "# %%\n# blind policy (dapm_bench/core/blind.py)\nBLIND.update(" + json.dumps(settings) + ")\n"
    return "\n\n".join([*(p.read_text().rstrip() for p in parts[:-1]), cell, parts[-1].read_text()])
