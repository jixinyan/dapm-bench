"""Readiness report of the bench: per task and tier, which validation checks still block it.

    python -m dapm_bench.validate.status --tasks demo [--json]

Checks per tier: ``goal`` (declared, non-empty), ``seeds`` (>= 3 dev seeds), ``feasible`` (every dev seed solved by
the oracle), ``deletion`` (P1/P2: the task keeps its passive start-state check; P3-P5: >= 3 clean frozen-oracle runs
solving <= DELETION_MAX_RATE), ``recheck`` (P1/P2: every dev seed still hides the key information; P3-P5: n/a).
Exit code 0 iff every row is ready. Light: needs no RoboTwin.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .feasible import DELETION_MAX_RATE, START_STATE_AREAS, declared
from .seeds import SEEDS_DIR

TIERS = ("easy", "hard")
MIN_DEV = 3
CHECKS = ("goal", "seeds", "feasible", "deletion", "recheck")


def tier_status(task: str, tier: str, record: dict | None, area: str, passive_check: bool, goal: str) -> dict:
    """The checks of one task tier and which of them fail."""
    record = record or {}
    dev = [str(s) for s in record.get("dev", [])]
    feasible = record.get("feasible", {})
    start_state = area in START_STATE_AREAS
    rate = None
    if start_state:
        deletion_ok = bool(passive_check)
        recheck = record.get("recheck", {})
        recheck_ok = bool(dev) and all(recheck.get(s) == "ok" for s in dev)
    else:
        clean = [e for s in dev if isinstance(e := record.get("deletion", {}).get(s), dict) and not e.get("error")]
        if clean:
            rate = round(sum(bool(e.get("ok")) for e in clean) / len(clean), 3)
        deletion_ok = len(clean) >= MIN_DEV and rate is not None and rate <= DELETION_MAX_RATE + 1e-9
        recheck_ok = True
    checks = {
        "goal": bool(goal and str(goal).strip()),
        "seeds": len(dev) >= MIN_DEV,
        "feasible": bool(dev) and all(feasible.get(s) == "solved" for s in dev),
        "deletion": deletion_ok,
        "recheck": recheck_ok,
    }
    missing = [c for c in CHECKS if not checks[c]]
    return {"task": task, "tier": tier, "dev": len(dev), "checks": checks, "deletion_rate": rate,
            "ready": not missing, "missing": missing}


def _area(task: str) -> str:
    from dapm_bench.tasks import CAPABILITY

    return CAPABILITY.get(task, "")


def bench_status(tasks: list[str], seeds_dir: Path = SEEDS_DIR) -> list[dict]:
    """One row per task and tier; the seed file of a task is read once (a missing file: no tier has seeds)."""
    rows = []
    for task in tasks:
        path = Path(seeds_dir) / f"{task}.json"
        data = json.loads(path.read_text()) if path.exists() else {}
        try:
            goal = declared(task, "goal", "") or ""
            passive = declared(task, "passive_check", True) is not False
        except (LookupError, OSError):
            goal, passive = "", False
        for tier in TIERS:
            rows.append(tier_status(task, tier, data.get(tier), _area(task), passive, goal))
    return rows


def status_markdown(rows: list[dict]) -> str:
    head = "| task | tier | dev | " + " | ".join(CHECKS) + " | frozen rate | ready |"
    lines = [head, "|" + "---|" * (len(CHECKS) + 5)]
    for r in rows:
        marks = " | ".join("yes" if r["checks"][c] else "NO" for c in CHECKS)
        rate = "-" if r["deletion_rate"] is None else f"{r['deletion_rate']:.2f}"
        lines.append(f"| {r['task']} | {r['tier']} | {r['dev']} | {marks} | {rate} | {'READY' if r['ready'] else 'no'} |")
    ready = sum(r["ready"] for r in rows)
    lines.append(f"\n{ready}/{len(rows)} tiers ready")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from dapm_bench.tasks import bench_tasks

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", nargs="+", default=["demo"])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    rows = bench_status(bench_tasks(args.tasks))
    print(json.dumps(rows, indent=2) if args.json else status_markdown(rows))
    return 0 if rows and all(r["ready"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
