"""Demo coverage report: which families and (unknown x means x decision) cells a task set covers.

``python -m dapm_bench.tools.coverage --tasks demo`` prints a markdown table. Pure data, no SAPIEN.
``python -m dapm_bench.tools.coverage --manifests DIR`` prints the suite report of generated instances (design
§6.5) with the §6.6 release gates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dapm_bench.tasks import AREAS, bench_tasks
from dapm_bench.tasks.catalog import CATALOG, FAMILIES


def coverage(tasks) -> dict:
    families: dict[str, list[str]] = {fid: [] for fid in FAMILIES}
    cells: dict[str, set[str]] = {a: set() for a in AREAS}
    for t in tasks:
        info = CATALOG[t]
        families[info.family].append(t)
        cells[info.area].add(f"{info.unknown} × {info.means} × {info.decision}")
    return {
        "families": families,
        "cells": {a: sorted(c) for a, c in cells.items()},
        "missing_families": [fid for fid, ts in families.items() if not ts],
    }


def coverage_markdown(cov: dict) -> str:
    lines = ["| Family | Area | Name | Tasks |", "|---|---|---|---|"]
    for fid, tasks in cov["families"].items():
        area, name = FAMILIES[fid]
        lines.append(f"| {fid} | {area} | {name} | {', '.join(tasks) if tasks else '(none)'} |")
    lines += ["", "Cells (unknown × means × decision):"]
    for area, cells in cov["cells"].items():
        lines.append(f"- {area} ({len(cells)}): " + "; ".join(cells))
    if cov["missing_families"]:
        lines += ["", "Missing families: " + ", ".join(cov["missing_families"])]
    return "\n".join(lines)


def suite_report(directory: Path, templates_dir: Path | None = None) -> str:
    """The §6.5 coverage report and §6.6 gates of the release set among the manifests under ``directory`` (every
    ``*.json``); a manifest whose ``release`` says it is left out is only listed (with why), per task tier."""
    from dapm_bench.core import diversity
    from dapm_bench.core.template import TEMPLATES_DIR, load_all

    manifests = [json.loads(p.read_text()) for p in sorted(Path(directory).rglob("*.json"))]
    kept = [m for m in manifests if m.get("release", {}).get("included", True)]
    left: dict[str, list[str]] = {}
    for m in manifests:
        if m not in kept:
            left.setdefault(f"{m['task']} {m['tier']}", m["release"].get("excluded_because", []))
    cov = diversity.coverage(load_all(templates_dir or TEMPLATES_DIR), kept)
    text = diversity.coverage_markdown(cov, diversity.gates(cov))
    if left:
        text += (f"\n\nLeft out of the release set: {len(manifests) - len(kept)} ("
                 + "; ".join(f"{k}: {', '.join(v)}" for k, v in sorted(left.items())) + ")")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", nargs="+", default=["demo"], help="task names, or demo / bench_v1")
    ap.add_argument("--manifests", type=Path, default=None,
                    help="a manifests directory: the suite coverage report and the §6.6 release gates instead")
    args = ap.parse_args()
    if args.manifests is not None:
        print(suite_report(args.manifests))
        return
    print(coverage_markdown(coverage(bench_tasks(args.tasks))))


if __name__ == "__main__":
    main()
