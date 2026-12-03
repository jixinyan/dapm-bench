"""Methods side by side: the benchmark's own per-episode metrics (S, IS, SP, STE, T_succ, T_IA, N_img)
for every job of one or more ``experiments/compare.py`` outputs, side by side, and a per-area macro summary.

    python experiments/table.py OUT_DIR [OUT_DIR ...] [--methods NAME ...] [--md FILE]

T* (for STE) is the live oracle's success time on the same task, tier and seed, from any of the given folders
(the Lite run has one per instance); with several, their median. Metrics come from
``dapm_bench.eval.metrics.episode_metrics``: the evaluator, unchanged. Errored jobs (no server result, or a server
error) are listed apart and never scored.
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from dapm_bench.eval.metrics import episode_metrics  # noqa: E402
from dapm_bench.tasks import V1  # noqa: E402

JOB_RE = re.compile(r"^(?P<task>.+)_(?P<tier>easy|hard)_s(?P<seed>\d+)_(?P<method>.+)$")
AREAS = ("perceive_to_act", "act_to_perceive", "perceive_while_acting", "reperceive_after_acting",
         "act_in_changing_world")


INFRA = ("ErrorDeviceLost", "ErrorInitializationFailed", "simulator server", "open failed", "gateway")


def _error(job: Path) -> str | None:
    """Why a job is not scored (an infrastructure error, eval standard section 2), or None."""
    import json

    try:
        r = json.loads((job / "server" / "result.json").read_text())
    except (OSError, ValueError) as exc:
        return f"no server result ({type(exc).__name__})"
    if r.get("error"):
        return f"server: {str(r['error']).splitlines()[0]}"
    # an agent that died of the simulator or the API: infrastructure too
    agent_errs = " ".join(" ".join(map(str, a.get("errors") or [])) for a in _agent_results(job / "agent")
                          if a.get("end") in ("error", "gateway_error"))
    if any(k in agent_errs for k in INFRA):
        return f"agent: {agent_errs.splitlines()[0][:160]}"
    return None


def _agent_results(folder: Path) -> list[dict]:
    import json

    out = []
    for path in folder.glob("**/result.json"):
        try:
            out.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            pass
    return out


def jobs(dirs: list[Path]) -> list[dict]:
    out = []
    for d in dirs:
        for job in sorted(p for p in d.iterdir() if p.is_dir()):
            m = JOB_RE.match(job.name)
            if m:
                out.append({"task": m["task"], "tier": m["tier"], "seed": int(m["seed"]), "method": m["method"],
                            "dir": job, "error": _error(job)})
    return out


def t_star(rows: list[dict]) -> dict[tuple, float]:
    times: dict[tuple, list[float]] = {}
    for r in rows:
        if r["method"] == "oracle" and not r["error"]:
            met = episode_metrics(r["dir"])
            if met["S"]:
                times.setdefault((r["task"], r["tier"], r["seed"]), []).append(float(met["T_succ"]))
    return {k: statistics.median(v) for k, v in times.items()}


def _f(v, nd=1) -> str:
    return "—" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def table(dirs: list[Path], methods: list[str] | None) -> str:
    rows = jobs(dirs)
    stars = t_star(rows)
    scored = []
    lines = ["| task | tier | seed | area | method | S | IS | SP | STE | T_succ | T* | T_IA | N_img |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    errors = []
    for r in sorted(rows, key=lambda r: (AREAS.index(V1.get(r["task"], AREAS[0])), r["task"], r["tier"], r["seed"],
                                         r["method"])):
        if methods and r["method"] not in methods:
            continue
        if r["error"]:
            errors.append(f"- {r['dir'].name}: {r['error']}")
            continue
        star = stars.get((r["task"], r["tier"], r["seed"]))
        met = episode_metrics(r["dir"], oracle_time_s=star)
        scored.append({**r, **met, "area": V1.get(r["task"], "?")})
        lines.append(f"| {r['task']} | {r['tier']} | {r['seed']} | {V1.get(r['task'], '?')[:12]} | {r['method']} | "
                     f"{met['S']} | {met['IS']} | {_f(met['SP'], 2)} | {_f(met['STE'], 2)} | {_f(met['T_succ'])} | "
                     f"{_f(star)} | {_f(met['T_IA'])} | {met['N_img']} |")
    # per area x method: macro over tasks (each task the mean of its episodes)
    lines += ["", "| area | method | n | S | IS | SP | STE |", "|---|---|---|---|---|---|---|"]
    for area in AREAS:
        for method in sorted({s["method"] for s in scored}):
            mine = [s for s in scored if s["area"] == area and s["method"] == method]
            if not mine:
                continue
            by_task: dict[str, list[dict]] = {}
            for s in mine:
                by_task.setdefault(s["task"], []).append(s)

            def macro(key):
                vals = []
                for eps in by_task.values():
                    v = [e[key] for e in eps if e[key] is not None]
                    if v:
                        vals.append(statistics.mean(v))
                return statistics.mean(vals) if vals else None

            lines.append(f"| {area} | {method} | {len(mine)} | {_f(macro('S'), 2)} | {_f(macro('IS'), 2)} | "
                         f"{_f(macro('SP'), 2)} | {_f(macro('STE'), 2)} |")
    if errors:
        lines += ["", "Errored jobs (not scored):"] + errors
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--md", type=Path)
    args = ap.parse_args(argv)
    text = table(args.dirs, args.methods)
    if args.md:
        args.md.write_text(text)
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
