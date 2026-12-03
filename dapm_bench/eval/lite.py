"""Lite baseline results: per-episode rows from a compare output directory and a per method x area IS summary.

``python -m dapm_bench.eval.lite <compare_out> --out results.json`` writes ``{"rows": [...], "areas": [...]}``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from dapm_bench.eval.metrics import episode_metrics
from dapm_bench.eval.stats import macro_by_area, wilson
from dapm_bench.tasks import V1

#: job directory name written by experiments/compare.py ``job_name``: ``{task}_{tier}_s{seed}_{method}``
JOB_RE = re.compile(r"^(?P<task>.+)_(?P<tier>easy|hard)_s(?P<seed>\d+)_(?P<method>.+)$")
FIELDS = ("S", "IS", "SP", "T_succ", "T_IA", "N_img")


def lite_results(compare_out: Path) -> list[dict]:
    """One row per job directory. A job with no server result, or with a server ``error``, is an infrastructure
    error (eval standard section 2): it gets ``error`` and ``S``/``IS`` None, and is never scored."""
    rows = []
    for d in sorted(Path(compare_out).iterdir()):
        m = JOB_RE.match(d.name)
        if not m or not d.is_dir():
            continue
        row = {"task": m["task"], "tier": m["tier"], "seed": int(m["seed"]), "method": m["method"]}
        res = d / "server" / "result.json"
        error = None
        try:
            r = json.loads(res.read_text())
            if r.get("error"):
                error = f"server: {str(r['error']).splitlines()[0]}"
        except (OSError, json.JSONDecodeError) as exc:
            error = f"no server result.json ({type(exc).__name__})"
        if error:
            rows.append({**row, **{k: None for k in FIELDS}, "error": error})
        else:
            met = episode_metrics(d)
            rows.append({**row, **{k: met[k] for k in FIELDS}})
    return rows


def area_summary(rows: list[dict]) -> list[dict]:
    """Per method x area: macro IS rate over the area's tasks, Wilson interval over its episodes (n).
    Errored rows are left out of the rate and n and counted in ``n_errors``."""
    out = []
    for method in sorted({r["method"] for r in rows}):
        mine = [r for r in rows if r["method"] == method]
        ok = [r for r in mine if not r.get("error") and r.get("IS") is not None]
        macro = macro_by_area(ok, "IS", V1)
        errs: dict[str, int] = {}
        for r in mine:
            if r.get("error") and r["task"] in V1:
                errs[V1[r["task"]]] = errs.get(V1[r["task"]], 0) + 1
        for area in sorted(set(macro) | set(errs)):
            v = macro.get(area)
            if v is None:
                out.append({"method": method, "area": area, "n": 0, "n_errors": errs[area], "IS_rate": None,
                            "ci_low": None, "ci_high": None})
                continue
            k = sum(int(r["IS"]) for r in ok if V1.get(r["task"]) == area)
            lo, hi = wilson(k, v["n"])
            # IS_rate is the macro mean over tasks; the Wilson interval is over pooled episodes, so it is
            # approximate when tasks have unequal episode counts.
            out.append({"method": method, "area": area, "n": v["n"], "n_errors": errs.get(area, 0),
                        "IS_rate": v["mean"], "ci_low": lo, "ci_high": hi})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("compare_out", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    rows = lite_results(args.compare_out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": rows, "areas": area_summary(rows)}, indent=1))
    n_err = sum(1 for r in rows if r.get("error"))
    print(f"{len(rows)} rows ({n_err} errored jobs) -> {args.out}")


if __name__ == "__main__":
    main()
