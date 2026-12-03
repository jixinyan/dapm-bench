"""Blind-policy check: can a task be solved without looking after the start?

A blind policy is oracle cells that never look after the start: the task oracle's start cells (everything above
its ``BLIND-CUT`` line) followed by the policy's own cells, from ``dapm_bench/blind/<task>.py`` (a ``POLICIES``
dict, name -> cells). Each run is an ``oracle_frozen`` job (``experiments/compare.run_job``), so ``O()`` answers
with the start facts only. A run that died of infrastructure is rerun once and, failing again, left out.

With ``--record`` the rates go into the task's seed record next to "deletion":
``{tier: {"blind": {policy: {"runs": n, "solved": k, "seeds": {seed: bool}}}}}`` (runs of later calls merge in).

CLI::

    python -m dapm_bench.validate.blind --task close_with_item --tier easy --seeds 0 1 3 4 5 --gpu 3 \\
        --out ~/scratch/blind [--policy press --policy sweep_cw ...] [--rtf 2.0] [--record]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from . import feasible as F
from .seeds import SEEDS_DIR, update_record

ROOT = Path(__file__).resolve().parents[2]
BLIND_DIR = ROOT / "dapm_bench" / "blind"
CUT = "# BLIND-CUT"


def policies(task: str) -> dict[str, str]:
    spec = importlib.util.spec_from_file_location(f"blind_{task}", BLIND_DIR / f"{task}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.POLICIES)


def script_text(task: str, policy: str) -> str:
    """_common.py, the task oracle up to its BLIND-CUT line, then the policy's cells."""
    oracles = ROOT / "dapm_bench" / "oracles"
    oracle = (oracles / f"{task}.py").read_text()
    if CUT not in oracle:
        raise SystemExit(f"{task}'s oracle has no {CUT!r} line")
    head = oracle[:oracle.index(CUT)]
    return (oracles / "_common.py").read_text().rstrip() + "\n\n" + head.rstrip() + "\n" + policies(task)[policy]


def run(task: str, tier: str, seed: int, policy: str, gpu: str, out: Path, rtf: float = 1.0,
        job_timeout_s: float = 1500.0) -> tuple[dict, Path]:
    """One blind run: its row (success, error) and its job folder."""
    compare = F._compare()
    text = script_text(task, policy)

    def blind_script(task_, out_, oracles=None):
        path = Path(out_) / "oracle_script.py"
        path.write_text(text)
        return path

    compare.oracle_script = blind_script
    out = Path(out) / policy
    args = SimpleNamespace(out=str(out), rtf=float(rtf), record_hz=0.0, config=compare.ROOT / "third_party" /
                           "hexashell" / "config" / "benches.yml", set=[], job_timeout_s=job_timeout_s)
    job = {"task": task, "tier": tier, "seed": int(seed), "method": "oracle_frozen"}
    row = compare.run_job(job, gpu, args)
    return row, out / compare.job_name(job)


def record(task: str, tier: str, policy: str, results: dict[int, bool], path: Path | None = None) -> dict:
    path = path or SEEDS_DIR / f"{task}.json"

    def put(data: dict) -> None:
        entry = data.setdefault(tier, {"dev": [], "rejected": {}}).setdefault("blind", {}).setdefault(policy, {})
        seeds = entry.setdefault("seeds", {})
        seeds.update({str(s): bool(ok) for s, ok in results.items()})
        entry["runs"], entry["solved"] = len(seeds), sum(seeds.values())

    return update_record(path, put)[tier]["blind"][policy]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--tier", choices=("easy", "hard"), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--policy", action="append", default=None, help="default: every policy of the task")
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rtf", type=float, default=1.0)
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args(argv)
    names = args.policy or list(policies(args.task))
    for policy in names:
        results: dict[int, bool] = {}
        for seed in args.seeds:
            for attempt in range(2):
                row, job_dir = run(args.task, args.tier, seed, policy, args.gpu, args.out, args.rtf)
                infra = F.infra_failure(job_dir)
                if not infra:
                    break
                print(json.dumps({"policy": policy, "seed": seed, "infra": infra}), flush=True)
            if infra:
                continue
            results[seed] = bool(row.get("success")) and not row.get("error")
            print(json.dumps({"task": args.task, "tier": args.tier, "policy": policy, "seed": seed,
                              "solved": results[seed], "dir": str(job_dir)}), flush=True)
        line = {"task": args.task, "tier": args.tier, "policy": policy, "runs": len(results),
                "solved": sum(results.values())}
        if args.record and results:
            line["recorded"] = record(args.task, args.tier, policy, results)
        print("BLIND " + json.dumps(line), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
