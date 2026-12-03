"""One oracle job of a template task with some primitive cells replaced, recorded nowhere: an experiment that leaves
the seed records and the running pipelines' oracle alone. Runs in the HexaShell venv, inside a GPU slot.

    $HEXASHELL_PY scripts/r1/try_oracle.py T11_fetch_from_closed.drawer_basket easy 20006 ~/scratch/try \\
        --cell areas/prim_drawer.py=/tmp/prim_drawer.py [--method oracle_frozen]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from dapm_bench.core.oracle_script import script_parts
from dapm_bench.validate import feasible, gpus


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("task")
    ap.add_argument("tier")
    ap.add_argument("seed", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cell", action="append", default=[], help="areas/<file>=<replacement path>")
    ap.add_argument("--method", default="oracle", choices=("oracle", "oracle_frozen"))
    args = ap.parse_args()
    repl = dict(c.split("=", 1) for c in args.cell)
    texts = []
    for part in script_parts(args.task):
        key = f"{part.parent.name}/{part.name}"
        texts.append((Path(repl.pop(key)).read_text() if key in repl else part.read_text()).rstrip())
    if repl:
        raise SystemExit(f"not a part of {args.task}'s script: {sorted(repl)}")
    text = "\n\n".join(texts) + "\n"
    compare = feasible._compare()

    def script(task_, out_, oracles=None):
        path = Path(out_) / "oracle_script.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    compare.oracle_script = script
    job = {"task": args.task, "tier": args.tier, "seed": args.seed, "method": args.method}
    run = SimpleNamespace(out=str(args.out), rtf=1.0, record_hz=0.0, set=[], job_timeout_s=1500.0,
                          config=compare.ROOT / "third_party" / "hexashell" / "config" / "benches.yml")
    with gpus.job_slot() as gpu:
        row = compare.run_job(job, gpu, run)
    print(json.dumps({"success": row.get("success"), "error": row.get("error"),
                      "dir": str(args.out / compare.job_name(job))}), flush=True)


if __name__ == "__main__":
    main()
