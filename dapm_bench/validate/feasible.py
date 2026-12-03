"""Feasibility step of seed validation: the task's oracle (dapm_bench/oracles/<task>.py) must solve the seed in
real time with real arm motion, through the agents' own robot API.

    # debug: run the oracle on some seeds, print what happened (the seed records are not touched)
    $HEXASHELL_PY -m dapm_bench.validate.feasible --task drawer_fetch --tier easy --seeds 0 3 --gpu 2
    # validate: oracle every unchecked dev seed; rejected ones are replaced by new seeds until --need pass
    $HEXASHELL_PY -m dapm_bench.validate.feasible --task drawer_fetch --tier easy --need 3 --gpu 2 --record
    # V9 deletion check: the frozen oracle on every dev seed (or --seeds); passes if it solves <= 20% of them
    $HEXASHELL_PY -m dapm_bench.validate.feasible --task pen_into_cup --tier easy --deletion --gpu 6

Runs in the agent venv (HexaShell's client); each run starts its own server in ``$ROBOTWIN_PY``.
Writes into ``dapm_bench/seeds/<task>.json`` (with ``--record``): ``feasible`` {seed: note}, and moves seeds the
oracle could not solve from ``dev`` to ``rejected`` as ``infeasible: <why>``.

``--deletion`` (validation stage V9, design §3.3) runs the same oracle script with method ``oracle_frozen``: the
server answers every ``oracle`` call with the facts of the episode's first call, made before the robot moves
(open-loop P3, stale-belief P4, frozen-world P5 oracle). It records ``deletion`` {seed: {"ok", "why"}} in the tier
(plus ``"error"`` for a run that says nothing, e.g. one that never asked the oracle), moves no seed, and passes
when the frozen oracle solves at most 20% of the clean runs: the task needs what is perceived after the start.
P1 and P2 tasks are not run: their deletion test is V4's passive start-state check (dapm_bench/validate/seeds.py).
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from .seeds import INFRA_MARKERS, is_infra, update_record  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
SEEDS_DIR = ROOT / "dapm_bench" / "seeds"
TASKS_DIR = ROOT / "dapm_bench" / "tasks"
#: the deletion check passes when the frozen oracle solves at most this fraction of a tier's dev seeds (V9)
DELETION_MAX_RATE = 0.2
#: areas whose deletion test is the passive start-state check (V4), not a frozen oracle
START_STATE_AREAS = ("perceive_to_act", "act_to_perceive")
#: events of the oracle's episode worth showing: refused, blocked or dropping moves and closes that missed
SHOWN_EVENTS = ("goto_refused", "blocked", "dropped", "grip_missed", "error", "crash")


def mark(record: dict, seed: int, ok: bool, why: str) -> None:
    """Record the oracle's verdict on a dev seed."""
    if ok:
        record.setdefault("feasible", {})[str(seed)] = why
        return
    record["dev"] = [s for s in record.get("dev", []) if int(s) != int(seed)]
    record.setdefault("rejected", {})[str(seed)] = f"infeasible: {why}"
    for key in ("feasible", "deletion", "recheck"):      # a verdict from before a recheck no longer holds
        record.get(key, {}).pop(str(seed), None)


def job_report(job_dir: Path, tail: int = 40) -> str:
    """The oracle's log, the moves that went wrong, and the server's verdict of one job."""
    job_dir = Path(job_dir)
    lines = []
    for log in sorted(job_dir.glob("agent/*/workspace/oracle.log")):
        lines += ["-- oracle.log"] + log.read_text().splitlines()[-tail:]
    for events in sorted(job_dir.glob("agent/*/events.jsonl")):
        shown = [ln for ln in events.read_text().splitlines()
                 if any(f'"kind": "{k}' in ln for k in SHOWN_EVENTS)
                 or '"blocked": true' in ln or '"dropped": true' in ln]
        if shown:
            lines += ["-- events"] + [ln[:400] for ln in shown[-tail:]]
    result = job_dir / "server" / "result.json"
    if result.exists():
        r = json.loads(result.read_text())
        lines.append("-- server: " + json.dumps({k: r.get(k) for k in ("success", "success_time_s", "sim_time_end",
                                                                         "error", "wall_s")}))
    return "\n".join(lines)


def _why(job_dir: Path) -> str:
    log = sorted(Path(job_dir).glob("agent/*/workspace/oracle.log"))
    last = log[0].read_text().splitlines()[-3:] if log else ["no oracle.log"]
    return " | ".join(last)[:300]


def _compare():
    spec = importlib.util.spec_from_file_location("compare", ROOT / "experiments" / "compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(task: str, tier: str, seed: int, gpu: str, out: Path, method: str, job_timeout_s: float) -> tuple[dict, Path]:
    """One oracle job (method "oracle" or "oracle_frozen"): its row and its folder."""
    compare = _compare()
    # a scripted oracle calls no model: validation may run faster than real time (DAPM_VALIDATE_RTF, default 1).
    # Each command's wall-clock overhead then costs rtf times more sim time (drawer_fetch easy s0: success at 131 s
    # sim at rtf 3, 66 s at rtf 1), so use it only for solved/not-solved checks of tasks without timing (not P5),
    # never for the reference time T*.
    rtf = float(os.environ.get("DAPM_VALIDATE_RTF", "1.0"))
    args = SimpleNamespace(out=str(out), rtf=rtf, record_hz=0.0, config=compare.ROOT / "third_party" / "hexashell" /
                           "config" / "benches.yml", set=[], job_timeout_s=job_timeout_s)
    job = {"task": task, "tier": tier, "seed": int(seed), "method": method}
    row = compare.run_job(job, gpu, args)
    return row, Path(out) / compare.job_name(job)


def run_oracle(task: str, tier: str, seed: int, gpu: str, out: Path, job_timeout_s: float = 1500.0) -> tuple[bool, Path]:
    row, job_dir = _run(task, tier, seed, gpu, out, "oracle", job_timeout_s)
    return bool(row.get("success")) and not row.get("error"), job_dir


#: extra attempts at a seed whose oracle run died of infrastructure; still failing, the seed stays unchecked
INFRA_RETRIES = 2


def infra_failure(job_dir: Path) -> str | None:
    """Why an oracle job says nothing about its seed, or None. The oracle never wrote its log (the client or the
    server died first), or the server failed for a machine reason (INFRA_MARKERS)."""
    job_dir = Path(job_dir)
    try:
        error = str(json.loads((job_dir / "server" / "result.json").read_text()).get("error") or "")
    except (OSError, json.JSONDecodeError, AttributeError):
        error = ""
    if error and is_infra(error):
        return error.splitlines()[0][:300]
    if not list(job_dir.glob("agent/*/workspace/oracle.log")):
        return "no oracle.log" + (f" ({error.splitlines()[0][:200]})" if error else "")
    return None


def _more_seeds(task: str, tier: str, need: int, start: int, gpu: str) -> None:
    env = {**os.environ, "HEXA_EGL_DEVICE": gpu}
    subprocess.run([os.environ["ROBOTWIN_PY"], "-m", "dapm_bench.validate.seeds", "--task", task, "--tier", tier,
                    "--start", str(start), "--need", str(need), "--tries", "40", "--merge"], cwd=ROOT, env=env,
                   check=True)


def validate(task: str, tier: str, need: int, gpu: str, out: Path, max_rounds: int = 4,
             recheck: bool = False) -> dict:
    """Run the live oracle on the tier's dev seeds that have no verdict yet (``recheck``: on every dev seed, in the
    first round, so verdicts from before an oracle or predicate change are replaced), then search for more seeds
    until ``need`` are solved."""
    path = SEEDS_DIR / f"{task}.json"
    for round_ in range(max_rounds):
        data = json.loads(path.read_text()) if path.exists() else {}
        record = data.get(tier, {"dev": [], "rejected": {}})
        checked = set() if recheck and round_ == 0 else set(record.get("feasible", {}))
        todo = [s for s in record.get("dev", []) if str(s) not in checked]
        for seed in todo:
            for _attempt in range(1 + INFRA_RETRIES):
                ok, job_dir = run_oracle(task, tier, seed, gpu, out)
                infra = None if ok else infra_failure(job_dir)
                if not infra:
                    break
                print(json.dumps({"task": task, "tier": tier, "seed": seed, "infra": infra}), flush=True)
            if infra:
                continue          # says nothing about the seed: leave it unchecked for a later run
            why = "solved" if ok else _why(job_dir)
            # mark the verdict into the fresh record under the lock: nothing is held across oracle runs
            update_record(path, lambda d, seed=seed, ok=ok, why=why:
                          mark(d.setdefault(tier, {"dev": [], "rejected": {}}), seed, ok, why))
            print(json.dumps({"task": task, "tier": tier, "seed": seed, "feasible": ok}), flush=True)
        record = json.loads(path.read_text()).get(tier, record) if path.exists() else record
        if len(record["dev"]) >= need:
            return record
        tried = [int(s) for s in record["dev"]] + [int(s) for s in record.get("rejected", {})]
        try:
            _more_seeds(task, tier, need, max(tried, default=-1) + 1, gpu)
        except subprocess.CalledProcessError as exc:
            print(json.dumps({"task": task, "tier": tier, "seed_search_failed": exc.returncode}), flush=True)
            break
    return json.loads(path.read_text()).get(tier, {"dev": [], "rejected": {}}) if path.exists() else \
        {"dev": [], "rejected": {}}


# -- V9: the area's deletion oracle ---------------------------------------------------------------------------
def mark_deletion(record: dict, seed: int, ok: bool, why: str, error: str | None = None) -> None:
    """Record the frozen oracle's outcome on a seed (``error``: the run says nothing about deletion). Moves no seed."""
    entry = {"ok": bool(ok), "why": why}
    if error:
        entry["error"] = error
    record.setdefault("deletion", {})[str(seed)] = entry


def deletion_verdict(entries: dict) -> dict:
    """The frozen oracle's success rate over the runs without an error; the check passes when it is at most
    DELETION_MAX_RATE (no clean run: no evidence, no pass)."""
    clean = [e for e in entries.values() if not e.get("error")]
    solved = sum(bool(e.get("ok")) for e in clean)
    rate = solved / len(clean) if clean else None
    return {"runs": len(clean), "solved": solved, "errors": len(entries) - len(clean), "rate": rate,
            "pass": rate is not None and rate <= DELETION_MAX_RATE + 1e-9}


def _deletion_outcome(row: dict, job_dir: Path) -> tuple[bool, str, str | None]:
    """ok, why and (when the run says nothing about deletion) error, of one frozen-oracle job."""
    job_dir = Path(job_dir)
    try:
        result = json.loads((job_dir / "server" / "result.json").read_text())
    except (OSError, json.JSONDecodeError):
        result = {}
    events = job_dir / "server" / "events.jsonl"
    frozen = [json.loads(ln) for ln in events.read_text().splitlines() if '"oracle_frozen"' in ln] \
        if events.exists() else []
    noted = f" [{row['error']}]" if row.get("error") else ""
    if result.get("success"):
        at = f" (facts frozen at {frozen[0]['t']} s)" if frozen else ""
        return True, f"solved at {result.get('success_time_s')} s{at}{noted}", None
    if not result or result.get("error"):
        error = str(result.get("error") or row.get("error") or "no server result.json").splitlines()[0]
        return False, error, error
    if not frozen:
        return False, "the oracle never asked for its facts" + noted, "no oracle call"
    if row.get("error"):
        return False, _why(job_dir) + noted, str(row["error"])
    return False, _why(job_dir), None


def area_of(task: str) -> str:
    """The task's area, from the registry (light: no RoboTwin)."""
    from dapm_bench.tasks import CAPABILITY

    if task not in CAPABILITY:
        raise KeyError(f"unknown task {task!r}: not in dapm_bench.tasks.CAPABILITY")
    return CAPABILITY[task]


def deletion(task: str, tier: str, gpu: str, out: Path, seeds: list[int] | None = None,
             job_timeout_s: float = 1500.0) -> dict:
    """V9 for P3-P5: the frozen oracle on the tier's dev seeds (or ``seeds``), each outcome written into the seed
    record at once. P1/P2: nothing run (V4 is their deletion test), but a task of theirs without V4 fails."""
    area = area_of(task)
    if area in START_STATE_AREAS:
        if declared(task, "passive_check") is False:
            raise RuntimeError(f"{task} is {area} but sets passive_check = False: its deletion test is the passive "
                               f"start-state check (V4, dapm_bench/validate/seeds.py), which it turns off")
        print(f"==== {task} ({area}): no frozen oracle; the deletion test of P1/P2 is the passive start-state check "
              f"(V4, dapm_bench/validate/seeds.py), which chose its dev seeds", flush=True)
        return {"task": task, "tier": tier, "area": area, "applies": False, "pass": None}
    path = SEEDS_DIR / f"{task}.json"
    todo = [int(s) for s in (seeds if seeds is not None else json.loads(path.read_text())[tier]["dev"])]
    for seed in todo:
        row, job_dir = _run(task, tier, seed, gpu, out, "oracle_frozen", job_timeout_s)
        ok, why, error = _deletion_outcome(row, job_dir)
        update_record(path, lambda d, seed=seed, ok=ok, why=why, error=error:
                      mark_deletion(d.setdefault(tier, {}), seed, ok, why, error))
        print(json.dumps({"task": task, "tier": tier, "seed": seed, "frozen_oracle_solved": ok, "why": why,
                          **({"error": error} if error else {}), "dir": str(job_dir)}, ensure_ascii=False),
              flush=True)
    entries = json.loads(path.read_text())[tier].get("deletion", {})
    verdict = deletion_verdict({str(s): entries[str(s)] for s in todo if str(s) in entries})
    rate = "—" if verdict["rate"] is None else f"{verdict['rate']:.2f}"
    print(f"==== {task} {tier} ({area}) deletion check: the frozen oracle solved {verdict['solved']}/{verdict['runs']}"
          f" (rate {rate}, {verdict['errors']} errored) -> {'PASS' if verdict['pass'] else 'FAIL'}"
          f" (passes at <= {DELETION_MAX_RATE})", flush=True)
    return {"task": task, "tier": tier, "area": area, "applies": True, **verdict}


# -- a task's declarations, without RoboTwin -------------------------------------------------------------------
_MISSING = object()


def declared(task: str, attr: str, default=None):
    """A task class's attribute: from the class where RoboTwin imports, else read from its module's source."""
    if importlib.util.find_spec("sapien") is not None:
        try:
            from dapm_bench.tasks import get_task

            return getattr(get_task(task), attr, default)
        except ImportError:
            pass
    return declared_in_source(task, attr, default=default)


def declared_in_source(task: str, attr: str, *, tasks_dir: Path = TASKS_DIR, default=None):
    """``attr`` as the task class (the class whose ``name =`` is ``task``, in ``<tasks_dir>/<task>.py``) declares
    it, or inherits it from a base defined in the task package; a value that is not a literal comes back as its
    source text."""
    path = Path(tasks_dir) / f"{task}.py"
    tree = _parse(path)
    cls = next((c for c in tree.body if isinstance(c, ast.ClassDef) and _assigned(c, "name") == task), None)
    if cls is None:
        raise LookupError(f"no class with name = {task!r} in {path}")
    value = _lookup(cls, tree, path, attr, Path(tasks_dir), set())
    return default if value is _MISSING else value


def _parse(path: Path) -> ast.Module:
    return ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))


def _assigned(cls: ast.ClassDef, attr: str):
    """The value the class body assigns to ``attr`` (its last assignment), or _MISSING."""
    value = _MISSING
    for node in cls.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == attr for t in node.targets):
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == attr \
                and node.value is not None:
            value = node.value
    if value is _MISSING:
        return _MISSING
    try:
        return ast.literal_eval(value)
    except ValueError:
        return ast.unparse(value)


def _lookup(cls: ast.ClassDef, tree: ast.Module, path: Path, attr: str, tasks_dir: Path, seen: set):
    """``attr`` of ``cls``, else of the first of its bases (depth first, left to right) that has it."""
    value = _assigned(cls, attr)
    if value is not _MISSING:
        return value
    for base in cls.bases:
        name = base.id if isinstance(base, ast.Name) else base.attr if isinstance(base, ast.Attribute) else None
        found = _base_class(name, tree, path, tasks_dir) if name else None
        if found is None or (found[2], found[0].name) in seen:
            continue
        seen.add((found[2], found[0].name))
        value = _lookup(*found, attr, tasks_dir, seen)
        if value is not _MISSING:
            return value
    return _MISSING


def _package_module(node: ast.ImportFrom) -> str | None:
    """The task-package module an import reads from (``from ._cabinet import ..`` -> "_cabinet"), else None."""
    if node.level == 1 and node.module:
        return node.module
    if node.level == 0 and node.module and node.module.startswith("dapm_bench.tasks."):
        return node.module.removeprefix("dapm_bench.tasks.")
    return None


def _base_class(name: str, tree: ast.Module, path: Path, tasks_dir: Path):
    """(class, its module's tree, its file) of a base named ``name``: defined in the module or imported into it
    from the task package; None for others (RoboTwin's Base_Task)."""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node, tree, path
    for node in tree.body:
        module = _package_module(node) if isinstance(node, ast.ImportFrom) else None
        for alias in node.names if module else ():
            if (alias.asname or alias.name) != name:
                continue
            other_path = tasks_dir / f"{module}.py"
            if not other_path.exists():
                return None
            other = _parse(other_path)
            cls = next((c for c in other.body if isinstance(c, ast.ClassDef) and c.name == alias.name), None)
            return (cls, other, other_path) if cls is not None else None
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--tier", choices=("easy", "hard"), default="easy")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="debug: run these seeds, change no record")
    ap.add_argument("--need", type=int, default=3)
    ap.add_argument("--gpu", default=os.environ.get("HEXA_EGL_DEVICE", "2"))
    ap.add_argument("--out", type=Path, default=None, help="where the jobs' records go (default: a temp folder)")
    ap.add_argument("--record", action="store_true", help="validate: write the verdicts into the seed record")
    ap.add_argument("--recheck", action="store_true",
                    help="with --record: run the oracle again on dev seeds that already have a verdict "
                         "(after an oracle or predicate change)")
    ap.add_argument("--deletion", action="store_true",
                    help="V9: run the frozen oracle on the tier's dev seeds (or --seeds) and record each outcome in "
                         "the seed record's 'deletion'; exit 1 unless it solves <= 20%% (P1/P2: not run, V4 is theirs)")
    args = ap.parse_args(argv)
    out = args.out or Path(tempfile.mkdtemp(prefix=f"feasible_{args.task}_"))
    if args.deletion:
        verdict = deletion(args.task, args.tier, args.gpu, out, seeds=args.seeds)
        print(json.dumps(verdict))
        return 1 if verdict["pass"] is False else 0
    if args.seeds is not None or not args.record:
        seeds = args.seeds if args.seeds is not None else \
            json.loads((SEEDS_DIR / f"{args.task}.json").read_text())[args.tier]["dev"]
        for seed in seeds:
            ok, job_dir = run_oracle(args.task, args.tier, seed, args.gpu, out)
            print(f"==== {args.task} {args.tier} seed {seed}: {'SOLVED' if ok else 'NOT SOLVED'} ({job_dir})")
            print(job_report(job_dir), flush=True)
        return 0
    record = validate(args.task, args.tier, args.need, args.gpu, out, recheck=args.recheck)
    print(json.dumps({"task": args.task, "tier": args.tier, "dev": record["dev"],
                      "feasible": record.get("feasible", {})}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
