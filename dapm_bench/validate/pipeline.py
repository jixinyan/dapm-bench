"""The R1 validation driver for template tasks: generate and build instances, run the oracle on each, run the
area's deletion check, write the manifests. Runs in the HexaShell venv (``$HEXASHELL_PY``).

    $HEXASHELL_PY -m dapm_bench.validate.pipeline run --task T11_fetch_from_closed.drawer_plate [--tiers easy hard]
    $HEXASHELL_PY -m dapm_bench.validate.pipeline status --tasks all [--json]
    $HEXASHELL_PY -m dapm_bench.validate.pipeline compare --pairs T11_fetch_from_closed.drawer_plate=drawer_fetch \
        [--demo-seeds-dir DIR] [--demo-tasks-dir DIR]

``run``, per tier: a record written under an older template version is rebuilt first (instances --revalidate).
Then up to ``max_rounds`` rounds of: instances until ``need`` dev seeds pass their build checks ($ROBOTWIN_PY
subprocess), then V7, the oracle with real arm motion, on every dev seed without a verdict. A machine fault is
retried ``feasible.INFRA_RETRIES`` times and then leaves the seed unchecked, never rejected. After the rounds:
P1/P2 recheck their passive start-state check, P3-P5 run the frozen oracle (V9) and the standard blind policies
(core/blind.py ``blind_policies``: never looking after the start, each must solve at most 20 %); the manifests of
the solved seeds are written last. Every sim job runs inside ``gpus.job_slot()`` (cards 1/3/4, at most two jobs at once).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import hashlib
from types import SimpleNamespace

from dapm_bench.core.blind import blind_ok, blind_policies, blind_risks
from dapm_bench.core.factors import AREA_KEY
from dapm_bench.core.generate import write_manifests
from dapm_bench.core.oracle_script import blind_script_text, script_parts
from dapm_bench.core.registry import area_task, template_tasks

from . import feasible, gpus
from .seeds import SEEDS_DIR, update_record
from .status import CHECKS, TIERS, tier_status

ROOT = feasible.ROOT
JOBS_DIR = ROOT / "runs" / "r1"
START_STATE_AREAS = feasible.START_STATE_AREAS


def _record(task: str) -> dict:
    path = SEEDS_DIR / f"{task}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def oracle_sha(task: str) -> str:
    """The oracle script a template task's V7 runs (its parts' text), hashed: a verdict under another one is stale."""
    h = hashlib.sha256()
    for part in script_parts(task):
        h.update(part.read_text().encode())
    return h.hexdigest()[:16]


def _robotwin(args: list[str], gpu: str) -> int:
    cmd = [os.environ.get("ROBOTWIN_PY", sys.executable), "-m", *args]
    return subprocess.run(cmd, cwd=ROOT, env=gpus.card_env(gpu)).returncode


def instances(task: str, tier: str, need: int, gpu: str) -> int:
    """Generate and build dev instances until ``need`` pass (a RoboTwin subprocess); its return code."""
    return _robotwin(["dapm_bench.validate.instances", "--task", task, "--tier", tier, "--set", "dev",
                      "--need", str(need)], gpu)


def revalidate(task: str, tier: str, gpu: str) -> int:
    return _robotwin(["dapm_bench.validate.instances", "--task", task, "--tier", tier, "--revalidate"], gpu)


def recheck(task: str, tier: str, gpu: str) -> int:
    return _robotwin(["dapm_bench.validate.seeds", "--task", task, "--tier", tier, "--recheck"], gpu)


def _success_time(job_dir: Path) -> float | None:
    try:
        t = json.loads((Path(job_dir) / "server" / "result.json").read_text()).get("success_time_s")
    except (OSError, json.JSONDecodeError, AttributeError):
        return None
    return float(t) if t is not None else None


def final_stages(job_dir: Path) -> dict:
    """The area stages the server traced last (server/trace.jsonl), {} without a trace."""
    last = {}
    try:
        with open(Path(job_dir) / "server" / "trace.jsonl") as f:
            for line in f:
                if '"stages"' in line:
                    last = json.loads(line).get("stages", last)
    except (OSError, json.JSONDecodeError):
        pass
    return last


def oracle_job_dir(task: str, tier: str, seed: int, out) -> Path:
    """The folder of a seed's V7 job (experiments/compare.job_name)."""
    return Path(out) / feasible._compare().job_name({"task": task, "tier": tier, "seed": int(seed), "method": "oracle"})


def audit_required_stages(task: str, tier: str, out) -> list[int]:
    """Reject the tier's solved seeds whose V7 trace shows a required stage never reached (verdicts from before the
    rule, or recorded without it); the seeds rejected. A seed without its job folder here is left as it is."""
    required = area_task(task).required_stages
    rec = _record(task).get(tier, {})
    bad = {}
    for s in rec.get("dev", []):
        job = oracle_job_dir(task, tier, int(s), out)
        if rec.get("feasible", {}).get(str(s)) != "solved" or not (job / "server" / "trace.jsonl").exists():
            continue
        missing = [st for st in required if not final_stages(job).get(st)]
        if missing:
            bad[int(s)] = "solved without " + ", ".join(missing)
    if bad:
        def apply(d):
            r = d.setdefault(tier, {"dev": [], "rejected": {}})
            for seed, why in bad.items():
                r.get("feasible", {}).pop(str(seed), None)
                feasible.mark(r, seed, False, why)
        update_record(SEEDS_DIR / f"{task}.json", apply)
        print(json.dumps({"task": task, "tier": tier, "audit_rejected": bad}), flush=True)
    return sorted(bad)


def v7(task: str, tier: str, seeds, gpu: str, out) -> None:
    """The oracle on each seed, the way ``feasible.validate`` runs it: retry machine faults, leave a seed that
    keeps faulting unchecked, mark the verdict (and the solve time T*) into the fresh record under the lock. A solve
    that skipped one of the area's ``required_stages`` (P4: the change the robot's action causes) is rejected. A
    rerun under another oracle drops the seed's deletion verdict too: its frozen run was the old oracle's."""
    path = SEEDS_DIR / f"{task}.json"
    sha = oracle_sha(task)
    for seed in seeds:
        infra = None
        for _attempt in range(1 + feasible.INFRA_RETRIES):
            ok, job_dir = feasible.run_oracle(task, tier, int(seed), gpu, Path(out))
            infra = None if ok else feasible.infra_failure(job_dir)
            if not infra:
                break
            print(json.dumps({"task": task, "tier": tier, "seed": seed, "infra": infra}), flush=True)
        if infra:
            continue
        why = "solved" if ok else feasible._why(job_dir)
        missing = [st for st in area_task(task).required_stages if ok and not final_stages(job_dir).get(st)]
        if missing:                              # solved, but the area's change never happened
            ok, why = False, "solved without " + ", ".join(missing)
        t = _success_time(job_dir) if ok else None

        def apply(d, seed=seed, ok=ok, why=why, t=t):
            rec = d.setdefault(tier, {"dev": [], "rejected": {}})
            if rec.get("oracle_sha", {}).get(str(seed)) not in (None, sha):    # its frozen run was the old oracle's
                rec.get("deletion", {}).pop(str(seed), None)
            rec.get("feasible", {}).pop(str(seed), None)
            feasible.mark(rec, int(seed), ok, why)
            rec.setdefault("oracle_sha", {})[str(seed)] = sha
            if ok and t is not None:
                rec.setdefault("timing", {})[str(seed)] = t

        update_record(path, apply)
        print(json.dumps({"task": task, "tier": tier, "seed": seed, "feasible": ok}), flush=True)


def run_blind(task: str, tier: str, seed: int, settings: dict, gpu: str, out, job_timeout_s: float = 1500.0):
    """One blind run: an oracle_frozen job whose script sets the policy (core/oracle_script ``blind_script_text``);
    (solved, job folder)."""
    compare = feasible._compare()
    text = blind_script_text(task, settings)

    def script(task_, out_, oracles=None):
        path = Path(out_) / "oracle_script.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    compare.oracle_script = script
    args = SimpleNamespace(out=str(out), rtf=1.0, record_hz=0.0, config=compare.ROOT / "third_party" / "hexashell" /
                           "config" / "benches.yml", set=[], job_timeout_s=job_timeout_s)
    job = {"task": task, "tier": tier, "seed": int(seed), "method": "oracle_frozen"}
    row = compare.run_job(job, gpu, args)
    return bool(row.get("success")) and not row.get("error"), Path(out) / compare.job_name(job)


def _policies(task: str, tier: str) -> dict:
    area = area_task(task)
    return blind_policies(area, tier, task.split(".", 1)[1] if "." in task else None)


def blind_todo(task: str, tier: str, rec: dict) -> list[int]:
    """The solved dev seeds some blind policy has no verdict on under the current oracle; none when an analytic
    risk (core/blind.blind_risks) already fails the tier's blind check (no GPU spent on a settled verdict)."""
    if blind_risks(area_task(task), tier, task.split(".", 1)[1] if "." in task else None):
        return []
    sha = oracle_sha(task)
    solved = [int(s) for s in rec.get("dev", []) if rec.get("feasible", {}).get(str(s)) == "solved"]
    out = []
    for s in solved:
        for name in _policies(task, tier):
            entry = rec.get("blind", {}).get(name, {})
            if entry.get("oracle_sha") != sha or str(s) not in entry.get("seeds", {}):
                out.append(s)
                break
    return out


def blind(task: str, tier: str, seeds, gpu: str, out) -> None:
    """Each standard blind policy on each seed: a machine fault is rerun once and then left out. The rates go into
    the record next to "deletion": {tier: {"blind": {policy: {"runs", "solved", "seeds", "oracle_sha",
    "settings"}}}} (the demo's validate/blind.py format, plus the oracle and the policy's settings). A policy that
    already has a verdict on a seed under the current oracle is not run on it again."""
    path = SEEDS_DIR / f"{task}.json"
    sha = oracle_sha(task)
    done = _record(task).get(tier, {}).get("blind", {})
    for name, settings in _policies(task, tier).items():
        have = done.get(name, {}).get("seeds", {}) if done.get(name, {}).get("oracle_sha") == sha else {}
        results = {}
        for seed in [s for s in seeds if str(s) not in have]:
            for _attempt in range(2):
                ok, job_dir = run_blind(task, tier, int(seed), settings, gpu, Path(out) / "blind" / name)
                infra = None if ok else feasible.infra_failure(job_dir)
                if not infra:
                    results[str(seed)] = bool(ok)
                    break
                print(json.dumps({"task": task, "tier": tier, "seed": seed, "blind": name, "infra": infra}),
                      flush=True)
            print(json.dumps({"task": task, "tier": tier, "seed": seed, "blind": name,
                              "solved": results.get(str(seed))}), flush=True)

        def put(d, name=name, settings=settings, results=results):
            entry = d.setdefault(tier, {"dev": [], "rejected": {}}).setdefault("blind", {}).setdefault(name, {})
            if entry.get("oracle_sha") != sha:
                entry["seeds"] = {}
            entry.setdefault("seeds", {}).update(results)
            entry.update(runs=len(entry["seeds"]), solved=sum(entry["seeds"].values()), oracle_sha=sha,
                         settings=settings)

        update_record(path, put)


def _clean_deletion(entry) -> bool:
    return isinstance(entry, dict) and not entry.get("error")


def run(task: str, tiers=TIERS, need: int = 3, out=None, max_rounds: int = 4) -> dict:
    area = area_task(task)
    area_key = AREA_KEY[area.template.area]
    out = Path(out) if out else JOBS_DIR
    summary = {}
    for tier in tiers:
        rec = _record(task).get(tier, {})
        if rec.get("template_version") not in (None, area.template.version):
            with gpus.job_slot() as gpu:
                revalidate(task, tier, gpu)
        if area.required_stages:
            audit_required_stages(task, tier, out)
        for _round in range(max_rounds):
            rec = _record(task).get(tier, {})
            if len(rec.get("dev", [])) < need:
                with gpus.job_slot() as gpu:
                    rc = instances(task, tier, need, gpu)
                if rc:
                    print(json.dumps({"task": task, "tier": tier, "instances_failed": rc}), flush=True)
                    break
                rec = _record(task).get(tier, {})
            sha, ran = oracle_sha(task), rec.get("oracle_sha", {})
            todo = [int(s) for s in rec.get("dev", []) if str(s) not in rec.get("feasible", {})
                    or ran.get(str(s), sha) != sha]                 # a verdict under another oracle is stale
            for seed in todo:
                with gpus.job_slot() as gpu:
                    v7(task, tier, [seed], gpu, out)
            rec = _record(task).get(tier, {})
            solved = [s for s in rec.get("dev", []) if rec.get("feasible", {}).get(str(s)) == "solved"]
            if len(solved) >= need:
                break
        rec = _record(task).get(tier, {})
        dev = [int(s) for s in rec.get("dev", [])]
        if area_key in START_STATE_AREAS:
            with gpus.job_slot() as gpu:
                recheck(task, tier, gpu)
        else:
            todo = [s for s in dev if not _clean_deletion(rec.get("deletion", {}).get(str(s)))]
            if todo:
                with gpus.job_slot() as gpu:
                    feasible.deletion(task, tier, gpu, out, seeds=todo)
            todo = blind_todo(task, tier, _record(task).get(tier, {}))
            if todo:
                with gpus.job_slot() as gpu:
                    blind(task, tier, todo, gpu, out)
        rec = _record(task).get(tier, {})
        _write_tier_manifests(task, area, tier, rec)
        summary[tier] = rec
    return summary


def _write_tier_manifests(task: str, area, tier: str, rec: dict) -> None:
    unmet = [c for c in _status_row(task, tier, rec)["missing"] if c != "blind"]   # blind: release_status's own
    write_manifests(area, tier, "dev", rec, unmet=unmet)


#: per-seed verdicts a dropped seed loses
SEED_KEYED = ("feasible", "timing", "deletion", "oracle_sha", "recheck", "draft_sha", "embedding", "measured")


def drop_seeds(task: str, tier: str, seeds, why: str) -> None:
    """Take seeds out of a tier's dev/test sets as rejected ("dropped: <why>"), with every verdict they had (their
    blind runs too), and write the tier's manifests again: for a rule that their scenes break (the next run fills
    the strata with new seeds)."""
    gone = {str(int(s)) for s in seeds}

    def apply(data):
        rec = data.setdefault(tier, {})
        for k in ("dev", "test"):
            if k in rec:
                rec[k] = [s for s in rec[k] if str(s) not in gone]
        for s in gone:
            rec.setdefault("rejected", {})[s] = f"dropped: {why}"
        for k in SEED_KEYED:
            for s in gone:
                rec.get(k, {}).pop(s, None)
        for entry in rec.get("blind", {}).values():
            kept = {s: v for s, v in entry.get("seeds", {}).items() if s not in gone}
            entry.update(seeds=kept, runs=len(kept), solved=sum(bool(v) for v in kept.values()))
    update_record(SEEDS_DIR / f"{task}.json", apply)
    rewrite_manifests(task, (tier,))


def rewrite_manifests(task: str, tiers=TIERS) -> None:
    """Write a task's dev manifests again from its record as it stands (no simulator): after a change to the
    release rules or a template's ``withheld``."""
    area = area_task(task)
    for tier in tiers:
        _write_tier_manifests(task, area, tier, _record(task).get(tier, {}))


def _status_row(task: str, tier: str, rec: dict | None) -> dict:
    area = area_task(task)
    rec = rec or {}
    dev = rec.get("dev", [])
    goal = str(area.goal(area.draft(tier, int(dev[0]) if dev else 0)))
    row = tier_status(task, tier, rec, AREA_KEY[area.template.area], True, goal)
    row["checks"]["version"] = rec.get("template_version") == area.template.version
    row["checks"]["blind"] = blind_ok(area, tier, rec)
    row["blind_risks"] = blind_risks(area, tier)
    row["missing"] = [c for c, ok in row["checks"].items() if not ok]
    row["ready"] = not row["missing"]
    row["withheld"] = area.template.withheld
    return row


def template_status(tasks) -> list[dict]:
    """Per template task and tier: the demo tasks' checks (status.tier_status) plus ``version``."""
    rows = []
    for task in tasks:
        data = _record(task)
        rows += [_status_row(task, tier, data.get(tier)) for tier in TIERS]
    return rows


def template_markdown(rows: list[dict]) -> str:
    checks = (*CHECKS, "version", "blind")
    lines = ["| task | tier | dev | " + " | ".join(checks) + " | frozen rate | ready |",
             "|" + "---|" * (len(checks) + 5)]
    for r in rows:
        marks = " | ".join("yes" if r["checks"][c] else "NO" for c in checks)
        rate = "-" if r["deletion_rate"] is None else f"{r['deletion_rate']:.2f}"
        ready = ("READY" if r["ready"] else "no") + (" (withheld)" if r.get("withheld") else "")
        lines.append(f"| {r['task']} | {r['tier']} | {r['dev']} | {marks} | {rate} | {ready} |")
    held = sum(bool(r.get("withheld")) for r in rows)
    lines.append(f"\n{sum(r['ready'] for r in rows)}/{len(rows)} tiers ready" + (f", {held} withheld from the release"
                                                                                 if held else ""))
    return "\n".join(lines)


def _demo_rows(task: str, seeds_dir: Path, tasks_dir: Path) -> list[dict]:
    from dapm_bench.tasks import CAPABILITY

    path = Path(seeds_dir) / f"{task}.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    try:
        goal = feasible.declared_in_source(task, "goal", tasks_dir=tasks_dir, default="") or ""
        passive = feasible.declared_in_source(task, "passive_check", tasks_dir=tasks_dir, default=True) is not False
    except (LookupError, OSError):
        goal, passive = "", False
    return [tier_status(task, tier, data.get(tier), CAPABILITY.get(task, ""), passive, goal) for tier in TIERS]


def compare_ports(pairs: dict, demo_seeds_dir=SEEDS_DIR, demo_tasks_dir=feasible.TASKS_DIR) -> list[dict]:
    """Each port's rows beside its demo task's rows, per tier; ``same`` when both are ready."""
    rows = []
    for port, demo in pairs.items():
        mine = template_status([port])
        theirs = _demo_rows(demo, Path(demo_seeds_dir), Path(demo_tasks_dir))
        for p, d in zip(mine, theirs):
            rows.append({"tier": p["tier"], "port_task": port, "demo_task": demo, "port": p, "demo": d,
                         "same": p["ready"] and d["ready"]})
    return rows


def compare_markdown(rows: list[dict]) -> str:
    lines = ["| port | demo | tier | port ready | demo ready | port missing | demo missing |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['port_task']} | {r['demo_task']} | {r['tier']} | {r['port']['ready']} | "
                     f"{r['demo']['ready']} | {', '.join(r['port']['missing']) or '-'} | "
                     f"{', '.join(r['demo']['missing']) or '-'} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--task", required=True)
    p_run.add_argument("--tiers", nargs="+", default=list(TIERS), choices=TIERS)
    p_run.add_argument("--need", type=int, default=3)
    p_run.add_argument("--out", type=Path, default=None)
    p_run.add_argument("--max-rounds", type=int, default=4)
    p_st = sub.add_parser("status")
    p_st.add_argument("--tasks", nargs="+", default=["all"])
    p_st.add_argument("--json", action="store_true")
    p_man = sub.add_parser("manifests", help="write the tasks' dev manifests again from their records (no sim)")
    p_man.add_argument("--tasks", nargs="+", default=["all"])
    p_drop = sub.add_parser("drop", help="take seeds out of a tier's sets as rejected, with their verdicts")
    p_drop.add_argument("--task", required=True)
    p_drop.add_argument("--tier", required=True, choices=TIERS)
    p_drop.add_argument("--seeds", nargs="+", type=int, required=True)
    p_drop.add_argument("--why", required=True)
    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--pairs", nargs="+", required=True, help="PORT=DEMO")
    p_cmp.add_argument("--demo-seeds-dir", type=Path, default=SEEDS_DIR)
    p_cmp.add_argument("--demo-tasks-dir", type=Path, default=feasible.TASKS_DIR)
    p_cmp.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.cmd == "run":
        res = run(args.task, tiers=tuple(args.tiers), need=args.need, out=args.out, max_rounds=args.max_rounds)
        print(json.dumps({t: {"dev": r.get("dev", []), "feasible": r.get("feasible", {})} for t, r in res.items()}))
        return 0
    if args.cmd == "drop":
        drop_seeds(args.task, args.tier, args.seeds, args.why)
        return 0
    if args.cmd == "manifests":
        for task in sorted(t for t in template_tasks() if "." in t) if args.tasks == ["all"] else args.tasks:
            rewrite_manifests(task)
        return 0
    if args.cmd == "status":
        tasks = sorted(t for t in template_tasks() if "." in t) if args.tasks == ["all"] else args.tasks
        rows = template_status(tasks)
        print(json.dumps(rows, indent=1) if args.json else template_markdown(rows))
        return 0 if all(r["ready"] for r in rows) else 1
    pairs = dict(p.split("=", 1) for p in args.pairs)
    rows = compare_ports(pairs, demo_seeds_dir=args.demo_seeds_dir, demo_tasks_dir=args.demo_tasks_dir)
    print(json.dumps(rows, indent=1) if args.json else compare_markdown(rows))
    return 0 if all(r["same"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
