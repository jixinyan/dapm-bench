"""Agents on the benchmark, one episode per job, several at once.

    python experiments/compare.py --tasks demo --tiers easy hard --seeds-per 3 --methods hexashell mine \
        --agent "mine=python my_agent.py --socket {socket} --task {task} --seed {seed} --tier {tier} --out {out}" \
        --gpus 0,1 --parallel 6 --out results/<name> [--record-hz 0] [--state-hz 0] [--config FILE]

Each job gets a GPU (HEXA_EGL_DEVICE) and its own server (``--mode paused`` for ``hexashell_paused``, else
realtime), then its client; its row goes to ``rows.jsonl`` as soon as both have ended (a rerun skips the jobs
already there). At the end: ``summary.md`` and ``summary.csv``.

Built in: ``hexashell``, one HexaShell agent through the harness (``dapm_bench.harness.run_single``), and
``hexashell_paused``, the same in a world that stands still while it thinks; ``oracle`` and ``oracle_frozen``, the
task's scripted oracle (dapm_bench/oracles/<task>.py), whose frozen variant's server answers every ``oracle`` call
with the facts of the first (the P3-P5 deletion oracle). Any other agent is named with ``--agent NAME=CMD``
(``--agent-cmd CMD`` names it ``custom``). Runs from the agent venv; the server's Python is ``$ROBOTWIN_PY``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shlex
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from dapm_bench.harness.records import agent_results, tokens  # noqa: E402

SEEDS_DIR = ROOT / "dapm_bench" / "seeds"
#: the methods built in; any other agent is named on the command line (--agent NAME=CMD)
BUILTIN = ("hexashell", "hexashell_paused", "oracle", "oracle_frozen")
#: an agent's command fields, filled in per job (docs/evaluate-your-agent.md)
AGENT_CMD_FIELDS = ("socket", "task", "seed", "tier", "out")
#: the feasibility solvers: a scripted agent per task that knows the true poses (method "oracle")
ORACLES = ROOT / "dapm_bench" / "oracles"
#: the methods that run a task's oracle script, and the server flag each needs: "oracle_frozen" is the same script
#: whose privileged facts stay those of its first call (the P3-P5 deletion oracle, design §3.3, V9)
ORACLE_METHODS = {"oracle": "--oracle", "oracle_frozen": "--oracle-frozen"}
#: turns an oracle may take (its cells, then finish)
ORACLE_TURNS = 40
COLUMNS = ("task", "tier", "method", "success", "success_time_med_s", "wall_med_s", "replies_med", "messages_med",
           "lagged", "errors", "frozen_med_s", "tokens_med_k", "gateway_lost_med_s")
HEAD = ["task", "tier", "method", "success", "success time (sim s, median)", "wall (s, median)", "replies (median)",
        "messages (median)", "lagged", "errors", "frozen (s, median)", "tokens (k, median)", "API lost (s, median)"]


# -- the summary -------------------------------------------------------------------------------------------
def _median(values) -> float | None:
    values = [float(v) for v in values if v is not None]
    return statistics.median(values) if values else None


def _fmt(v) -> str:
    return "—" if v is None else f"{v:.1f}"


def groups(rows: list[dict]) -> list[dict]:
    """One line per task x tier x method: tasks as they first appear, then easy before hard, then methods as they
    first appear.
    Success counts and medians are over the runs without an error; ``errors`` counts the others."""
    out: dict[tuple, list[dict]] = {}
    for r in rows:
        out.setdefault((r["task"], r["tier"], r["method"]), []).append(r)
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    order = sorted(out, key=lambda k: (tasks.index(k[0]), ("easy", "hard").index(k[1]) if k[1] in ("easy", "hard")
                                       else 9, methods.index(k[2])))
    lines = []
    for task, tier, method in order:
        rs = [r for r in out[(task, tier, method)] if not r.get("error")]
        ok = [r for r in rs if r.get("success")]
        tokens = [r["tokens"] / 1000 for r in rs if r.get("tokens") is not None]
        lines.append({"task": task, "tier": tier, "method": method, "success": f"{len(ok)}/{len(rs)}",
                      "success_time_med_s": _median(r.get("success_time_s") for r in ok),
                      "wall_med_s": _median(r.get("wall_s") for r in rs),
                      "replies_med": _median(r.get("replies") for r in rs),
                      "messages_med": _median(r.get("messages") for r in rs),
                      "lagged": sum(bool(r.get("lagged")) for r in rs),
                      "errors": len(out[(task, tier, method)]) - len(rs),
                      "frozen_med_s": _median(r.get("frozen_s") for r in rs),
                      "tokens_med_k": _median(tokens),
                      "gateway_lost_med_s": _median(r.get("gateway_lost_s") for r in rs)})
    return lines


def _table(rows: list[dict]) -> list[str]:
    out = ["| " + " | ".join(HEAD) + " |", "|" + "|".join("---" for _ in HEAD) + "|"]
    for g in groups(rows):
        cells = [g["task"], g["tier"], g["method"], g["success"], _fmt(g["success_time_med_s"]),
                 _fmt(g["wall_med_s"]), _fmt(g["replies_med"]), _fmt(g["messages_med"]), str(g["lagged"]),
                 str(g["errors"]), _fmt(g["frozen_med_s"]), _fmt(g["tokens_med_k"]), _fmt(g["gateway_lost_med_s"])]
        out.append("| " + " | ".join(cells) + " |")
    return out


def _recorded(r: dict) -> bool:
    return float(r.get("record_hz") or 0) > 0


def summarize(rows: list[dict]) -> str:
    """The table of the plain runs; recorded ones (their recorder stands the world still for every frame, at a
    different pace) apart below it."""
    out = _table([r for r in rows if not _recorded(r)])
    recorded = [r for r in rows if _recorded(r)]
    if recorded:
        out += ["", "Recorded episodes (frames saved; not in the table above)", ""] + _table(recorded)
    return "\n".join(out) + "\n"


def summary_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS)
    w.writeheader()
    for g in groups([r for r in rows if not _recorded(r)]):
        w.writerow(g)
    return buf.getvalue()


# -- the jobs ----------------------------------------------------------------------------------------------
def load_seeds(tasks) -> dict:
    return {t: json.loads((SEEDS_DIR / f"{t}.json").read_text()) for t in tasks if (SEEDS_DIR / f"{t}.json").exists()}


def make_jobs(tasks, tiers, seeds_per: int, methods, seeds: dict) -> list[dict]:
    jobs = []
    for task in tasks:
        for tier in tiers:
            for seed in seeds.get(task, {}).get(tier, {}).get("dev", [])[:seeds_per]:
                for method in methods:
                    jobs.append({"task": task, "tier": tier, "seed": int(seed), "method": method})
    return jobs


def job_name(job: dict) -> str:
    return f"{job['task']}_{job['tier']}_s{job['seed']}_{job['method']}"


#: the cards jobs run on unless --gpus says otherwise ($DAPM_GPUS, else card 0)
DEFAULT_GPUS = os.environ.get("DAPM_GPUS") or "0"


def parse_gpus(text: str) -> list[str]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += [str(i) for i in range(int(a), int(b) + 1)] if b else [a]
    avoid = {c.strip() for c in os.environ.get("DAPM_GPUS_AVOID", "").split(",") if c.strip()}
    return [c for c in out if c not in avoid]     # a faulty card, or one another project holds


def oracle_script(task: str, out: Path, oracles: Path = ORACLES) -> Path:
    """The oracle's script for one job: the shared helper cells (_common.py), then the task's own cells. A template
    task (dapm_bench/templates) gets the generic one: primitives and the plan interpreter (core/oracle_script.py)."""
    from dapm_bench.core.registry import is_template_task

    out.mkdir(parents=True, exist_ok=True)
    path = out / "oracle_script.py"
    if is_template_task(task):
        from dapm_bench.core.oracle_script import script_parts

        path.write_text("\n\n".join(p.read_text().rstrip() for p in script_parts(task, oracles)) + "\n")
        return path
    path.write_text((oracles / "_common.py").read_text().rstrip() + "\n\n" + (oracles / f"{task}.py").read_text())
    return path


def commands(job: dict, out: Path, sock: Path, args) -> tuple[list[str], list[str]]:
    """The server's and the client's command lines of one job (an oracle method also writes its script)."""
    mode = "paused" if job["method"] == "hexashell_paused" else "realtime"
    server_cmd = [os.environ["ROBOTWIN_PY"], "-m", "dapm_bench.sim.server", "--socket", str(sock), "--mode", mode,
                  "--rtf", str(args.rtf), "--tier", job["tier"], "--out", str(out / "server"),
                  "--record-hz", str(job.get("record_hz", args.record_hz)),
                  "--state-hz", str(getattr(args, "state_hz", 0.0))]
    agents = agents_of(args)
    if job["method"] in agents:
        fields = {"socket": str(sock), "task": job["task"], "seed": str(job["seed"]), "tier": job["tier"],
                  "out": str(out / "agent")}
        return server_cmd, [part.format(**fields) for part in shlex.split(agents[job["method"]])]
    if job["method"] not in BUILTIN:
        raise ValueError(f"method {job['method']!r} is not built in ({', '.join(BUILTIN)}): name its agent with "
                         "--agent NAME=CMD, or --agent-cmd CMD for 'custom' (a command with {socket}, {task}, "
                         "{seed}, {tier}, {out})")
    client_cmd = [sys.executable, "-m", "dapm_bench.harness.run_single", "--task", job["task"], "--seed", str(job["seed"]),
                  "--sim-socket", str(sock), "--out", str(out / "agent"), "--config", args.config]
    if job["method"] == "hexashell_paused":
        client_cmd.append("--paused")
    if job["method"] in ORACLE_METHODS:
        server_cmd.append(ORACLE_METHODS[job["method"]])
        client_cmd += ["--oracle", "--set", f"script={oracle_script(job['task'], out)}",
                       "--set", f"max_turns={ORACLE_TURNS}"]
    for item in args.set:
        client_cmd += ["--set", item]
    return server_cmd, client_cmd


def agents_of(args) -> dict[str, str]:
    """The agents named on the command line: NAME -> command template (``--agent-cmd`` is ``custom``)."""
    out = {}
    for item in getattr(args, "agent", None) or []:
        name, sep, cmd = item.partition("=")
        if not sep or not name.strip() or not cmd.strip():
            raise ValueError(f"--agent {item!r}: NAME=CMD")
        if name.strip() in BUILTIN:
            raise ValueError(f"--agent {name!r}: that name is built in")
        out[name.strip()] = cmd
    if getattr(args, "agent_cmd", None):
        out["custom"] = args.agent_cmd
    return out


def run_job(job: dict, gpu: str, args) -> dict:
    out = fresh_dir(Path(args.out).resolve() / job_name(job))
    # a unix socket path must stay short
    sock = Path("/tmp/dapm_sock") / (hashlib.sha1(str(out).encode()).hexdigest()[:12] + ".sock")
    sock.parent.mkdir(exist_ok=True)
    sock.unlink(missing_ok=True)
    env = {**os.environ, "HEXA_EGL_DEVICE": gpu}
    server_cmd, client_cmd = commands(job, out, sock, args)
    t0 = time.monotonic()
    with open(out / "server.log", "wb") as slog, open(out / "client.log", "wb") as clog:
        server = subprocess.Popen(server_cmd, cwd=ROOT, env=env, stdout=slog, stderr=subprocess.STDOUT)
        client = subprocess.Popen(client_cmd, cwd=ROOT, env=env, stdout=clog, stderr=subprocess.STDOUT)
        error = None
        try:
            client.wait(timeout=args.job_timeout_s)
        except subprocess.TimeoutExpired:
            client.kill()
            error = "client timeout"
        try:
            server.wait(timeout=180)
        except subprocess.TimeoutExpired:
            server.kill()
            error = error or "server did not end"
    row = {**job, "gpu": gpu, **collect(out, agent_records=job["method"] in BUILTIN),
           "job_wall_s": round(time.monotonic() - t0, 1)}
    if error:
        row["error"] = f"{error}; {row['error']}" if row.get("error") else error
    return row


def _seen_px() -> int:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from dapm_bench.tasks.base import MAX_VISIBLE_PX

    return MAX_VISIBLE_PX


def key_seen(events: list[dict]) -> tuple[float | None, bool]:
    """The first simulated time a picture an agent asked for showed the key information (at least the pixels
    that count as visible, or a key point in view), and whether the task has key information at all."""
    threshold, applies = _seen_px(), False
    for e in events:
        key = e.get("key") if e.get("op") == "observe" else None
        if not key or key.get("applies") is False or "error" in key:
            continue
        applies = True
        if any(n >= threshold for n in (key.get("px") or {}).values()) or \
                any(any(v) for v in (key.get("points") or {}).values()):
            return float(e["t"]), True
    return None, applies


def collect(out: Path, agent_records: bool = True) -> dict:
    """A job's row fields, from the server's result.json and the client's records (``agent_records``: HexaShell's,
    expected; a custom agent keeps what it likes, and the server's verdict is the row)."""
    row: dict = {"success": False, "success_time_s": None, "wall_s": None, "lagged": None, "replies": None,
                 "messages": None, "dir": str(out)}
    errors = []
    res = out / "server" / "result.json"
    try:
        r = json.loads(res.read_text())
        row.update(success=bool(r.get("success")), success_time_s=r.get("success_time_s"), wall_s=r.get("wall_s"),
                   lagged=bool(r.get("lagged")), sim_time_end=r.get("sim_time_end"), frozen_s=r.get("frozen_s"),
                   renders=r.get("renders"), oracle_mode=r.get("oracle_mode"))
        if r.get("error"):
            errors.append(f"server: {str(r['error']).splitlines()[0]}")
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"no server result.json ({type(exc).__name__})")
    events_path = out / "server" / "events.jsonl"
    if events_path.exists():
        events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
        seen_t, applies = key_seen(events)
        row["key_seen_s"] = seen_t
        # the no-guessing rule: a success counts as informed only if the key information was seen before it
        row["informed"] = (None if not applies else
                           bool(row["success"] and seen_t is not None and row["success_time_s"] is not None
                                and seen_t <= float(row["success_time_s"])))
    # an agent's own numbers (replies, messages, tokens, ...), as it wrote them; the server's verdict stays
    own: dict = {}
    metrics = out / "agent" / "metrics.json"
    if metrics.exists():
        try:
            own = json.loads(metrics.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"agent metrics.json: {type(exc).__name__}")
    for k, v in own.items():
        if k == "errors":
            errors.extend(str(e) for e in v or [])
        elif row.get(k) is None:
            row[k] = v
    results = agent_results(out / "agent")         # a HexaShell agent's record
    if results:
        r = results[-1]
        row["tokens"] = tokens(r)
        row["gateway_lost_s"] = round(float(r.get("gateway_lost_s") or 0), 1)
        row["ends"] = {"single": r.get("end")}
        if row["replies"] is None:
            row["replies"] = r.get("turns")
        if r.get("end") in ("error", "gateway_error"):
            errors.append("agent error: single")
    elif agent_records and not own:
        errors.append("no agent record")
    if errors:
        row["error"] = "; ".join(errors)
    return row


def done_names(rows: list[dict]) -> set[str]:
    """The jobs a rerun skips: those that ran without an error."""
    return {job_name(r) for r in rows if not r.get("error")}


def fresh_dir(path: Path) -> Path:
    """A job's folder, emptied: a rerun never reads what an earlier attempt left."""
    import shutil

    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def provenance(out: Path) -> None:
    """The code the run used: commit, and the diff when the tree is dirty (spec §10)."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout

    (out / "code_version.txt").write_text(f"commit {git('rev-parse', 'HEAD').strip()}\n{git('status', '--short')}")
    diff = git("diff", "HEAD")
    if diff:
        (out / "code.diff").write_text(diff)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", nargs="+", default=["bench_v0"])
    ap.add_argument("--tiers", nargs="+", default=["easy", "hard"])
    ap.add_argument("--seeds-per", type=int, default=3)
    ap.add_argument("--methods", nargs="+", default=["hexashell"],
                    help=f"built in: {', '.join(BUILTIN)}; or the name of an --agent")
    ap.add_argument("--rtf", type=float, default=1.0)
    ap.add_argument("--gpus", default=DEFAULT_GPUS)
    ap.add_argument("--parallel", type=int, default=7)
    ap.add_argument("--out", required=True)
    ap.add_argument("--record-hz", type=float, default=0.0)
    ap.add_argument("--agent", action="append", default=[], metavar="NAME=CMD",
                    help="an agent and its command, with {socket} {task} {seed} {tier} {out} filled in per job")
    ap.add_argument("--agent-cmd", default=None, help="the same as --agent custom=CMD")
    ap.add_argument("--state-hz", type=float, default=0.0,
                    help="log every episode's full state this often, for replay from other cameras (tools/replay_video)")
    ap.add_argument("--record-one-per-task", action="store_true",
                    help="record frames (at 1 Hz) only in the first job of every task x method")
    ap.add_argument("--config", default=str(ROOT / "third_party" / "hexashell" / "config" / "benches.yml"))
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--job-timeout-s", type=float, default=3600.0)
    args = ap.parse_args(argv)
    try:
        agents = agents_of(args)
    except ValueError as exc:
        ap.error(str(exc))
    unknown = [m for m in args.methods if m not in BUILTIN and m not in agents]
    if unknown:
        ap.error(f"--methods {' '.join(unknown)}: neither built in ({', '.join(BUILTIN)}) nor named with --agent")

    from dapm_bench.tasks import bench_tasks

    tasks = bench_tasks(args.tasks)
    jobs = make_jobs(tasks, args.tiers, args.seeds_per, args.methods, load_seeds(tasks))
    if args.record_one_per_task:
        first: set = set()
        for j in jobs:
            key = (j["task"], j["method"])
            j["record_hz"] = 1.0 if key not in first else 0.0
            first.add(key)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    provenance(out)
    done = done_names([json.loads(line) for line in rows_path.read_text().splitlines()]) if rows_path.exists() else set()
    todo = [j for j in jobs if job_name(j) not in done]
    print(f"{len(jobs)} jobs, {len(todo)} to run, {args.parallel} at once on GPUs {args.gpus}", flush=True)
    gpus = parse_gpus(args.gpus)
    lock = threading.Lock()
    free = list(gpus) * max(1, -(-args.parallel // len(gpus)))

    def work(job):
        with lock:
            gpu = free.pop(0)
        try:
            row = run_job(job, gpu, args)
        except Exception as exc:  # noqa: BLE001 - one broken job is a row, not the end of the run
            row = {**job, "gpu": gpu, "success": False, "error": f"runner: {type(exc).__name__}: {exc}"}
        finally:
            with lock:
                free.append(gpu)
        with lock:
            with open(rows_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row.get(k) for k in ("task", "tier", "seed", "method", "success", "success_time_s",
                                                  "wall_s", "replies", "messages", "error")}), flush=True)

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        list(pool.map(work, todo))
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    latest = {}
    for r in rows:                      # a job run again: its last row counts
        latest[job_name(r)] = r
    rows = list(latest.values())
    (out / "summary.md").write_text(summarize(rows))
    (out / "summary.csv").write_text(summary_csv(rows))
    print(out / "summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
