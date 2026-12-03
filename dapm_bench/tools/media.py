"""Showcase media: a start-view sheet and an oracle video of every task x tier, plus ``media.json``.

    python -m dapm_bench.tools.media --tasks demo --out showcase/media --gpu G [--tiers easy hard] [--force]

Run it in the agent venv ($HEXASHELL_PY) on the simulator machine. For each task x tier, on the first dev seed:

* the start sheet ``<task>_<tier>.png`` (overview and the agent's three cameras) is rendered by a subprocess in the
  SAPIEN venv ($ROBOTWIN_PY, ``--render-only``), which also reports the exact instruction text the agent gets
  (the ``instruction`` of the world's ``open_task`` facts, the text the server's ``open`` reply carries);
* the video ``<task>_<tier>.mp4`` is the task's oracle run through ``experiments/compare.py`` (``run_job``, method
  ``oracle``, frames recorded at 2 Hz), the three cameras side by side, 8 frames per second, 1440 px wide, H.264.

``media.json`` maps ``"<task>/<tier>"`` to seed, instruction, goal, render, video, success, success_time_s and
error. It is merged and re-read before every write, so a rerun fills the gaps (``--force`` redoes entries).
Needs ffmpeg on PATH.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SEEDS_DIR = ROOT / "dapm_bench" / "seeds"
CAMS = ("head", "left_wrist", "right_wrist")
FPS = 8
WIDTH = 1440
RECORD_HZ = 2.0


def media_plan(tasks, tiers, seeds_dir: Path = SEEDS_DIR, seed: int | None = None) -> list[dict]:
    """One entry per task x tier: its first dev seed, or ``skip`` saying why there is none. ``seed``: record this dev
    seed instead (one task and one tier only), e.g. when the first one's oracle is flaky while recording."""
    tasks, tiers = list(tasks), list(tiers)
    if seed is not None and (len(tasks) != 1 or len(tiers) != 1):
        raise ValueError("--seed needs exactly one task and one tier")
    plan = []
    for task in tasks:
        path = Path(seeds_dir) / f"{task}.json"
        data = json.loads(path.read_text()) if path.exists() else {}
        for tier in tiers:
            dev = data.get(tier, {}).get("dev", [])
            if seed is not None:
                if int(seed) not in {int(s) for s in dev}:
                    raise ValueError(f"seed {seed} is not a dev seed of {task} {tier}: {dev}")
                plan.append({"task": task, "tier": tier, "seed": int(seed), "skip": None})
            elif dev:
                plan.append({"task": task, "tier": tier, "seed": int(dev[0]), "skip": None})
            else:
                why = "no seed file" if not path.exists() else "no dev seeds"
                plan.append({"task": task, "tier": tier, "seed": None, "skip": why})
    return plan


def is_done(old: dict | None, item: dict) -> bool:
    """A manifest entry is done when it has a render and a video, no error, and the plan's current seed."""
    return bool(old and old.get("video") and old.get("render") and not old.get("error")
                and old.get("seed") == item["seed"])


def merge_manifest(path: Path, key: str, entry: dict) -> dict:
    """Set one entry of the manifest. Processes working on other tasks share the file: an exclusive lock on a sidecar
    covers the whole read-modify-write, and the temp file name is unique."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(path.read_text()) if path.exists() else {}
        data[key] = entry
        with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                         delete=False) as tmp:
            tmp.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
        os.replace(tmp.name, path)
    return data


def render_only(task: str, tier: str, seed: int, png: Path, meta: Path) -> None:
    """Render the start sheet and write the instruction (SAPIEN venv)."""
    from dapm_bench.sim.world import RealtimeTwin, prepare
    from dapm_bench.tools.render_scenes import render_episode

    prepare()
    world = RealtimeTwin()
    try:
        facts = world.open_task(task, seed, tier)
        world.start("paused", 1.0)
        render_episode(world, png, title=f"{task} [{tier}] seed {seed}")
        Path(meta).write_text(json.dumps({"instruction": facts["instruction"]}))
    finally:
        world.close()


def _compare():
    spec = importlib.util.spec_from_file_location("compare", ROOT / "experiments" / "compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _goal(task: str) -> str | None:
    from dapm_bench.validate.feasible import declared

    try:
        return declared(task, "goal", None)
    except Exception:  # noqa: BLE001 - a goal that cannot be read must not stop the run
        return None


def make_entry(item: dict, out: Path, gpu: str, args) -> dict:
    """Render and run one task x tier; the entry for media.json (errors are recorded, never raised)."""
    from dapm_bench.tools.frames_video import write_video

    task, tier, seed = item["task"], item["tier"], item["seed"]
    stem = f"{task}_{tier}"
    entry = {"seed": seed, "instruction": None, "goal": _goal(task), "render": None, "video": None,
             "success": None, "success_time_s": None, "error": None}
    errors = []
    run_dir = out / "_work" / stem / f"{task}_{tier}_s{seed}_oracle"
    work = out / "_work" / stem
    work.mkdir(parents=True, exist_ok=True)
    try:
        env = {**os.environ, "HEXA_EGL_DEVICE": gpu}
        cmd = [os.environ["ROBOTWIN_PY"], "-m", "dapm_bench.tools.media", "--render-only", "--task", task,
               "--tier", tier, "--seed", str(seed), "--png", str(out / f"{stem}.png"),
               "--meta", str(work / "meta.json")]
        proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        if proc.returncode != 0 or not (out / f"{stem}.png").exists():
            raise RuntimeError((proc.stderr.strip().splitlines() or ["failed"])[-1])
        entry["instruction"] = json.loads((work / "meta.json").read_text())["instruction"]
        entry["render"] = f"{stem}.png"
    except Exception as exc:  # noqa: BLE001 - one broken entry must not stop the batch
        errors.append(f"render: {type(exc).__name__}: {exc}")
    try:
        compare = _compare()
        job = {"task": task, "tier": tier, "seed": seed, "method": "oracle", "record_hz": RECORD_HZ}
        run_args = SimpleNamespace(out=str(work), rtf=args.rtf, record_hz=RECORD_HZ, config=args.config, set=[],
                                   job_timeout_s=args.job_timeout_s)
        row = compare.run_job(job, gpu, run_args)
        run_dir = Path(row.get("dir") or run_dir)
        entry["success"], entry["success_time_s"] = bool(row.get("success")), row.get("success_time_s")
        if row.get("error"):
            errors.append(str(row["error"]))
        try:
            write_video(run_dir / "server", out / f"{stem}.mp4", CAMS, FPS, WIDTH)
            entry["video"] = f"{stem}.mp4"
        except (FileNotFoundError, RuntimeError, OSError) as exc:
            errors.append(f"video: {exc}")
    except Exception as exc:  # noqa: BLE001 - one broken entry must not stop the batch
        errors.append(f"oracle job: {type(exc).__name__}: {exc}")
    shutil.rmtree(run_dir / "server" / "frames", ignore_errors=True)
    entry["error"] = "; ".join(errors) or None
    return entry


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tasks", nargs="+", default=["demo"])
    ap.add_argument("--tiers", nargs="+", default=["easy", "hard"])
    ap.add_argument("--out", type=Path, default=Path("showcase/media"))
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--force", action="store_true", help="redo entries already complete in media.json")
    ap.add_argument("--rtf", type=float, default=1.0)
    ap.add_argument("--config", default=str(ROOT / "third_party" / "hexashell" / "config" / "benches.yml"))
    ap.add_argument("--job-timeout-s", type=float, default=1800.0)
    ap.add_argument("--render-only", action="store_true", help="internal: the SAPIEN-venv half")
    ap.add_argument("--task")
    ap.add_argument("--tier")
    ap.add_argument("--seed", type=int, help="record this dev seed (one task, one tier); also the render-only seed")
    ap.add_argument("--png", type=Path)
    ap.add_argument("--meta", type=Path)
    args = ap.parse_args(argv)
    if args.render_only:
        render_only(args.task, args.tier, args.seed, args.png, args.meta)
        return 0

    from dapm_bench.tasks import bench_tasks

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "media.json"
    for item in media_plan(bench_tasks(args.tasks), args.tiers, seed=args.seed):
        key = f"{item['task']}/{item['tier']}"
        old = json.loads(manifest.read_text()).get(key) if manifest.exists() else None
        if is_done(old, item) and not args.force:
            print(f"{key}: done", flush=True)
            continue
        if item["skip"]:
            entry = {"seed": None, "instruction": None, "goal": _goal(item["task"]), "render": None, "video": None,
                     "success": None, "success_time_s": None, "error": f"skipped: {item['skip']}"}
        else:
            entry = make_entry(item, out, args.gpu, args)
        merge_manifest(manifest, key, entry)
        print(f"{key}: success={entry['success']} error={entry['error']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
