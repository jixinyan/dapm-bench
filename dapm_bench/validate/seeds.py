"""Choose the development seeds of a task: build each seed, keep the ones whose start hides the key information.

``python -m dapm_bench.validate.seeds --task T --tier easy|hard --start 0 --tries 40 --need 3``
writes ``dapm_bench/seeds/T.json``: ``{tier: {"dev": [...], "rejected": {seed: reason}}}`` (other tiers kept).
Reasons: ``unstable`` (RoboTwin's stability check), ``build_error: ...``, ``passive:<cam>=<px>``,
``point:<cam>``. Runs in the RoboTwin venv.
``--recheck`` re-checks the current dev seeds with the current code and records ``recheck`` {seed: "ok" | reason}.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path

from .visibility import point_visible, visible_pixels

CAMS = ("head", "left_wrist", "right_wrist")
SEEDS_DIR = Path(__file__).resolve().parents[1] / "seeds"


#: errors that come from the machine (GPU memory, Vulkan device, CUDA, driver), not from the task or the seed
INFRA_MARKERS = ("open failed", "vk::", "ErrorDeviceLost", "ErrorInitializationFailed", "DeviceLost",
                 "out of memory", "cannot create buffer", "CUDA error", "launch timed out")


#: the seed search gives up after this many machine faults in a row (the card is broken, not the seeds)
MAX_INFRA_IN_A_ROW = 3


def is_infra(text: str) -> bool:
    """Whether an error message names a machine fault (INFRA_MARKERS)."""
    return any(m in str(text) for m in INFRA_MARKERS)


def write_json_atomic(path: Path, data) -> None:
    """Write ``data`` to ``path`` through a temp file in the same folder and ``os.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def update_record(path: Path, fn) -> dict:
    """Locked read-modify-write of a seed file: take an exclusive flock on ``<path>.lock``, re-read the file
    (``{}`` if missing), let ``fn(data)`` mutate it, write it atomically, release the lock, return the data.
    Every writer of a seeds file goes through this; sim and oracle runs stay outside the lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(path.read_text()) if path.exists() else {}
        fn(data)
        write_json_atomic(path, data)
        return data


def check_episode(world) -> tuple[bool, str]:
    """Whether the episode's start state hides its key information from the three cameras."""
    env = world.env
    if not hasattr(env, "passive_ok"):
        return True, "no key information"
    ids = env.key_entity_ids()
    points = env.key_points()
    px = visible_pixels(world, CAMS, ids) if ids else {}
    seen = {cam: [point_visible(world, cam, p) for p in points] for cam in CAMS} if points else {}
    return env.passive_ok(px, seen)


def validate(task: str, tier: str, *, start: int = 0, tries: int = 40, need: int = 3,
             out_path: Path | None = None, merge: bool = False) -> dict:
    """Try seeds from ``start`` until ``need`` pass (or ``tries`` new seeds run out); records the tier in
    ``out_path``. ``merge``: keep the tier's record (its dev seeds count towards ``need``; seeds it has, dev or
    rejected, are skipped without using up ``tries``, so a repeated merge goes on past them)."""
    from dapm_bench.sim.world import RealtimeTwin, prepare

    prepare()
    out_path = Path(out_path) if out_path else SEEDS_DIR / f"{task}.json"
    old = json.loads(out_path.read_text()).get(tier, {}) if merge and out_path.exists() else {}
    record = {"dev": list(old.get("dev", [])), "rejected": dict(old.get("rejected", {})),
              **{k: v for k, v in old.items() if k not in ("dev", "rejected")}}
    seen = {int(s) for s in record["dev"]} | {int(s) for s in record["rejected"]}
    world = RealtimeTwin()
    faults = 0
    try:
        seed, tried = start - 1, 0
        while tried < tries:
            seed += 1
            if len(record["dev"]) >= need:
                break
            if seed in seen:
                continue
            tried += 1
            try:
                world.open_task(task, seed, tier)
                world.start("paused", 1.0)
                ok, why = check_episode(world)
            except Exception as exc:  # noqa: BLE001 - every failure but a machine fault rejects the seed
                name = type(exc).__name__
                if is_infra(f"{name}: {exc}"):
                    faults += 1
                    print(json.dumps({"task": task, "tier": tier, "seed": seed,
                                      "infra": f"{name}: {exc}".splitlines()[0][:200]}), flush=True)
                    if faults >= MAX_INFRA_IN_A_ROW:
                        break
                    continue
                record["rejected"][str(seed)] = "unstable" if "unstable" in name.lower() else f"build_error: {name}: {exc}"
                continue
            faults = 0
            if ok:
                record["dev"].append(seed)
            else:
                record["rejected"][str(seed)] = why
            if len(record["dev"]) >= need:
                break
    finally:
        world.close()
    result = {}

    def apply(data):          # on the fresh file, under the lock; only this tier's keys change
        fresh = data.get(tier)
        if merge and fresh is not None:
            # add only what this run found; every other key and entry of the fresh record stays
            dev0 = {int(s) for s in old.get("dev", [])}
            new_dev = [s for s in record["dev"] if int(s) not in dev0]
            new_rej = {k: v for k, v in record["rejected"].items() if k not in old.get("rejected", {})}
            fresh.setdefault("dev", [])
            fresh["dev"] += [s for s in new_dev if int(s) not in {int(x) for x in fresh["dev"]}]
            fresh.setdefault("rejected", {}).update(new_rej)
            result["record"] = fresh
        else:
            data[tier] = result["record"] = record

    update_record(out_path, apply)
    record = result["record"]
    return record


def recheck(task: str, tier: str, out_path: Path | None = None) -> dict[str, str]:
    """Build each current dev seed of the tier with the current code and run ``check_episode`` again.
    Writes ``record[tier]["recheck"][seed] = "ok" | reason``; moves no seed. The file is re-read right before the
    write, so entries other writers added meanwhile (feasible, deletion, other tiers) stay."""
    from dapm_bench.sim.world import RealtimeTwin, prepare

    prepare()
    out_path = Path(out_path) if out_path else SEEDS_DIR / f"{task}.json"
    dev = [int(s) for s in json.loads(out_path.read_text()).get(tier, {}).get("dev", [])]
    results: dict[str, str] = {}
    world = RealtimeTwin()
    try:
        for seed in dev:
            try:
                world.open_task(task, seed, tier)
                world.start("paused", 1.0)
                ok, why = check_episode(world)
                results[str(seed)] = "ok" if ok else why
            except Exception as exc:  # noqa: BLE001 - a seed that cannot be built fails its recheck
                name = type(exc).__name__
                if is_infra(f"{name}: {exc}"):
                    # a machine fault says nothing about the seed: leave it unchecked, a later recheck retries it
                    print(json.dumps({"task": task, "tier": tier, "seed": seed,
                                      "infra": f"{name}: {exc}".splitlines()[0][:200]}), flush=True)
                    continue
                results[str(seed)] = "unstable" if "unstable" in name.lower() else f"build_error: {name}: {exc}"
    finally:
        world.close()
    update_record(out_path, lambda data: data.setdefault(tier, {"dev": [], "rejected": {}}).update(recheck=results))
    return results


def drop_rechecked(task: str, tier: str, out_path: Path | None = None) -> list:
    """Move the tier's dev seeds whose recheck failed into "rejected", under the record lock.

    The moved seeds lose their recheck, feasible and deletion entries. Returns the moved seeds."""
    out_path = out_path or SEEDS_DIR / f"{task}.json"
    moved: list = []

    def move(data: dict) -> None:
        rec = data.get(tier)
        if rec is None:
            return
        res = rec.get("recheck", {})
        bad = [s for s in rec.get("dev", []) if res.get(str(s), "ok") != "ok"]
        rec["dev"] = [s for s in rec.get("dev", []) if s not in bad]
        for s in bad:
            rec.setdefault("rejected", {})[str(s)] = "recheck: " + res[str(s)]
            for key in ("recheck", "feasible", "deletion"):
                rec.get(key, {}).pop(str(s), None)
        moved[:] = bad

    update_record(out_path, move)
    return moved


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--tier", choices=("easy", "hard"), default="easy")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--tries", type=int, default=40)
    parser.add_argument("--need", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--merge", action="store_true", help="add to the tier's record instead of replacing it")
    parser.add_argument("--recheck", action="store_true",
                        help="re-run the start-state check on the tier's current dev seeds and record the reasons")
    args = parser.parse_args(argv)
    if args.recheck:
        res = recheck(args.task, args.tier, out_path=args.out)
        print(json.dumps({"task": args.task, "tier": args.tier, "recheck": res}))
        return
    record = validate(args.task, args.tier, start=args.start, tries=args.tries, need=args.need, out_path=args.out,
                      merge=args.merge)
    print(json.dumps({"task": args.task, "tier": args.tier, "dev": record["dev"],
                      "rejected": len(record["rejected"])}))


if __name__ == "__main__":
    main()
