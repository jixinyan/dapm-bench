"""Metrics of one episode (evaluation standard §3) from the logs of §5: ``server/result.json``,
``server/events.jsonl`` (with each image's privileged key-information record) and ``server/trace.jsonl``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dapm_bench.tasks.base import MAX_VISIBLE_PX

#: pixels of the key entities that count as seeing them: the passive check's limit (80 at 640 x 480)
SEEN_PX = MAX_VISIBLE_PX
#: a gripper this close to a key object has reached it
NEAR_M = 0.05
#: a grasp point faster than this is moving
MOVING_MPS = 0.02
#: all cameras of an image request that names none
ALL_CAMS = 3


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _key_record(e: dict) -> dict | None:
    key = e.get("key") if e.get("op") == "observe" else None
    if not key or "error" in key:
        return None
    return key


def is_seen(key: dict, seen_px: int = SEEN_PX) -> bool:
    return any(n >= seen_px for n in (key.get("px") or {}).values()) or \
        any(any(v) for v in (key.get("points") or {}).values())


def _images(e: dict) -> int:
    cams = e.get("cams")
    if cams:
        return len(cams) if isinstance(cams, list) else 1
    key = e.get("key") or {}
    return len(key.get("px") or {}) or ALL_CAMS


def episode_metrics(job_dir: Path, oracle_time_s: float | None = None, seen_px: int = SEEN_PX) -> dict:
    job_dir = Path(job_dir)
    result_path = job_dir / "server" / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    events = _load(job_dir / "server" / "events.jsonl")
    trace = _load(job_dir / "server" / "trace.jsonl")

    S = int(bool(result.get("success")))
    t_succ = result.get("success_time_s") if S else None

    # -- perception: when the key information was first in an agent's image, and what it took ------------------
    images = [e for e in events if e.get("op") == "observe"]
    keys = [(float(e["t"]), _key_record(e)) for e in images]
    if "key_applies" in result:
        applies = bool(result["key_applies"])       # a property of the task, not of what the method did
    else:   # old logs without it: judged from the images' own records (a method that took none looks uninformed-free)
        applies = any(k is not None and k.get("applies", True) for _, k in keys)
    seen_t = [t for t, k in keys if k is not None and k.get("applies", True) and is_seen(k, seen_px)]
    t_ia = seen_t[0] if seen_t else None
    n_img = sum(_images(e) for e in images)
    n_img_ia = sum(_images(e) for e in images if t_ia is not None and float(e["t"]) <= t_ia) if t_ia is not None else None

    informed = S if not applies else int(bool(S and t_ia is not None and t_succ is not None and t_ia <= t_succ))
    if informed and oracle_time_s and t_succ:
        ste = min(1.0, float(oracle_time_s) / max(float(t_succ), 1e-9))
    else:
        ste = 0.0 if not informed else None

    # -- trace: stages, paths, concurrency, latency, freshness, recovery ----------------------------------------
    stage_names = list(trace[0].get("stages", {})) if trace and trace[0].get("stages") else []
    reached = {name: None for name in stage_names}
    for row in trace:
        for name, on in (row.get("stages") or {}).items():
            if on and name in reached and reached[name] is None:
                reached[name] = float(row["t"])
    sp = (sum(v is not None for v in reached.values()) / len(reached)) if reached else None

    arms = sorted({arm for row in trace for arm in (row.get("ee") or {})})
    path = {arm: 0.0 for arm in arms}
    moving_any = moving_both = 0
    n_grip = {arm: 0 for arm in arms}
    for a, b in zip(trace, trace[1:]):
        dt = max(float(b["t"]) - float(a["t"]), 1e-9)
        moving = []
        for arm in arms:
            d = float(np.linalg.norm(np.subtract(b["ee"][arm], a["ee"][arm])))
            path[arm] += d
            moving.append(d / dt > MOVING_MPS)
            ga, gb = (a.get("grip") or {}).get(arm), (b.get("grip") or {}).get(arm)
            if ga is not None and gb is not None and ga >= 0.5 > gb:
                n_grip[arm] += 1
        if any(moving):
            moving_any += 1
            moving_both += all(moving)
    kappa = moving_both / moving_any if moving_any else None

    l_pa = None
    if t_ia is not None:
        for row in trace:
            if float(row["t"]) < t_ia:
                continue
            ees = [np.asarray(p, float) for p in (row.get("ee") or {}).values()]
            objs = [np.asarray(p, float) for p in (row.get("key") or {}).values()]
            if any(np.linalg.norm(e - o) < NEAR_M for e in ees for o in objs):
                l_pa = float(row["t"]) - t_ia
                break

    def last_seen_before(t: float) -> float | None:
        before = [s for s in seen_t if s <= t]
        return before[-1] if before else None

    f_grasp = None
    if reached.get("grasped") is not None:
        last = last_seen_before(reached["grasped"])
        f_grasp = reached["grasped"] - last if last is not None else None

    recoveries = []
    for row in trace:
        for _ in row.get("events") or []:
            after = [s for s in seen_t if s > float(row["t"])]
            if after:
                recoveries.append(after[0] - float(row["t"]))
    r = float(np.mean(recoveries)) if recoveries else None

    n_reveal = None
    if trace and "hiders" in trace[0]:
        n_reveal = 0
        for a, b in zip(trace, trace[1:]):
            n_reveal += sum(1 for h, on in (b.get("hiders") or {}).items() if on and not (a.get("hiders") or {}).get(h))

    return {"S": S, "IS": informed, "SP": sp, "STE": ste, "T_succ": t_succ, "T_IA": t_ia,
            "N_img": n_img, "N_img_IA": n_img_ia, "N_reveal": n_reveal,
            "L_arm": {arm: round(v, 4) for arm, v in path.items()} or None,
            "N_grip": n_grip or None, "kappa": kappa, "L_PA": l_pa, "F_grasp": f_grasp, "R": r,
            "stages_t": reached or None, "applies": applies,
            "time_limit_s": result.get("time_limit_s"), "sim_time_end": result.get("sim_time_end")}
