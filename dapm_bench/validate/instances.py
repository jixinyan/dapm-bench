"""Build checks of generated task instances (validation stages V2-V4, V6 measurements, the image embedding).

    $ROBOTWIN_PY -m dapm_bench.validate.instances --task T11_fetch_from_closed.drawer_plate --tier easy --set dev --need 3
    $ROBOTWIN_PY -m dapm_bench.validate.instances --task T11_fetch_from_closed.drawer_plate --tier easy --revalidate

The generator (dapm_bench/core/generate.py) drafts candidates per stratum; each one is built here in RoboTwin and
checked in a fixed order (``build_check``). Accepted seeds are merged into ``dapm_bench/seeds/<task>.json`` under
the record lock, and every attempt is logged to ``data/validation/<suite>/robotwin/<task>.jsonl``.
``--revalidate`` rebuilds the record's seeds after a template version bump: passing seeds stay (their oracle
verdicts are cleared, so V7/V9 run again), failing ones are rejected as ``revalidate: <code>``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dapm_bench.core.diversity import candidate_of
from dapm_bench.core.generate import (IMAGE_EMBEDDING, VALIDATION_ROOT, Verdict, generate, log_attempts,
                                       record_update)
from dapm_bench.core.registry import area_task

from .seeds import SEEDS_DIR, check_episode, is_infra, update_record

EMBEDDING = IMAGE_EMBEDDING
EMBED_W, EMBED_H = 32, 24
#: verdicts of the old template version; a revalidated seed earns them again
STALE_KEYS = ("feasible", "deletion", "recheck", "timing", "blind", "oracle_sha")
PER_SEED_KEYS = ("draft_sha", "embedding", "measured", "strata")


def embed_image(rgb) -> list[float]:
    """An RGB picture as 32x24 block-mean grayscale, mean-centred and L2-normalised (all zeros for a flat image)."""
    img = np.asarray(rgb, dtype=np.float64)[..., :3]
    gray = img @ np.array([0.299, 0.587, 0.114])
    h, w = gray.shape
    bh, bw = h // EMBED_H, w // EMBED_W
    blocks = gray[:bh * EMBED_H, :bw * EMBED_W].reshape(EMBED_H, bh, EMBED_W, bw).mean(axis=(1, 3)).ravel()
    blocks -= blocks.mean()
    norm = np.linalg.norm(blocks)
    return (blocks / norm if norm > 1e-9 else np.zeros_like(blocks)).tolist()


def head_rgb(world):
    """The head camera's colour picture, rendered under the scene lock with the clock frozen."""
    with world.scene_lock, world.clock.freeze():
        world.env._update_render()
        cam = world.cams["head"]
        cam.take_picture()
        return np.asarray(cam.get_picture("Color"))[..., :3]


def embed_head(world) -> list[float]:
    return embed_image(head_rgb(world))


def _failure(exc: Exception) -> Verdict:
    name = type(exc).__name__
    text = f"{name}: {exc}"
    if is_infra(text):
        return Verdict(False, "infra", text.splitlines()[0][:300], infra=True)
    if "unstable" in name.lower():
        return Verdict(False, "unstable", str(exc).splitlines()[0][:300] if str(exc) else "")
    return Verdict(False, f"build_error: {text.splitlines()[0][:300]}")


def build_check(world, task: str, tier: str, seed: int, expect_sha: str) -> Verdict:
    """Build the seed and check it: open, start, draft sha, the backend's start codes (V2/V3), the passive
    start-state check (V4); a passing build carries its head-camera embedding and ``env.measured()`` (V6)."""
    try:
        world.open_task(task, int(seed), tier)
        world.start("paused", 1.0)
        env = world.env
        sha = env.draft.sha()
        if sha != expect_sha:
            return Verdict(False, "draft_mismatch", f"simulator {sha} != generator {expect_sha}")
        codes = list(env.start_codes())
        if codes:
            return Verdict(False, str(codes[0]), ", ".join(map(str, codes[1:])))
        ok, why = check_episode(world)
        if not ok:
            return Verdict(False, str(why))
        return Verdict(True, embedding=embed_head(world), measured=dict(env.measured()))
    except Exception as exc:  # noqa: BLE001 - every failure is classified: machine fault, unstable, build error
        return _failure(exc)


def apply_revalidation(record: dict, verdicts: dict, shas: dict, version: str) -> None:
    """Merge rebuild verdicts into a tier record: passing seeds stay with fresh sha/embedding/measures, failing
    ones are rejected, machine faults drop the seed untried (a later generation may draw it again); the old
    version's oracle verdicts go."""
    kept = set()
    for set_ in ("dev", "test"):
        if set_ not in record:
            continue
        keep = []
        for s in record[set_]:
            v = verdicts.get(int(s))
            if v is None or v.ok:
                keep.append(s)
                kept.add(str(s))
            elif not v.infra:
                record.setdefault("rejected", {})[str(s)] = f"revalidate: {v.code}"
        record[set_] = keep
    for key in STALE_KEYS:
        record.pop(key, None)
    for key in PER_SEED_KEYS:
        if key in record:
            record[key] = {s: x for s, x in record[key].items() if s in kept}
    for s, v in verdicts.items():
        if v.ok and str(s) in kept:
            record.setdefault("draft_sha", {})[str(s)] = shas[s]
            if v.embedding is not None:
                record.setdefault("embedding", {})[str(s)] = v.embedding
            record.setdefault("measured", {})[str(s)] = dict(v.measured)
    record["template_version"] = version


def _open_world():
    from dapm_bench.sim.world import RealtimeTwin, prepare

    prepare()
    return RealtimeTwin()


def _read_tier(path: Path, tier: str) -> dict:
    return json.loads(path.read_text()).get(tier, {}) if path.exists() else {}


def generate_instances(task: str, tier: str, set_: str, need: int, out_path: Path | None = None) -> dict:
    """Generate and build candidates until ``need`` instances of the set pass (or the strata run out)."""
    area = area_task(task)
    path = Path(out_path) if out_path else SEEDS_DIR / f"{task}.json"
    record = _read_tier(path, tier)
    emb = record.get("embedding", {})
    dev_pool = [candidate_of(area.draft(tier, int(s)), embedding=emb.get(str(s))) for s in record.get("dev", [])] \
        if set_ == "test" else []
    world = _open_world()
    try:
        res = generate(area, tier, set_, need, lambda d: build_check(world, task, tier, d.seed, d.sha()), record,
                       dev_pool=dev_pool)
    finally:
        world.close()
    update_record(path, lambda data: record_update(data.setdefault(tier, {"dev": [], "rejected": {}}), res, area,
                                                   tier, set_))
    log_attempts(res.attempts, VALIDATION_ROOT / f"{task}.jsonl")
    return {"task": task, "tier": tier, "set": set_, "accepted": res.accepted, "attempts": len(res.attempts),
            "exhausted": res.exhausted, "stopped": res.stopped}


def revalidate(task: str, tier: str, out_path: Path | None = None) -> dict:
    """Rebuild every seed of the tier record under the current template version (see ``apply_revalidation``)."""
    area = area_task(task)
    path = Path(out_path) if out_path else SEEDS_DIR / f"{task}.json"
    record = _read_tier(path, tier)
    seeds = [int(s) for k in ("dev", "test") for s in record.get(k, [])]
    verdicts, shas = {}, {}
    world = _open_world()
    try:
        for s in seeds:
            sha = area.draft(tier, s).sha()
            shas[s] = sha
            verdicts[s] = build_check(world, task, tier, s, sha)
    finally:
        world.close()
    update_record(path, lambda data: apply_revalidation(data.setdefault(tier, {"dev": [], "rejected": {}}),
                                                        verdicts, shas, area.template.version))
    return {"task": task, "tier": tier, "revalidated": {str(s): v.code for s, v in verdicts.items()}}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--tier", choices=("easy", "hard"), default="easy")
    parser.add_argument("--set", dest="set_", choices=("dev", "test"), default="dev")
    parser.add_argument("--need", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--revalidate", action="store_true",
                        help="rebuild the record's seeds under the current template version")
    args = parser.parse_args(argv)
    if args.revalidate:
        print(json.dumps(revalidate(args.task, args.tier, out_path=args.out)))
        return
    print(json.dumps(generate_instances(args.task, args.tier, args.set_, args.need, out_path=args.out)))


if __name__ == "__main__":
    main()
