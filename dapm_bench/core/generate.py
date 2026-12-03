"""The generator (design §5.5): quotas over strata, candidates per stratum, near-duplicate rejection before and
after building, a validator per candidate, yields per stratum, and the instance manifests (§15.2).

Pure: the validator is a callable (``dapm_bench/validate/instances.py`` builds the candidate in RoboTwin). The
seed record it extends is the bench's own (``dapm_bench/seeds/<task>.json``, one tier's entry):
``{"dev": [...], "test": [...], "rejected": {seed: code}, "strata", "draft_sha", "embedding", "measured",
"template_version", "feasible", "deletion", "timing", "recheck"}``.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .diversity import DELTA_DUP, DELTA_SPLIT, Candidate, candidate_of, nearest
from .draft import Draft
from .strata import TEST_OFFSET, Stratum, allocate, seed_for
from .task import ActivePerceptionTask

ROOT = Path(__file__).resolve().parents[2]
SUITE = "v1.0-dev"
MANIFEST_ROOT = ROOT / "data" / "manifests" / SUITE / "robotwin" / "aloha-agilex"
VALIDATION_ROOT = ROOT / "data" / "validation" / SUITE / "robotwin"
#: the frozen start-image encoder of d_img (§6.4: "to be fixed and versioned")
IMAGE_EMBEDDING = "gray32x24@v1"
#: the episode time limit the server applies today (T_max = 2 x T* is recorded, not yet applied)
T_MAX_S = 600.0


@dataclass
class Verdict:
    ok: bool
    code: str = "ok"
    detail: str = ""
    embedding: list | None = None
    measured: dict = field(default_factory=dict)
    infra: bool = False


@dataclass
class Attempt:
    task: str
    tier: str
    set: str
    seed: int
    stratum: dict
    code: str                 # "accepted", "infra", "near_duplicate", "split_leak" or the validator's code
    detail: str = ""
    nn: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class GenResult:
    accepted: list[int] = field(default_factory=list)
    attempts: list[Attempt] = field(default_factory=list)
    #: stratum (json) -> [attempts, accepted]
    yields: dict[str, list[int]] = field(default_factory=dict)
    exhausted: list[dict] = field(default_factory=list)
    stopped: str | None = None
    #: accepted seed -> {"sha", "embedding", "measured", "stratum"}
    info: dict[int, dict] = field(default_factory=dict)


def _key(s: Stratum) -> str:
    return json.dumps(s.as_dict(), sort_keys=True)


def quota_needs(area: ActivePerceptionTask, tier: str, set_: str, n: int, record: dict) -> list[tuple[int, Stratum, int]]:
    """(stratum index, stratum, missing count) for every stratum the allocation of ``n`` wants more of."""
    strata = area.strata(tier)
    want = Counter(allocate(strata, n, f"{area.task}/{tier}/{set_}", area.variant_weights(tier)))
    have = Counter(area.stratum_of(tier, int(s)) for s in record.get(set_, []))
    index = {s: i for i, s in enumerate(strata)}
    return [(index[s], s, want[s] - have[s]) for s in strata if want[s] - have[s] > 0]


def generate(area: ActivePerceptionTask, tier: str, set_: str, n: int, validate: Callable[[Draft], Verdict],
             record: dict, *, max_attempts: int = 20, max_infra_in_a_row: int = 3,
             dev_pool: list[Candidate] = ()) -> GenResult:
    res = GenResult()
    emb = record.get("embedding", {})
    accepted = [candidate_of(area.draft(tier, int(s)), embedding=emb.get(str(s))) for s in record.get(set_, [])]
    tried = {int(s) for s in record.get("rejected", {})} | {int(s) for k in ("dev", "test") for s in record.get(k, [])}
    infra_run = 0
    for idx, stratum, missing in quota_needs(area, tier, set_, n, record):
        got = tries = 0
        for k in range(TEST_OFFSET):
            if got >= missing or tries >= max_attempts:
                break
            seed = seed_for(idx, k, set_)
            if seed in tried:
                continue
            d = area.draft(tier, seed)
            log = lambda code, detail="", nn=None: res.attempts.append(
                Attempt(area.task, tier, set_, seed, stratum.as_dict(), code, detail, nn))
            tries += 1
            nn, _ = nearest(candidate_of(d), accepted)
            if nn < DELTA_DUP:
                log("near_duplicate", "before building", nn)
                continue
            if set_ == "test" and dev_pool:
                leak, _ = nearest(candidate_of(d), list(dev_pool))
                if leak < DELTA_SPLIT:
                    log("split_leak", "", leak)
                    continue
            v = validate(d)
            if v.infra:
                tries -= 1                      # a machine fault says nothing about the stratum
                infra_run += 1
                log("infra", v.detail)
                if infra_run >= max_infra_in_a_row:
                    res.stopped = "infra"
                    res.yields[_key(stratum)] = [tries, got]
                    return res
                continue
            infra_run = 0
            if not v.ok:
                log(v.code, v.detail)
                continue
            c = candidate_of(d, embedding=v.embedding)
            nn, _ = nearest(c, accepted)
            if nn < DELTA_DUP:
                log("near_duplicate", "after building", nn)
                continue
            accepted.append(c)
            res.accepted.append(seed)
            res.info[seed] = {"sha": d.sha(), "embedding": v.embedding, "measured": dict(v.measured),
                              "stratum": stratum.as_dict()}
            log("accepted", "", None if math.isinf(nn) else nn)
            got += 1
        res.yields[_key(stratum)] = [tries, got]
        if got < missing:
            res.exhausted.append({"stratum": stratum.as_dict(), "attempts": tries, "accepted": got,
                                  "yield": got / tries if tries else 0.0})
    return res


def record_update(record: dict, result: GenResult, area: ActivePerceptionTask, tier: str, set_: str) -> None:
    """Merge one generation run into a tier's seed record (call it under ``seeds.update_record``)."""
    lst = record.setdefault(set_, [])
    lst += [s for s in result.accepted if s not in lst]
    rejected = record.setdefault("rejected", {})
    for a in result.attempts:
        if a.code not in ("accepted", "infra"):
            rejected[str(a.seed)] = a.code + (f": {a.detail}" if a.detail and a.code not in
                                               ("near_duplicate",) else "")
    for seed, info in result.info.items():
        record.setdefault("strata", {})[str(seed)] = info["stratum"]
        record.setdefault("draft_sha", {})[str(seed)] = info["sha"]
        if info["embedding"] is not None:
            record.setdefault("embedding", {})[str(seed)] = info["embedding"]
        record.setdefault("measured", {})[str(seed)] = info["measured"]
    record["template_version"] = area.template.version


def release_status(area: ActivePerceptionTask, tier: str, variant: str, record: dict, unmet=()) -> dict:
    """Whether the tier's instances go into the release set, and why not: a policy that never looks after the start
    solving more than MAX_BLIND_RATE (core/blind.py: an analytic risk, or a measured policy's rate), or one of the
    tier's checks not met yet (``unmet``: the validation status's missing checks, e.g. a failed deletion check), or
    the template withheld as a whole (its ``withheld`` reason)."""
    from .blind import MAX_BLIND_RATE, blind_rates, blind_risks

    why = [f"withheld: {area.template.withheld}"] if area.template.withheld else []
    why += [f"blind: {k} {round(v, 3) if isinstance(v, float) else v}"
           for k, v in blind_risks(area, tier, variant).items()]
    why += [f"blind: {k} measured {r:.2f}" for k, r in blind_rates(record.get("blind", {})).items()
            if r > MAX_BLIND_RATE + 1e-9]
    why += [f"not ready: {c}" for c in unmet]
    return {"included": not why, "excluded_because": why}


def manifest(area: ActivePerceptionTask, d: Draft, record: dict, tier: str, set_: str, unmet=()) -> dict:
    t, s = area.template, str(d.seed)
    accepted = [candidate_of(area.draft(tier, int(x)), embedding=record.get("embedding", {}).get(str(x)))
                for x in record.get(set_, [])]
    me = candidate_of(d, embedding=record.get("embedding", {}).get(s))
    nn, _ = nearest(me, accepted)
    deletion = record.get("deletion", {}).get(s)
    return {
        "id": f"{d.task}-{tier}-{d.seed}", "task": d.task, "template": t.key, "base": t.base, "area": t.area,
        "family": t.family, "cell": t.cell._asdict(), "skill": list(t.skills), "strength": area.strength(d),
        "variant": d.stratum.variant, "scene_context": d.stratum.context,
        "layout_family": d.layout.get("family", "row"), "instruction_form": d.stratum.form,
        "instruction": d.instruction, "goal": d.goal, "backend": "robotwin", "embodiment": "aloha-agilex",
        "layout_side": d.stratum.side, "split": set_, "tier": tier, "condition": t.conditions.get("native", ""),
        "seed": d.seed, "roles": d.roles, "latent": d.hidden, "dynamics": d.dynamics,
        "measured": record.get("measured", {}).get(s, {}), "tags": d.tags, "u": d.u,
        "embedding": record.get("embedding", {}).get(s),
        "diversity": {"nn_distance": None if math.isinf(nn) else nn, "image_embedding": IMAGE_EMBEDDING},
        "limits": {"T_max_s": T_MAX_S, "T_star_s": record.get("timing", {}).get(s)},
        "validation": {"V0-V4": "pass", "V7": record.get("feasible", {}).get(s),
                       "V9": deletion if deletion is not None else area.deletion_test,
                       "recheck": record.get("recheck", {}).get(s)},
        "release": release_status(area, tier, d.stratum.variant, record, unmet),
        "draft_sha": d.sha(), "template_version": record.get("template_version")}


def write_manifests(area: ActivePerceptionTask, tier: str, set_: str, record: dict,
                    root: Path = MANIFEST_ROOT, unmet=()) -> list[Path]:
    """One manifest per instance of the set whose oracle solved it (V7); returns the files written. The tier's
    other manifests in the task's folder go (seeds no longer solved, or of an older template version). ``unmet``:
    the tier's checks not met (they keep it out of the release set)."""
    out = []
    feasible = record.get("feasible", {})
    folder = Path(root) / set_ / area.task
    for seed in record.get(set_, []):
        if feasible.get(str(seed)) != "solved":
            continue
        m = manifest(area, area.draft(tier, int(seed)), record, tier, set_, unmet)
        path = folder / f"{m['id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n")
        out.append(path)
    for old in folder.glob(f"{area.task}-{tier}-*.json"):
        if old not in out:
            old.unlink()
    return out


def log_attempts(attempts: list[Attempt], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for a in attempts:
            f.write(json.dumps(a.as_dict(), ensure_ascii=False) + "\n")
