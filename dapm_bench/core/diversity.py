"""Diversity, built in and measured (design §6.4-§6.6): instance distance, near-duplicates, Vendi score, the
coverage report from manifests, and the release gates."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .assets import pool
from .factors import SKILLS, UNKNOWNS
from .template import Template

#: §6.4 d_fac tags
FAC_TAGS = ("variant", "fixture_kind", "item_model", "distractor_models", "scene_context", "layout_family",
            "instruction_form", "layout_side", "z")
W_FAC, W_PAR, W_IMG = 0.4, 0.3, 0.3
#: initial guesses, to be calibrated (§6.4)
DELTA_DUP, DELTA_SPLIT = 0.15, 0.25
#: a stratum below this yield is flagged for revision (§5.5)
MIN_YIELD = 0.10

#: §6.6 release gates: (metric, comparison, threshold) per area and for the suite
GATES = {"v1.0": {
    "areas": {"cells": (">=", 5), "largest_cell_share": ("<=", 0.5), "J": (">=", 0.85), "skills": (">=", 3),
              "means": (">=", 2), "decisions": (">=", 3), "near_duplicates": ("<=", 0),
              "vendi_ratio_min": (">=", 0.5), "asset_coverage_min": (">=", 0.6), "m0_share": ("<=", 0.2),
              "max_fixture_share": ("<=", 0.25), "min_context_share": (">=", 0.15), "direct_share": ("<=", 0.5),
              "min_form_share": (">=", 0.10)},
    "suite": {"unknowns_missing": ("<=", 0), "skills_missing": ("<=", 0), "fetch_share": ("<=", 0.30),
              "max_fixture_share": ("<=", 0.15)}}}


@dataclass(frozen=True)
class Candidate:
    id: str
    template: str
    tags: dict
    u: dict
    embedding: list | None = None


def candidate_of(d, tags: dict | None = None, embedding=None) -> Candidate:
    return Candidate(f"{d.task}-{d.tier}-{d.seed}", d.template, dict(tags if tags is not None else d.tags),
                     dict(d.u), list(embedding) if embedding is not None else None)


def d_fac(a: Candidate, b: Candidate) -> float:
    keys = [k for k in FAC_TAGS if k in a.tags or k in b.tags]
    if not keys:
        return 0.0
    total = 0.0
    for k in keys:
        x, y = a.tags.get(k), b.tags.get(k)
        if isinstance(x, (list, tuple)) or isinstance(y, (list, tuple)):
            sx, sy = set(x or ()), set(y or ())
            total += 0.0 if not (sx | sy) else 1.0 - len(sx & sy) / len(sx | sy)
        else:
            total += 0.0 if x == y else 1.0
    return total / len(keys)


def d_par(a: Candidate, b: Candidate) -> float:
    keys = set(a.u) | set(b.u)
    if not keys:
        return 0.0
    return sum(abs(float(a.u[k]) - float(b.u[k])) if k in a.u and k in b.u else 1.0 for k in keys) / len(keys)


def d_img(a: Candidate, b: Candidate) -> float | None:
    if a.embedding is None or b.embedding is None:
        return None
    x, y = np.asarray(a.embedding, float), np.asarray(b.embedding, float)
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if nx == 0 or ny == 0:
        return 1.0
    return float(1.0 - np.dot(x, y) / (nx * ny))


def distance(a: Candidate, b: Candidate) -> float:
    """§6.4 d; without both images, the best estimate from the factors and parameters alone."""
    img = d_img(a, b)
    if img is None:
        return (W_FAC * d_fac(a, b) + W_PAR * d_par(a, b)) / (W_FAC + W_PAR)
    return W_FAC * d_fac(a, b) + W_PAR * d_par(a, b) + W_IMG * img


def nearest(c: Candidate, pool_: list[Candidate]) -> tuple[float, str | None]:
    best, who = math.inf, None
    for o in pool_:
        if o.id == c.id:
            continue
        dist = distance(c, o)
        if dist < best:
            best, who = dist, o.id
    return best, who


def vendi(cands: list[Candidate]) -> float:
    """Vendi score (Friedman & Dieng) with the similarity k = 1 - d."""
    n = len(cands)
    if n == 0:
        return 0.0
    k = np.ones((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            k[i, j] = k[j, i] = 1.0 - distance(cands[i], cands[j])
    lam = np.clip(np.linalg.eigvalsh(k / n), 0.0, None)
    lam = lam[lam > 1e-12]
    return float(np.exp(-np.sum(lam * np.log(lam))))


# -- the coverage report (§6.5) ----------------------------------------------------------------------------------
def _cand(m: dict) -> Candidate:
    return Candidate(m["id"], m["template"], m.get("tags", {}), m.get("u", {}), m.get("embedding"))


def _shares(values) -> dict:
    c = Counter(values)
    n = sum(c.values())
    return {str(k): v / n for k, v in c.items()} if n else {}


def _asset_coverage(t: Template, ms: list[dict]) -> dict:
    out = {}
    pools = {}
    if "items" in t.plugins:
        pools["item"] = t.plugins["items"].get("pool")
    if "decision" in t.plugins and t.plugins["decision"].get("pool"):
        pools["target"] = t.plugins["decision"]["pool"]
    for role, name in pools.items():
        if not name:
            continue
        compatible = {(s.model, i) for s in pool(name) for i in (s.ids or (None,))}
        used = set()
        for m in ms:
            r = m.get("roles", {}).get(role)
            if r:
                used.add((r["model"], r.get("id") if (r["model"], r.get("id")) in compatible else None))
        out[role] = len(used & compatible) / len(compatible)
    return out


def coverage(templates: dict[str, Template], manifests: list[dict]) -> dict:
    by_key = {t.key: t for t in templates.values()}
    by_template: dict[str, list[dict]] = {}
    for m in manifests:
        by_template.setdefault(m["template"], []).append(m)
    tmpl = {}
    for key, ms in by_template.items():
        cands = [_cand(m) for m in ms]
        nn = [nearest(c, cands)[0] for c in cands]
        dups = sum(1 for i in range(len(cands)) for j in range(i + 1, len(cands))
                   if distance(cands[i], cands[j]) < DELTA_DUP)
        t = by_key.get(key)
        tmpl[key] = {"n": len(ms), "vendi": vendi(cands), "nn": [None if math.isinf(x) else x for x in nn],
                     "near_duplicates": dups, "asset_coverage": _asset_coverage(t, ms) if t else {}}
    areas = {}
    for area in sorted({t.area for t in by_key.values() if t.key in by_template}):
        ts = [t for t in by_key.values() if t.area == area and t.key in by_template]
        ms = [m for t in ts for m in by_template[t.key]]
        cells = Counter(f"{t.cell.unknown} × {t.cell.means} × {t.cell.decision}" for t in ts)
        n_cell = len(cells)
        shares = [c / len(ts) for c in cells.values()]
        h = -sum(p * math.log(p) for p in shares)
        tags = [m.get("tags", {}) for m in ms]
        forms = _shares(x.get("instruction_form") for x in tags)
        contexts = _shares(x.get("scene_context") for x in tags)
        fixtures = _shares(x.get("fixture_kind") for x in tags)
        areas[area] = {
            "n_templates": len(ts), "n_instances": len(ms), "n_cell": n_cell, "cells": sorted(cells),
            "cells_x_skill": len({(f"{t.cell}", tuple(t.skills)) for t in ts}),
            "J": (h / math.log(n_cell)) if n_cell > 1 else None, "effective_cells": math.exp(h),
            "largest_cell_share": max(shares) if shares else None,
            "skills": len({s for t in ts for s in t.skills}), "means": len({t.cell.means for t in ts}),
            "decisions": len({t.cell.decision for t in ts}),
            "near_duplicates": sum(tmpl[t.key]["near_duplicates"] for t in ts),
            "vendi_ratio_min": min(tmpl[t.key]["vendi"] / tmpl[t.key]["n"] for t in ts),
            "asset_coverage_min": min([v for t in ts for v in tmpl[t.key]["asset_coverage"].values()] or [None],
                                      key=lambda v: 2.0 if v is None else v),
            "m0_share": _shares(x.get("strength") == "M0" for x in tags).get("True", 0.0),
            "max_fixture_share": max(fixtures.values()) if fixtures else None, "fixture_shares": fixtures,
            "min_context_share": min(contexts.values()) if contexts else None, "context_shares": contexts,
            "direct_share": forms.get("direct", 0.0), "min_form_share": min(forms.values()) if forms else None,
            "form_shares": forms}
    alltags = [m.get("tags", {}) for m in manifests]
    fixtures_all = _shares(x.get("fixture_kind") for x in alltags)
    used_t = [t for t in by_key.values() if t.key in by_template]
    unknowns = {t.cell.unknown for t in used_t}
    skills = {s for t in used_t for s in t.skills}
    suite = {"n_instances": len(manifests), "unknowns": sorted(unknowns),
             "unknowns_missing": len(set(UNKNOWNS) - unknowns), "skills": sorted(skills),
             "skills_missing": len(set(SKILLS) - skills),
             "fetch_share": _shares(by_key[m["template"]].cell.decision == "fetch" for m in manifests
                                    if m["template"] in by_key).get("True", 0.0),
             "max_fixture_share": max(fixtures_all.values()) if fixtures_all else None}
    return {"areas": areas, "templates": tmpl, "suite": suite}


def _check(value, op: str, threshold) -> bool:
    if value is None:
        return False
    return value >= threshold if op == ">=" else value <= threshold


#: gate name -> the coverage field it reads, where they differ
_FIELD = {"cells": "n_cell"}


def gates(cov: dict, version: str = "v1.0") -> dict:
    spec = GATES[version]
    areas = {a: {g: {"value": (v := row.get(_FIELD.get(g, g))), "op": op, "threshold": th, "pass": _check(v, op, th)}
                 for g, (op, th) in spec["areas"].items()} for a, row in cov["areas"].items()}
    suite = {g: {"value": cov["suite"].get(g), "op": op, "threshold": th, "pass": _check(cov["suite"].get(g), op, th)}
             for g, (op, th) in spec["suite"].items()}
    return {"version": version, "areas": areas, "suite": suite}


def _fmt(v) -> str:
    if v is None:
        return "—"
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def coverage_markdown(cov: dict, g: dict) -> str:
    lines = [f"# Coverage report ({g['version']} gates)", "",
             f"{cov['suite']['n_instances']} instances; unknowns {', '.join(cov['suite']['unknowns'])}; "
             f"skills {', '.join(cov['suite']['skills'])}", "", "## Areas", ""]
    for area, gate in g["areas"].items():
        row = cov["areas"][area]
        lines += [f"### {area}: {row['n_templates']} templates, {row['n_instances']} instances",
                  f"cells: {'; '.join(row['cells'])}", "", "| gate | value | threshold | result |", "|---|---|---|---|"]
        lines += [f"| {name} | {_fmt(x['value'])} | {x['op']} {x['threshold']} | {'pass' if x['pass'] else 'FAIL'} |"
                  for name, x in gate.items()]
        lines.append("")
    lines += ["## Suite", "", "| gate | value | threshold | result |", "|---|---|---|---|"]
    lines += [f"| {name} | {_fmt(x['value'])} | {x['op']} {x['threshold']} | {'pass' if x['pass'] else 'FAIL'} |"
              for name, x in g["suite"].items()]
    lines += ["", "## Templates", "", "| template | instances | Vendi | near-duplicates | nearest (min) | asset coverage |",
              "|---|---|---|---|---|---|"]
    for key, row in cov["templates"].items():
        nn = [x for x in row["nn"] if x is not None]
        assets = ", ".join(f"{r} {v:.2f}" for r, v in row["asset_coverage"].items()) or "—"
        lines.append(f"| {key} | {row['n']} | {row['vendi']:.2f} | {row['near_duplicates']} | "
                     f"{_fmt(min(nn) if nn else None)} | {assets} |")
    return "\n".join(lines)
