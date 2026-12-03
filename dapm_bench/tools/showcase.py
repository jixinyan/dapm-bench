"""Showcase page: one self-contained HTML file with the coverage matrix and a card per demo task.

    python -m dapm_bench.tools.showcase --tasks demo --media showcase/media/media.json \
        [--results showcase/results.json] --out showcase

Inputs: ``media.json`` (``<task>/<tier>`` -> seed, instruction, goal, render, video, success, ...; any field may be
missing), status rows of ``dapm_bench.validate.status.bench_status`` and optionally baseline results (a list of rows,
or ``{"rows": [...], "areas": [...]}``). Media paths in media.json are relative to its folder; the CLI
rebases them onto ``out``. Pure data, no SAPIEN, no external assets.
"""

from __future__ import annotations

import argparse
import json
from html import escape as _esc
from pathlib import Path

from dapm_bench.tasks import AREAS
from dapm_bench.tasks.catalog import CATALOG, FAMILIES

VERSION = "demo"
TIERS = ("easy", "hard")
AREA_INFO = {
    "perceive_to_act": ("P1", "Perceive to act", "camera moves find what the manipulation needs"),
    "act_to_perceive": ("P2", "Act to perceive", "open, lift, move or unpile to reveal it"),
    "perceive_while_acting": ("P3", "Perceive while acting", "keep the views each phase needs"),
    "reperceive_after_acting": ("P4", "Re-perceive after acting",
                                "look again after your own action changed things"),
    "act_in_changing_world": ("P5", "Act in a changing world", "track a scene that moves by itself"),
}

CSS = """
:root{--bg:#f7f7f5;--fg:#1c1d1f;--mut:#62666d;--card:#fff;--line:#dcdde0;--acc:#2b5fd9;--ok:#1d7a46;--okbg:#e2f3e9;
--bad:#a3401a;--badbg:#fbe9df;--chip:#eef1f8}
@media (prefers-color-scheme:dark){:root{--bg:#141518;--fg:#e8e9eb;--mut:#9aa0a8;--card:#1d1f23;--line:#33363c;
--acc:#7ea2ff;--ok:#6fd49a;--okbg:#17321f;--bad:#f0a17a;--badbg:#3a2418;--chip:#252a36}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 64px}
h1{margin:0 0 4px;font-size:1.8rem}h2{margin:40px 0 12px;font-size:1.3rem}h3{margin:0;font-size:1.05rem}
a{color:var(--acc)}.mut{color:var(--mut)}.mono,code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.stats{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 12px}
.stat b{font-size:1.2rem;display:block}
ul.areas{padding-left:20px}ul.areas li{margin:2px 0}
.tablewrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;background:var(--card);font-size:.92rem}
th,td{border:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
.chip{display:inline-block;margin:2px 4px 2px 0;padding:1px 8px;border-radius:99px;background:var(--chip);
text-decoration:none;font-size:.82rem}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:14px 0}
.meta{color:var(--mut);font-size:.85rem;margin:2px 0 8px}
.inst{margin:8px 0 4px;font-size:1.02rem}.goal{font-size:.82rem;color:var(--mut);overflow-wrap:anywhere}
.badge{display:inline-block;padding:1px 8px;border-radius:6px;font-size:.8rem;margin:0 6px 4px 0}
.badge.ok{background:var(--okbg);color:var(--ok)}.badge.bad{background:var(--badbg);color:var(--bad)}
.tiers{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;margin-top:10px}
.tier{border-top:1px solid var(--line);padding-top:8px}
img,video{width:100%;height:auto;border-radius:6px;background:#000;display:block;margin:6px 0}
.ph{border:1px dashed var(--line);border-radius:6px;padding:14px;text-align:center;color:var(--mut);margin:6px 0;
font-size:.9rem}
"""


def e(x) -> str:
    return _esc("" if x is None else str(x), quote=True)


def _num(x) -> str:
    return f"{x:.3g}" if isinstance(x, (int, float)) and not isinstance(x, bool) else ("-" if x is None else e(x))


def _rows_of(results):
    if results is None:
        return [], []
    if isinstance(results, dict):
        return list(results.get("rows") or []), list(results.get("areas") or [])
    return list(results), []


def _header(tasks, status):
    fams = {CATALOG[t].family for t in tasks}
    areas = {CATALOG[t].area for t in tasks}
    validated = sum(r.get("dev", 0) for r in status if r.get("ready"))
    stats = [("areas", len(areas)), ("families", len(fams)), ("tasks", len(tasks)), ("tiers", len(TIERS)),
             ("validated instances", validated)]
    out = [f"<h1>DAPM-Bench demo (RoboTwin)</h1><p class=mut>version {e(VERSION)}. Active perception plus "
           "manipulation: five areas, each a way the next view and the next action depend on each other.</p>",
           '<div class="stats">' + "".join(f'<div class="stat"><b>{n}</b>{e(k)}</div>' for k, n in stats) + "</div>",
           '<ul class="areas">']
    for a in AREAS:
        code, name, line = AREA_INFO[a]
        out.append(f"<li><b>{code} {e(name)}</b>: {e(line)}</li>")
    out.append("</ul>")
    return "".join(out)


def _matrix(tasks):
    out = ['<h2 id="coverage">Coverage</h2><div class="tablewrap"><table><tr><th>Area</th><th>Families</th></tr>']
    for a in AREAS:
        code, name, _ = AREA_INFO[a]
        cells = []
        for fid, (fa, fname) in FAMILIES.items():
            if fa != a:
                continue
            chips = "".join(f'<a class="chip" href="#task-{e(t)}">{e(t)}</a>'
                            for t in tasks if CATALOG[t].family == fid) or '<span class="mut">none</span>'
            cells.append(f"<div><b>{e(fid)}</b> {e(fname)}<br>{chips}</div>")
        out.append(f"<tr><td><b>{code}</b> {e(name)}</td><td>{''.join(cells)}</td></tr>")
    out.append("</table></div>")
    return "".join(out)


def _area_table(areas):
    if not areas:
        return ""
    out = ['<h2 id="baselines">Baseline results by area</h2><div class="tablewrap"><table><tr><th>Method</th>'
           "<th>Area</th><th>n</th><th>IS rate</th><th>95% CI</th></tr>"]
    for r in areas:
        a = r.get("area")
        label = f"{AREA_INFO[a][0]} {AREA_INFO[a][1]}" if a in AREA_INFO else a
        out.append(f"<tr><td>{e(r.get('method'))}</td><td>{e(label)}</td><td>{_num(r.get('n'))}</td>"
                   f"<td>{_num(r.get('IS_rate'))}</td><td>{_num(r.get('ci_low'))} to {_num(r.get('ci_high'))}</td></tr>")
    out.append("</table></div>")
    return "".join(out)


def _badge(row) -> str:
    if row is None:
        return '<span class="badge bad">status unknown</span>'
    if row.get("ready"):
        return '<span class="badge ok">ready</span>'
    return f'<span class="badge bad">missing: {e(", ".join(map(str, row.get("missing") or [])))}</span>'


def _media(m) -> str:
    render, video = m.get("render"), m.get("video")
    img = (f'<img src="{e(render)}" loading="lazy" alt="start sheet">' if render
           else '<div class="ph">no start sheet yet</div>')
    poster = f' poster="{e(render)}"' if render else ""
    vid = (f'<video controls preload="none"{poster}><source src="{e(video)}" type="video/mp4">'
           "Your browser cannot play this video.</video>" if video else '<div class="ph">no video yet</div>')
    return img + vid


def _results_table(task, rows) -> str:
    mine = [r for r in rows if r.get("task") == task]
    if not mine:
        return ""
    methods = sorted({r.get("method") for r in mine}, key=str)
    out = ['<div class="tablewrap"><table><tr><th>method</th>' + "".join(f"<th>{t}</th>" for t in TIERS) + "</tr>"]
    for m in methods:
        cells = []
        for t in TIERS:
            rs = [r for r in mine if r.get("method") == m and r.get("tier") == t]
            cells.append("<td>" + (("<br>".join(f"S {_num(r.get('S'))} / IS {_num(r.get('IS'))} / "
                                                f"T {_num(r.get('T_succ'))}" for r in rs)) or "-") + "</td>")
        out.append(f"<tr><td>{e(m)}</td>{''.join(cells)}</tr>")
    out.append("</table></div>")
    return "".join(out)


def _card(task, media, status, results) -> str:
    info = CATALOG[task]
    per = {t: media.get(f"{task}/{t}") or {} for t in TIERS}
    texts = {(m.get("instruction"), m.get("goal")) for m in per.values() if m.get("instruction") or m.get("goal")}
    shared = per[next(t for t in TIERS if per[t].get("instruction") or per[t].get("goal"))] if len(texts) == 1 else {}
    first = shared
    out = [f'<section class="card" id="task-{e(task)}"><h3>{e(task)}</h3>',
           f'<div class="meta">{e(info.template)} · {e(info.family)} · {e(info.unknown)} × {e(info.means)} × '
           f'{e(info.decision)} · {e(info.skill)}</div>']
    if first.get("instruction"):
        out.append(f'<p class="inst">&ldquo;{e(first["instruction"])}&rdquo;</p>')
    if first.get("goal"):
        out.append(f'<div class="goal mono">{e(first["goal"])}</div>')
    out.append('<div class="tiers">')
    for tier in TIERS:
        m = media.get(f"{task}/{tier}") or {}
        row = next((r for r in status if r.get("task") == task and r.get("tier") == tier), None)
        note = ""
        if m.get("seed") is not None:
            note += f' <span class="mut">seed {e(m["seed"])}</span>'
        if m.get("success") is not None:
            note += (f' <span class="mut">oracle {"solved" if m["success"] else "failed"}'
                     + (f' in {_num(m["success_time_s"])} s' if m.get("success_time_s") is not None else "")
                     + "</span>")
        if m.get("error"):
            note += f' <span class="badge bad">{e(m["error"])}</span>'
        own = ""
        if not shared:
            if m.get("instruction"):
                own += f'<p class="inst">&ldquo;{e(m["instruction"])}&rdquo;</p>'
            if m.get("goal"):
                own += f'<div class="goal mono">{e(m["goal"])}</div>'
        out.append(f'<div class="tier"><b>{tier}</b> {_badge(row)}{note}{own}{_media(m)}</div>')
    out.append("</div>" + _results_table(task, results) + "</section>")
    return "".join(out)


def build_showcase(tasks: list[str], media: dict, status_rows: list[dict], results, out: Path) -> Path:
    """Write ``out/index.html`` and return its path."""
    rows, areas = _rows_of(results)
    body = [_header(tasks, status_rows), _area_table(areas), _matrix(tasks), "<h2>Tasks</h2>"]
    for a in AREAS:
        code, name, _ = AREA_INFO[a]
        ts = [t for t in tasks if CATALOG[t].area == a]
        if ts:
            body.append(f'<h2 id="{code}">{code} {e(name)}</h2>')
            body += [_card(t, media, status_rows, rows) for t in ts]
    html = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1"><title>DAPM-Bench demo</title>'
            f"<style>{CSS}</style></head><body><main>{''.join(body)}</main></body></html>")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "index.html"
    path.write_text(html, encoding="utf-8")
    return path


def rebase_media(media: dict, media_dir: Path, out: Path) -> dict:
    """media.py names files relative to media.json's folder; the page needs them relative to ``out``."""
    import os

    rel = Path(os.path.relpath(Path(media_dir).resolve(), Path(out).resolve()))
    fixed = {}
    for key, m in media.items():
        m = dict(m) if isinstance(m, dict) else m
        if isinstance(m, dict):
            for field in ("render", "video"):
                if isinstance(m.get(field), str) and m[field] and not Path(m[field]).is_absolute():
                    m[field] = (rel / m[field]).as_posix()
        fixed[key] = m
    return fixed


def main(argv=None) -> None:
    from dapm_bench.tasks import bench_tasks

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", nargs="+", default=["demo"])
    ap.add_argument("--media", required=True, help="media.json")
    ap.add_argument("--results", default=None, help="results.json (optional)")
    ap.add_argument("--status", default=None, help="status rows JSON (default: computed from the seed files)")
    ap.add_argument("--no-status", action="store_true", help="skip readiness badges")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    tasks = bench_tasks(args.tasks)
    media = rebase_media(json.loads(Path(args.media).read_text()), Path(args.media).parent, Path(args.out))
    results = json.loads(Path(args.results).read_text()) if args.results else None
    if args.no_status:
        status = []
    elif args.status:
        status = json.loads(Path(args.status).read_text())
    else:
        from dapm_bench.validate.status import bench_status

        status = bench_status(tasks)
    print(build_showcase(tasks, media, status, results, Path(args.out)))


if __name__ == "__main__":
    main()
