"""Contact sheets of task scenes for review: what the agent's three cameras see, and an overview it never gets.

``python -m dapm_bench.tools.render_scenes --tasks bench_v0 --tier easy --per-task 2 --out renders/<date>``
uses each task's validated development seeds (``dapm_bench/seeds/<task>.json``, else seeds 0..) and writes
``<out>/<task>_<tier>_<seed>.png`` plus ``<out>/index.md``. Runs in the RoboTwin venv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CAMS = ("head", "left_wrist", "right_wrist")
OVERVIEW = "bench_overview"


def _overview(world, size=(640, 480)) -> np.ndarray:
    """A review-only camera above and in front of the table, looking down at the workspace."""
    import sapien

    scene = world.env.scene
    cam = getattr(world, "_bench_overview", None)
    if cam is None:
        cam = scene.add_camera(OVERVIEW, size[0], size[1], np.deg2rad(55), 0.05, 10.0)
        # x right, y away from the robot, z up: from (0, -0.75, 1.75) look at (0, 0.05, 0.75)
        eye, at = np.array([0.0, -0.75, 1.75]), np.array([0.0, 0.05, 0.75])
        fwd = (at - eye) / np.linalg.norm(at - eye)
        left = np.cross([0, 0, 1], fwd)
        left /= np.linalg.norm(left)
        up = np.cross(fwd, left)
        rot = np.stack([fwd, left, up], axis=1)  # SAPIEN camera frame: x forward, y left, z up
        cam.entity.set_pose(sapien.Pose(eye, _quat(rot)))
        world._bench_overview = cam
    scene.update_render()   # a camera posed after the last update renders from where it was made (the origin)
    cam.take_picture()
    rgba = np.asarray(cam.get_picture("Color"))
    return (rgba[..., :3] * 255).clip(0, 255).astype(np.uint8)


def _quat(rot: np.ndarray) -> list[float]:
    """w, x, y, z of a rotation matrix."""
    m = rot
    w = np.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + m[0, 0] - m[1, 1] - m[2, 2])) / 2, m[2, 1] - m[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] + m[1, 1] - m[2, 2])) / 2, m[0, 2] - m[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - m[0, 0] - m[1, 1] + m[2, 2])) / 2, m[1, 0] - m[0, 1])
    return [float(w), float(x), float(y), float(z)]


def render_episode(world, out_png: Path, title: str = "") -> Path:
    """One sheet: overview (left, large), then head, left wrist, right wrist; the world does not move."""
    from PIL import Image, ImageDraw

    obs = world.observe(list(CAMS), robot_mask=False, depth=False, parts=False)
    with world.scene_lock, world.clock.freeze():
        over = _overview(world)
    # every picture at its own size (the agent's cameras are 640 x 480): overview, head / left, right wrist
    tiles = [Image.fromarray(over)] + [Image.fromarray(np.asarray(obs["images"][c])) for c in CAMS]
    w, h = tiles[1].size
    sheet = Image.new("RGB", (640 + w, max(480, h) + h + 30), "white")
    sheet.paste(tiles[0], (0, 30))
    for (x, y), tile, name in zip(((640, 30), (0, 30 + max(480, h)), (640, 30 + max(480, h))), tiles[1:], CAMS):
        sheet.paste(tile, (x, y))
        ImageDraw.Draw(sheet).text((x + 4, y + 4), name, fill="yellow")
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 8), title, fill="black")
    draw.text((6, 34), "overview (review only)", fill="yellow")
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


def _seeds(task: str, tier: str, n: int) -> tuple[list[int], str]:
    path = Path(__file__).resolve().parents[1] / "seeds" / f"{task}.json"
    if path.exists():
        dev = json.loads(path.read_text()).get(tier, {}).get("dev", [])
        if dev:
            return dev[:n], f"validated ({len(dev)} dev seeds)"
    return list(range(n)), "NOT validated (seeds 0..)"


def main(argv: list[str] | None = None) -> None:
    from dapm_bench.sim.world import RealtimeTwin, prepare
    from dapm_bench.tasks import bench_tasks

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tasks", nargs="+", default=["bench_v0"])
    parser.add_argument("--tier", choices=("easy", "hard"), default="easy")
    parser.add_argument("--per-task", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    tasks = bench_tasks(args.tasks)
    prepare()
    lines = [f"# Scenes ({args.tier})", ""]
    for task in tasks:
        seeds, note = _seeds(task, args.tier, args.per_task)
        lines += [f"## {task}", "", f"Seeds: {seeds} — {note}", ""]
        for seed in seeds:
            world = RealtimeTwin()
            try:
                facts = world.open_task(task, seed, args.tier)
                world.start("paused", 1.0)
                name = f"{task}_{args.tier}_{seed}.png"
                render_episode(world, args.out / name, title=f"{task} [{args.tier}] seed {seed}")
                lines += [f"- seed {seed}: “{facts['instruction']}”", "", f"  ![]({name})", ""]
            except Exception as exc:  # noqa: BLE001 - a broken scene is reported, the rest still render
                lines += [f"- seed {seed}: FAILED to build: {type(exc).__name__}: {exc}", ""]
            finally:
                world.close()
    (args.out / f"index_{args.tier}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.out / f"index_{args.tier}.md")


if __name__ == "__main__":
    main()
