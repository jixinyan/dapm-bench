"""The smallest agent for the benchmark: it opens the episode, reads the instruction, takes a picture from every
camera, moves each arm a little and back, and closes. It solves nothing; it shows every request an agent makes.

The evaluator starts it once per episode, after the episode's server is listening:

    python experiments/compare.py --methods custom --tasks shell_game --tiers easy --seeds-per 1 --out results/mine \\
        --agent-cmd "python examples/minimal_agent.py --socket {socket} --task {task} --seed {seed} --out {out}"

Replace the body of ``play`` with your agent: a policy that maps pictures and readings to the 14 targets, a
planner, or an LLM agent calling these requests as tools.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dapm_bench.client import CAMERAS, BenchClient


def play(client: BenchClient, out: Path) -> None:
    print("instruction:", client.facts["instruction"], flush=True)
    obs = client.observe(CAMERAS)
    try:
        from PIL import Image

        for cam, image in obs["images"].items():
            Image.fromarray(np.asarray(image)).save(out / f"start_{cam}.png")
    except ImportError:
        pass
    start = client.start
    home = np.concatenate([start["left"]["joints"][:6], [start["left"]["gripper"]],
                           start["right"]["joints"][:6], [start["right"]["gripper"]]])
    nudge = home.copy()
    nudge[[1, 8]] += 0.1                     # each arm's second joint: a small motion
    for target in (nudge, home):
        if client.over:
            break
        proprio = client.act(target)
        print("left joints now:", np.round(proprio["left"]["joints"][:6], 3), "| status:", client.status, flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--socket", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    with BenchClient(args.socket) as client:
        client.open(args.task, args.seed)
        play(client, args.out)
        (args.out / "result.json").write_text(json.dumps({"agent": "minimal", **client.status}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
