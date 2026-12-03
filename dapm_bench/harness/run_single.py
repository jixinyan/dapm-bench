"""One single-agent HexaShell episode on the real-time server: the baseline.

    python -m dapm_bench.harness.run_single --task T --seed S --sim-socket SOCK --out DIR [--config FILE] [--set k=v ...]

The server (``python -m dapm_bench.sim.server``) must be listening on SOCK with the episode's tier.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .session import DEFAULT_CONFIG, PausedSession, RealtimeSession, make_episode


def summary(episode) -> dict:
    out = {"record": str(episode.rec.dir), "end": episode.end, "turns": episode.turns}
    result = Path(episode.rec.dir) / "result.json"
    if result.exists():
        data = json.loads(result.read_text())
        out.update({k: data.get(k) for k in ("task", "seed", "success", "step", "step_limit", "errors")})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dapm_bench.harness.run_single", description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--sim-socket", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--paused", action="store_true",
                    help="HexaShell's own prompt (the world stands still while it thinks), for a --mode paused server")
    ap.add_argument("--oracle", action="store_true",
                    help="let cells ask robot._call('oracle') (feasibility solvers only; the server needs --oracle)")
    args = ap.parse_args(argv)
    episode = make_episode(args.task, args.seed, sim_socket=args.sim_socket, out=Path(args.out), overrides=args.set,
                           config=args.config, session_cls=PausedSession if args.paused else RealtimeSession)
    episode.session.oracle = args.oracle
    episode.run()
    print(json.dumps(summary(episode), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
