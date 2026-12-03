"""GPU cards and job slots for the pipeline's simulator jobs.

    python -m dapm_bench.validate.gpus run [--cards 0,1,3,4] -- CMD ...

At most MAX_JOBS jobs hold a slot at once (flock files in /tmp/dapm_r1_slots, shared by every process of the
pipeline); each runs on the candidate card with the most free memory, if it has >= MIN_FREE_MB. Candidates:
``$DAPM_GPUS`` (a comma list; card 0 if unset). A card in ``$DAPM_GPUS_AVOID`` is never used, even when listed (a
faulty card, or one another project holds).
"""

from __future__ import annotations

import argparse
import fcntl
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

def _cards(text: str | None) -> tuple[str, ...]:
    return tuple(c for c in (x.strip() for x in (text or "").split(",")) if c)


FORBIDDEN = _cards(os.environ.get("DAPM_GPUS_AVOID"))


def candidates_from(text: str | None) -> tuple[str, ...]:
    """Cards from a comma list (``$DAPM_GPUS``), less the forbidden one; the default list without it."""
    if not text:
        return CANDIDATES
    return tuple(c for c in _cards(text) if c not in FORBIDDEN)


CANDIDATES = ("0",)
CANDIDATES = candidates_from(os.environ.get("DAPM_GPUS"))
MIN_FREE_MB = 5000
MAX_JOBS = 2
LOCK_DIR = "/tmp/dapm_r1_slots"


def free_mb() -> dict[str, int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    cards = {}
    for line in out.splitlines():
        if "," in line:
            idx, mb = (x.strip() for x in line.split(",", 1))
            cards[idx] = int(float(mb))
    return cards


def pick_gpu(candidates=CANDIDATES, min_free_mb: int = MIN_FREE_MB) -> str | None:
    """The allowed candidate card with the most free memory, if it has at least ``min_free_mb``."""
    free = free_mb()
    ok = [(free[c], c) for c in candidates if c not in FORBIDDEN and free.get(c, 0) >= min_free_mb]
    return max(ok)[1] if ok else None


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _ahead(queue: Path, ticket: Path) -> list[Path]:
    """Live tickets older than ``ticket``; tickets of processes that are gone are swept."""
    out = []
    for t in sorted(queue.iterdir()):
        if t.name >= ticket.name:
            continue
        try:
            pid = int(t.name.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            continue
        if _alive(pid):
            out.append(t)
        else:
            t.unlink(missing_ok=True)
    return out


@contextmanager
def job_slot(max_jobs: int = MAX_JOBS, lock_dir=LOCK_DIR, poll_s: float = 5, timeout_s: float | None = None,
             gpu_picker=pick_gpu):
    """Hold one of ``max_jobs`` slots and yield a card; wait for both, raise TimeoutError after ``timeout_s``.
    Waiters are served in turn (a ticket in ``lock_dir/queue``): a pipeline that frees a slot and asks again goes
    behind the processes already waiting, which a plain poll would starve."""
    lock_dir = Path(lock_dir)
    queue = lock_dir / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    ticket = queue / f"{time.time_ns():020d}-{os.getpid()}"
    ticket.touch()
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    try:
        while True:
            if not _ahead(queue, ticket):
                for i in range(max_jobs):
                    f = open(lock_dir / f"slot{i}.lock", "w")
                    try:
                        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        f.close()
                        continue
                    card = gpu_picker()
                    if card is None:
                        fcntl.flock(f, fcntl.LOCK_UN)
                        f.close()
                        break
                    ticket.unlink(missing_ok=True)          # served: the next in turn may take another slot
                    try:
                        f.write(f"{os.getpid()} card {card}\n")
                        f.flush()
                        yield card
                    finally:
                        fcntl.flock(f, fcntl.LOCK_UN)
                        f.close()
                    return
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"no free job slot or GPU card within {timeout_s} s")
            time.sleep(poll_s)
    finally:
        ticket.unlink(missing_ok=True)


def card_env(card: str) -> dict:
    return {**os.environ, "HEXA_EGL_DEVICE": card, "CUDA_VISIBLE_DEVICES": card}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run CMD in a job slot on a free card")
    run.add_argument("--cards", default=",".join(CANDIDATES), help="candidate cards (0 for short sim tests only)")
    run.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    cards = tuple(c.strip() for c in args.cards.split(",") if c.strip())
    refused = [c for c in cards if c in FORBIDDEN]
    if refused:
        print(f"refusing cards {','.join(refused)} (never used by this branch)", file=sys.stderr)
    cards = tuple(c for c in cards if c not in FORBIDDEN)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not cards:
        parser.error("need a command after -- and at least one allowed card")
    with job_slot(gpu_picker=lambda: pick_gpu(cards)) as card:
        print(f"[gpus] card {card}: {' '.join(command)}", file=sys.stderr, flush=True)
        return subprocess.run(command, env=card_env(card)).returncode


if __name__ == "__main__":
    sys.exit(main())
