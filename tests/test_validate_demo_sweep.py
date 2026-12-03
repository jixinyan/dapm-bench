"""scripts/validate_demo.sh's card snapshot: few nvidia-smi calls (each takes the driver's lock)."""

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAKE = """#!/bin/sh
echo "$*" >> "{log}"
case "$*" in
  *--query-gpu=*) i=0; while [ $i -lt 8 ]; do echo "$i, GPU-fake-$i, 20000"; i=$((i+1)); done ;;
  *--query-compute-apps=*) ;;
  -L) i=0; while [ $i -lt 8 ]; do echo "GPU $i: fake (UUID: GPU-fake-$i)"; i=$((i+1)); done ;;
esac
"""


def _dry_run(tmp_path):
    log = tmp_path / "calls.log"
    fake = tmp_path / "bin" / "nvidia-smi"
    fake.parent.mkdir()
    fake.write_text(FAKE.format(log=log))
    fake.chmod(0o755)
    env = {**os.environ, "NVIDIA_SMI_REAL": str(fake), "PATH": f"{fake.parent}:{os.environ['PATH']}"}
    out = subprocess.run(["bash", str(ROOT / "scripts/validate_demo.sh"), "--dry-run", "--tasks", "shell_game"],
                         capture_output=True, text=True, env=env, cwd=ROOT, timeout=120)
    calls = log.read_text().splitlines() if log.exists() else []
    return out, calls


def test_a_snapshot_reads_every_card_in_two_nvidia_smi_calls(tmp_path):
    out, calls = _dry_run(tmp_path)
    assert len(calls) <= 2, calls
    assert "card 3: free 20000 MB" in out.stdout
    assert "card 2:" not in out.stdout          # card 2 is faulty: left out of GPUS (2026-11-24)
