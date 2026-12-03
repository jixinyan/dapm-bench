"""scripts/shim/nvidia-smi answers SAPIEN's bare driver check and passes every real query through."""

import os
import subprocess
from pathlib import Path

SHIM = Path(__file__).resolve().parents[1] / "scripts/shim/nvidia-smi"


def _run(args, tmp_path):
    fake = tmp_path / "real-nvidia-smi"
    fake.write_text('#!/bin/sh\necho "real: $*"\n')
    fake.chmod(0o755)
    env = {**os.environ, "NVIDIA_SMI_REAL": str(fake)}
    return subprocess.run([str(SHIM), *args], capture_output=True, text=True, env=env)


def test_a_bare_redirected_call_returns_at_once(tmp_path):
    out = _run([], tmp_path)
    assert out.returncode == 0 and out.stdout == ""


def test_a_query_goes_to_the_real_tool(tmp_path):
    out = _run(["--query-gpu=index", "--format=csv"], tmp_path)
    assert out.returncode == 0 and out.stdout == "real: --query-gpu=index --format=csv\n"
