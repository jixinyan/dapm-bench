"""RENDER_GPU, the card that renders, is what the simulator's runtime reads as HEXA_EGL_DEVICE."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def egl_after_import(package: str, **env) -> str:
    base = {k: v for k, v in os.environ.items() if k not in ("RENDER_GPU", "HEXA_EGL_DEVICE", "HEXASHELL_EGL_DEVICE")}
    code = f"import os, {package}; print(os.environ.get('HEXA_EGL_DEVICE'), os.environ.get('HEXASHELL_EGL_DEVICE'))"
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**base, **env}, capture_output=True,
                          text=True, check=True).stdout.strip()


def test_render_gpu_sets_the_runtime_card():
    assert egl_after_import("dapm_bench", RENDER_GPU="3") == "3 3"


def test_without_render_gpu_nothing_changes():
    assert egl_after_import("dapm_bench") == "None None"
    assert egl_after_import("dapm_bench", HEXA_EGL_DEVICE="4") == "4 None"
