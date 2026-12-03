"""Test setup: the HexaShell checkout (third_party/hexashell, read-only) is importable as ``hexashell``."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEXASHELL = ROOT / "third_party" / "hexashell"
for path in (ROOT, HEXASHELL):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
