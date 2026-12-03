import subprocess

from conftest import HEXASHELL

HEXASHELL_COMMIT = "e0190dd"


def test_hexashell_pinned():
    head = subprocess.run(["git", "-C", str(HEXASHELL), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    assert head.startswith(HEXASHELL_COMMIT)


def test_hexashell_wire_importable():
    import hexashell.benches.wire  # noqa: F401
