"""No R3 maze JSON is tracked in this repo; scripts/r3_mazes.py generates them from the ogbench submodule."""
from __future__ import annotations

import json
import subprocess

from scripts import r3_mazes


def test_generated_mazes_match_their_pinned_hashes():
    """What is rebuilt is byte for byte what R3, its probes and the smokes read."""
    r3_mazes.require()
    files = r3_mazes.build()
    assert r3_mazes.sha256s(files) == json.loads(r3_mazes.HASHES.read_text())
    assert len(files) == 58  # 18 as run, 18 opening, 18 no-switch, 3 short, 1 late start
    assert all(path.read_text() == text for path, text in files.items())


def test_no_r3_maze_json_is_tracked_here():
    out = subprocess.run(["git", "-C", str(r3_mazes.REPO), "ls-files", "--", "gridworld/fixtures", "mazes", "tests"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        import pytest

        pytest.skip("not a git checkout")
    tracked = [p for p in out.stdout.split() if "/25x25_" in p]
    assert tracked == []
    ignored = subprocess.run(["git", "-C", str(r3_mazes.REPO), "check-ignore", *[str(p) for p in r3_mazes.build()]],
                             capture_output=True, text=True).stdout.split() if r3_mazes.available() else None
    assert ignored is None or len(ignored) == 58
