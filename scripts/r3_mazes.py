"""R3 probe maze files this repo does not track: generated from the ogbench submodule.

No M11-M14 maze JSON is committed here; the mazes live only in the maze repo
(the ogbench submodule), to keep their layouts out of this repo. The variants
the no-switch probes ran on are rebuilt on demand, by their builders' own
functions, into gitignored folders under gridworld/fixtures/: r3_noswitch/
(opening switch and gate removed), r3_noswitch/short/ (corridor cuts) and
r3_noswitch/late/ (start beside the blue key).

The tracked manifests (manifest.r3_noswitch.json, manifest.r3_noswitch_short.json,
manifest.r3_late.json) keep naming those paths. gridworld/fixtures/r3_generated.sha256.json
pins the sha256 of every generated file, so what is rebuilt is byte for byte
what the probes read.

    python scripts/r3_mazes.py            # write the files (pytest does this at start-up)
    python scripts/r3_mazes.py --check    # fail if a file is missing or differs from its pinned hash
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

FIXTURES = REPO / "gridworld/fixtures"
HASHES = FIXTURES / "r3_generated.sha256.json"
GENERATED = ("gridworld/fixtures/r3_noswitch/",)
HINT = "R3 probe mazes are built from the ogbench submodule's maze files (git submodule update --init)"


class Unavailable(RuntimeError):
    """The submodule's maze files are not checked out."""


def _tasks(name: str) -> list[dict]:
    return json.loads((FIXTURES / name).read_text())["tasks"]


def _dump(d: dict) -> str:
    return json.dumps(d, indent=2) + "\n"


def available() -> bool:
    return all((REPO / t["source"]).exists() for t in _tasks("manifest.r3.json"))


def build() -> dict[Path, str]:
    """Every generated file's text, keyed by path. Raises Unavailable without the submodule."""
    if not available():
        raise Unavailable(HINT)
    from scripts.build_r3_late_start import make_variant as late_start
    from scripts.build_r3_noswitch import make_variant as no_switch
    from scripts.build_r3_noswitch_short import CUTS, make_variant as short

    files: dict[Path, str] = {}
    by_id = {t["task_id"]: json.loads((REPO / t["source"]).read_text()) for t in _tasks("manifest.r3.json")}
    for t in _tasks("manifest.r3_noswitch.json"):
        by_id[t["task_id"]] = no_switch(by_id[t["variant_of"]])
        files[REPO / t["source"]] = _dump(by_id[t["task_id"]])
    for t in _tasks("manifest.r3_noswitch_short.json"):
        files[REPO / t["source"]] = _dump(short(by_id[t["variant_of"]], CUTS[t["factors"][0]]))
    for t in _tasks("manifest.r3_late.json"):
        files[REPO / t["source"]] = _dump(late_start(by_id[t["variant_of"]]))
    return files


def ensure() -> list[Path]:
    """Write whatever is missing or stale; return the paths written. Raises Unavailable."""
    written = []
    for path, text in build().items():
        if not path.exists() or path.read_text() != text:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            written.append(path)
    return written


def sha256s(files: dict[Path, str]) -> dict[str, str]:
    return {str(p.relative_to(REPO)): hashlib.sha256(t.encode()).hexdigest() for p, t in sorted(files.items())}


def require() -> None:
    """For tests: skip (module or test) when the mazes cannot be generated here."""
    import pytest

    try:
        ensure()
    except Unavailable as exc:
        pytest.skip(str(exc), allow_module_level=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare the files on disk with the pinned hashes")
    ap.add_argument("--write-hashes", action="store_true", help="rewrite the pinned hashes from a fresh build")
    a = ap.parse_args(argv)
    try:
        files = build()
    except Unavailable as exc:
        print(exc, file=sys.stderr)
        return 2
    fresh = sha256s(files)
    if a.write_hashes:
        HASHES.write_text(json.dumps(fresh, indent=2) + "\n")
    pinned = json.loads(HASHES.read_text())
    drift = sorted(k for k in set(fresh) | set(pinned) if fresh.get(k) != pinned.get(k))
    if a.check:
        stale = [str(p.relative_to(REPO)) for p, t in files.items() if not p.exists() or p.read_text() != t]
        print(f"{len(files)} files; {len(stale)} missing or stale: {stale}; {len(drift)} differ from the pinned hashes: {drift}")
        return 1 if stale or drift else 0
    written = ensure()
    print(f"{len(files)} files generated from the ogbench submodule; {len(written)} written; "
          f"{len(drift)} differ from the pinned hashes: {drift}")
    return 1 if drift else 0


if __name__ == "__main__":
    raise SystemExit(main())
