"""Build the R3 2D opening redesign (pre-run fix, 2026-12-03).

Every R3 maze opens with switch s0 (2,1), rotating tiles (3,1) (4,1) (5,1) and
gate g0 (6,1) in a one-cell corridor. An agent that reaches the gate with s0
off and walks back towards the switch is carried between the two adjacent
rotating tiles (5,1) and (4,1) and never gets there (scripts/r3_opening_retry.py).

The default layout, ``no_middle_rotator``, makes the middle tile (4,1) plain
floor, so no two rotating tiles touch. In the five mazes with disappearing floor
the freed cell is also a stable tile (floor that never disappears, already used
by two R3 mazes); otherwise it would seal once crossed and cut the agent off
from the switch for good. Nothing else changes: walls, keys, doors, switches,
gates, the other rotating tiles, rules, goal and max_steps stay as they are.
``--layout no_opening_rotators`` frees all three tiles instead.

Writes the variant JSONs and a manifest, validates every variant (task validator:
beatable, optimal steps) and prints the optimal length before and after.

    python scripts/build_r3_opening_redesign.py                 # writes gridworld/fixtures/r3_opening/ + manifest
    python scripts/build_r3_opening_redesign.py --check         # rebuild in memory, fail if the files differ
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from gridworld.task_spec import TaskSpecification  # noqa: E402
from gridworld.task_validator import compute_difficulty  # noqa: E402
from scripts.r3_opening_retry import LAYOUTS, check_opening  # noqa: E402

SRC_MANIFEST = REPO / "gridworld/fixtures/manifest.r3_as_run.json"
OUT_DIR = REPO / "gridworld/fixtures/r3_opening"
SUFFIX = {"no_middle_rotator": "_opening", "no_opening_rotators": "_opening_norot"}
NOTE = {
    "no_middle_rotator": "the middle opening rotating tile (4,1) is plain floor",
    "no_opening_rotators": "the three opening rotating tiles (3,1) (4,1) (5,1) are plain floor",
}


def make_variant(d: dict, layout: str) -> dict:
    check_opening(d)
    v = LAYOUTS[layout](d)
    v["task_id"] = d["task_id"] + SUFFIX[layout]
    stable = " (stable: it never disappears)" if v["rules"].get("disappear_after") is not None else ""
    v["description"] = (d["description"] + f" Pre-run redesign (2026-12-03): {NOTE[layout]}{stable}, so an agent "
                        "that reaches the opening gate with the switch off can walk back to the switch; "
                        "everything else is unchanged.")
    v.setdefault("metadata", {})["variant_of"] = d["task_id"]
    v["metadata"]["variant"] = f"opening_{layout}"
    return v


def build(layout: str) -> tuple[dict[Path, str], list[dict]]:
    man = json.loads(SRC_MANIFEST.read_text())
    files, tasks, report = {}, [], []
    manifest_path = REPO / f"gridworld/fixtures/manifest.r3{SUFFIX[layout]}.json"
    for t in man["tasks"]:
        d = json.loads((REPO / t["source"]).read_text())
        v = make_variant(d, layout)
        out = OUT_DIR / f"{v['task_id']}.json"
        files[out] = json.dumps(v, indent=2) + "\n"
        tasks.append({**t, "task_id": v["task_id"], "source": str(out.relative_to(REPO)), "variant_of": t["task_id"]})
        so, sv = TaskSpecification.from_dict(d), TaskSpecification.from_dict(v)
        ok_o, _ = so.validate()
        ok_v, errs_v = sv.validate()
        ro, rv = compute_difficulty(so), compute_difficulty(sv)
        report.append({"task": t["task_id"], "level": t["level"], "beatable": rv.is_beatable, "spec_ok": ok_v or not ok_o,
                       "spec_errors": errs_v, "optimal_orig": ro.optimal_steps, "optimal_var": rv.optimal_steps})
    files[manifest_path] = json.dumps({
        "description": f"R3 M11-M14 with the 2D opening redesign: {NOTE[layout]} (pre-run fix, 2026-12-03). "
                       "Built by scripts/build_r3_opening_redesign.py from manifest.r3_as_run.json; nothing else changed.",
        "tasks": tasks}, indent=2) + "\n"
    return files, report


def main(argv=None) -> int:
    from scripts import r3_mazes

    r3_mazes.ensure()  # the mazes are generated from the ogbench submodule, not tracked
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--layout", default="no_middle_rotator", choices=list(SUFFIX))
    ap.add_argument("--check", action="store_true", help="compare with the files on disk instead of writing")
    a = ap.parse_args(argv)
    files, report = build(a.layout)
    for r in report:
        print(f"{r['level']} {r['task'].replace('25x25_dense_kr_sg_kb_', ''):48} beatable={r['beatable']} "
              f"spec_ok={r['spec_ok']} optimal {r['optimal_orig']} -> {r['optimal_var']}")
    bad = [r for r in report if not (r["beatable"] and r["spec_ok"])]
    if a.check:
        stale = [p for p, text in files.items() if not p.exists() or p.read_text() != text]
        print(f"{len(files)} files; {len(stale)} differ from a fresh build: {[str(p.relative_to(REPO)) for p in stale]}")
        return 1 if stale or bad else 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for p, text in files.items():
        p.write_text(text)
    print(f"wrote {len(files)} files; {len(bad)} variants not beatable or not valid")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
