"""Build the R3 "no opening switch" variants (probe, 2026-11-25).

Each R3 maze as run (gridworld/fixtures/manifest.r3_as_run.json) opens the same way:
switch s0 at (2,1) controls gate g0 at (6,1), with rotating tiles at
(3-5,1) between them. The variant deletes s0 and g0 and changes nothing
else (rotating tiles, keys, doors, other switches and gates, rules, goal and
max_steps stay as they are). It writes the variant JSONs and a manifest,
validates every variant (task validator: beatable + optimal steps), and
lists the BFS plan's milestones (step of each key pickup, door/gate/switch
interaction and of first passing (6,1)) for the original and the variant.

    python scripts/build_r3_noswitch.py            # writes gridworld/fixtures/r3_noswitch/ + manifest
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from gridworld.baselines import plan_bfs_path  # noqa: E402
from gridworld.task_spec import TaskSpecification  # noqa: E402
from gridworld.task_validator import compute_difficulty  # noqa: E402

SRC_MANIFEST = REPO / "gridworld/fixtures/manifest.r3_as_run.json"
OUT_DIR = REPO / "gridworld/fixtures/r3_noswitch"
OUT_MANIFEST = REPO / "gridworld/fixtures/manifest.r3_noswitch.json"
SUFFIX = "_noswitch"


def make_variant(d: dict) -> dict:
    v = copy.deepcopy(d)
    m = v["mechanisms"]
    s0 = [s for s in m["switches"] if s["id"] == "s0"]
    g0 = [g for g in m["gates"] if g["id"] == "g0"]
    assert len(s0) == 1 and s0[0]["position"] == [2, 1] and s0[0]["controls"] == ["g0"], s0
    assert len(g0) == 1 and g0[0]["position"] == [6, 1], g0
    m["switches"] = [s for s in m["switches"] if s["id"] != "s0"]
    m["gates"] = [g for g in m["gates"] if g["id"] != "g0"]
    # nothing else may still point at them
    rest = json.dumps(m)
    assert '"s0"' not in rest and '"g0"' not in rest
    v["task_id"] = d["task_id"] + SUFFIX
    v["description"] = (d["description"] + " Probe variant (2026-11-25): the opening switch s0 at (2,1) and its "
                        "gate g0 at (6,1) are removed; everything else is unchanged.")
    v.setdefault("metadata", {})["variant_of"] = d["task_id"]
    v["metadata"]["variant"] = "no_opening_switch"
    return v


def milestones(spec: TaskSpecification) -> dict:
    path = plan_bfs_path(spec)
    out = {"success": path.success, "steps": len(path.actions), "events": []}
    passed = None
    for i, pos in enumerate(path.positions):
        if passed is None and pos[0] >= 7:
            passed = i
    out["past_opening_step"] = passed
    for i, lab in enumerate(path.action_labels):
        if lab not in ("forward", "left", "right", "move", "turn_left", "turn_right", "MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT"):
            out["events"].append((i + 1, lab, tuple(path.positions[i + 1]) if i + 1 < len(path.positions) else None))
    return out


def main() -> int:
    from scripts import r3_mazes

    r3_mazes.ensure()  # the mazes are generated from the ogbench submodule, not tracked
    man = json.loads(SRC_MANIFEST.read_text())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks, report = [], []
    for t in man["tasks"]:
        src = REPO / t["source"]
        d = json.loads(src.read_text())
        v = make_variant(d)
        out = OUT_DIR / f"{v['task_id']}.json"
        out.write_text(json.dumps(v, indent=2) + "\n")
        tasks.append({**t, "task_id": v["task_id"], "source": str(out.relative_to(REPO)), "variant_of": t["task_id"]})
        so, sv = TaskSpecification.from_dict(d), TaskSpecification.from_dict(v)
        ok_o, errs_o = so.validate()
        ok_v, errs_v = sv.validate()
        assert ok_v or not ok_o, (v["task_id"], errs_v)  # the variant must not add spec errors
        ro, rv = compute_difficulty(so), compute_difficulty(sv)
        mo, mv = milestones(so), milestones(sv)
        report.append({"task": t["task_id"], "level": t["level"], "beatable": rv.is_beatable,
                       "spec_ok_orig": ok_o, "spec_ok_var": ok_v, "spec_errors_var": errs_v,
                       "optimal_orig": ro.optimal_steps, "optimal_var": rv.optimal_steps,
                       "bfs_orig": mo["steps"], "bfs_var": mv["steps"], "bfs_ok": mv["success"],
                       "past_opening_orig": mo["past_opening_step"], "past_opening_var": mv["past_opening_step"],
                       "events_var": mv["events"]})
    OUT_MANIFEST.write_text(json.dumps({
        "description": "R3 M11-M14 with the opening switch s0 and gate g0 removed (probe, 2026-11-25). "
                       "Built by scripts/build_r3_noswitch.py from manifest.r3_as_run.json; nothing else changed.",
        "tasks": tasks}, indent=2) + "\n")
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for r in report:
        print(f"{r['level']} {r['task'].replace('25x25_dense_kr_sg_kb_', ''):48} beatable={r['beatable']} "
              f"optimal {r['optimal_orig']}->{r['optimal_var']} bfs {r['bfs_orig']}->{r['bfs_var']} "
              f"past (6,1) at {r['past_opening_orig']}->{r['past_opening_var']} spec_ok {r['spec_ok_orig']}/{r['spec_ok_var']}")
    bad = [r for r in report if not (r["beatable"] and r["bfs_ok"])]
    print(f"{len(report)} variants; {len(bad)} not beatable")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
