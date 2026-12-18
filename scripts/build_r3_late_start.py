"""Build the start-beside-the-blue-key variant for Opus (probe, 2026-11-26; not run).

From the exclusive-key no-switch variant: the agent starts at (15,3), facing
east, one cell west of the blue key kB (16,3); gate g1 (9,11) starts open and
its switch s1 (11,3) is removed (with g1 open, toggling s1 would only close it
again). Everything else is unchanged. This isolates the exclusive-key decision
(decoy DB2 (14,21) vs real DB (17,23)) for an episode Opus can afford.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.r3_corridor_cuts import plan, signature  # noqa: E402
from gridworld.task_spec import TaskSpecification  # noqa: E402
from gridworld.task_validator import compute_difficulty  # noqa: E402

SRC = REPO / "gridworld/fixtures/r3_noswitch/25x25_dense_kr_sg_kb_irreversible_exclusive_key_0_noswitch.json"
OUT = REPO / "gridworld/fixtures/r3_noswitch/late"


def make_variant(d: dict) -> dict:
    """The exclusive-key no-switch maze ``d`` with the late start."""
    v = copy.deepcopy(d)
    m = v["mechanisms"]
    assert [s["id"] for s in m["switches"]] == ["s1"] and m["switches"][0]["controls"] == ["g1"]
    m["switches"] = []
    (g1,) = [g for g in m["gates"] if g["id"] == "g1"]
    g1["initial_state"] = "open"
    assert d["maze"]["start"] == [1, 1]
    v["maze"]["start"] = [15, 3]
    v["task_id"] = d["task_id"] + "_late_bluekey"
    v["description"] = d["description"] + (" Late-start variant: agent starts at (15,3) facing the blue key (16,3); "
                                           "gate g1 starts open and switch s1 is removed.")
    v["metadata"] = {**d["metadata"], "variant": "late_start_blue_key", "variant_of": d["task_id"]}
    return v


def main() -> int:
    from scripts import r3_mazes

    r3_mazes.ensure()
    d = json.loads(SRC.read_text())
    v = make_variant(d)
    spec = TaskSpecification.from_dict(v)
    ok, errs = spec.validate()
    rep = compute_difficulty(spec)
    p = plan(v)
    sig = signature(p)[0]
    decoy = next((i for i, pos in enumerate(p.positions) if tuple(pos) == (13, 21)), None)
    print({"spec_ok": ok, "errors": errs, "beatable": rep.is_beatable, "optimal": len(p.actions),
           "reach_decoy_cell_at": decoy, "first_events": sig[:6]})
    assert ok and rep.is_beatable and p.success and decoy is not None
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{v['task_id']}.json"
    path.write_text(json.dumps(v, indent=2) + "\n")
    (REPO / "gridworld/fixtures/manifest.r3_late.json").write_text(json.dumps({
        "description": "R3 exclusive-key late-start variant (probe, 2026-11-26). Built by scripts/build_r3_late_start.py.",
        "tasks": [{"task_id": v["task_id"], "level": "M12", "factors": ["irreversible_exclusive_key"],
                   "source": str(path.relative_to(REPO)), "variant_of": d["task_id"]}]}, indent=2) + "\n")
    base = json.loads((REPO / "gridworld/fixtures/run_config.r3_2d.json").read_text())
    mc = dict(base["models"]["claude_opus55"]); mc["tasks"] = [v["task_id"]]
    mc["spend_cap_usd"] = "SET_BEFORE_LAUNCH"; mc["worker_concurrency"] = 1; mc["max_in_flight"] = 1
    budget = int(round(decoy * 1.5)) + 5
    (OUT / "run_config.probe_O3_late.json").write_text(json.dumps({
        "description": f"R3 probe O3 (built, NOT approved to run): Opus 5.5, 2D, late start beside the blue key, hidden budget {budget}.",
        "manifest": "gridworld/fixtures/manifest.r3_late.json",
        "experiment_config": {**base["experiment_config"], "death_portal_recovers": False, "probe_step_budget": budget},
        "models": {"claude_opus55": mc}}, indent=2) + "\n")
    print("budget", budget, "->", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
