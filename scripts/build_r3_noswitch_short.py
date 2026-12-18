"""Build shortened no-switch variants (probe, 2026-11-25).

Takes the greedy pre-decision corridor cuts found by scripts/r3_corridor_cuts.py
(gridworld/fixtures/r3_noswitch/corridor_cuts.json, not committed: run that script
first, ~10+ minutes) and removes exactly those
wall cells from the no-switch variant. Nothing else changes. Each short variant
must be BFS-beatable, keep the same ordered mechanism interactions as its
no-switch parent, and reach the decision point earlier.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.r3_corridor_cuts import DECISION, plan, signature  # noqa: E402
from gridworld.task_validator import compute_difficulty  # noqa: E402
from gridworld.task_spec import TaskSpecification  # noqa: E402

VAR = REPO / "gridworld/fixtures/r3_noswitch"
OUT = VAR / "short"
# The cuts r3_corridor_cuts.py found on 2026-11-25, in the order found; the three probe mazes were
# built with these. scripts/r3_mazes.py rebuilds the mazes from them without the 10+ minute search.
CUTS = {"irreversible_exclusive_key": [[14, 3], [8, 1]], "planning_drop": [[8, 1], [14, 3]],
        "planning_portal_chain": [[8, 1], [16, 2]]}


def make_variant(d: dict, cells: list) -> dict:
    """The no-switch maze ``d`` with the wall cells ``cells`` opened."""
    v = copy.deepcopy(d)
    cells = [list(c) for c in cells]
    before = len(v["maze"]["walls"])
    v["maze"]["walls"] = [w for w in v["maze"]["walls"] if w not in cells]
    assert len(v["maze"]["walls"]) == before - len(cells)
    v["task_id"] = d["task_id"] + "_short"
    v["description"] = d["description"] + f" Short variant: wall cells {cells} opened (corridor cuts before the decision point)."
    v["metadata"] = {**d["metadata"], "variant": "no_opening_switch_short", "corridor_cuts": cells, "variant_of": d["task_id"]}
    return v


def main() -> int:
    from scripts import r3_mazes

    r3_mazes.ensure()
    cuts = json.loads((VAR / "corridor_cuts.json").read_text())
    OUT.mkdir(exist_ok=True)
    tasks, rows = [], []
    for factor, info in cuts.items():
        parent_id = f"25x25_dense_kr_sg_kb_{factor}_0_noswitch"
        d = json.loads((VAR / f"{parent_id}.json").read_text())
        cells = [list(c) for c in info["greedy_cuts"]]
        v = make_variant(d, cells)
        pb, pv = plan(d), plan(v)
        ok = compute_difficulty(TaskSpecification.from_dict(v)).is_beatable
        same = signature(pv)[:2] == signature(pb)[:2]
        dec = DECISION[factor]
        rows.append({"task": v["task_id"], "beatable": ok, "same_interactions": same, "cuts": cells,
                     "optimal": [len(pb.actions), len(pv.actions)], "decision_step": [dec(pb), dec(pv)]})
        assert ok and pv.success and same and dec(pv) < dec(pb), rows[-1]
        path = OUT / f"{v['task_id']}.json"
        path.write_text(json.dumps(v, indent=2) + "\n")
        tasks.append({"task_id": v["task_id"], "level": "M12", "factors": [factor], "source": str(path.relative_to(REPO)),
                      "variant_of": parent_id})
        print(rows[-1])
    (REPO / "gridworld/fixtures/manifest.r3_noswitch_short.json").write_text(json.dumps({
        "description": "Shortened R3 no-switch variants (probe, 2026-11-25): pre-decision corridor cuts only. "
                       "Built by scripts/build_r3_noswitch_short.py.", "tasks": tasks}, indent=2) + "\n")
    (OUT / "report.json").write_text(json.dumps(rows, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
