"""Report on the R3 opening smoke (free, local): did the model fail the opening, walk back
and turn the switch on, and what did it hit next?

    PYTHONPATH=<worktree> python scripts/report_r3_opening_smoke.py --smoke artifacts/r3_opening_smoke/2d-<sha> \
        [--baseline <results>/r3-20261114/frontier-smoke-20261128/r3-2d] [--json out.json]

One row per episode.json under --smoke, and under --baseline: the frontier smoke's
GPT-6.2 Astra 2D episodes on the old opening, each one this smoke's twin.

Columns:
  opening: "passed first try", "failed, then switch on" (a retry that worked),
    "failed, back on the switch, never on", or "failed, never back on the switch".
    A failure is reaching the gate's front cell (5,1) with the opening switch off.
  fail@: the step of the first failure. back@: the first step the agent stands on the
    switch again after it. on@: the first step the switch is on. fail_to_on: on@ - fail@
    (the stall rule allows 30; the fastest is 10 on R3's opening and 6-9 on the
    redesign; R3's recoveries took 14-30 in 2D). past_gate@: the first step on (7,1).
  then: what the episode reached after the opening: keys collected, doors and gates
    open at the end, distinct cells visited.
  end: end reason and steps used; stall: stall count at the end / K (recomputed with
    the runtime's own progress signature); left: step budget minus steps used.
  spend: USD at GPT-6.2 Astra's prices on the tier each call was served on.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from interface.agents.openai_agent import long_context_price_for, price_for, usage_cost_usd  # noqa: E402
from interface.progress_watchdog import _progress_signature  # noqa: E402

SWITCH, GATE_FRONT, PAST_GATE = (2, 1), (5, 1), (7, 1)
PREFIX = "25x25_dense_kr_sg_kb_"


def _ns(state: dict) -> SimpleNamespace:
    return SimpleNamespace(
        agent_position=state["agent_position"], agent_carrying=state.get("agent_carrying"),
        collected_keys=state.get("collected_keys") or [], open_doors=state.get("open_doors") or [],
        active_switches=state.get("active_switches") or [], open_gates=state.get("open_gates") or [],
        block_positions=state.get("block_positions") or {}, key_positions=state.get("key_positions") or {},
        explored_cells=state.get("explored_cells") or [], observability_mode=state.get("observability_mode", "full"))


def opening_switch(e: dict) -> str:
    for s in e["task_spec"]["mechanisms"].get("switches", []):
        if tuple(s["position"]) == SWITCH:
            return s["id"]
    raise ValueError("no switch at the opening (2,1)")


def opening(steps: list[dict], switch_id: str) -> dict:
    """Opening facts from the logged steps: (step number, position, switch on) per step."""
    fail = back = on = past = None
    for s in steps:
        n, st = s["env_step_count"], s["state_after"]
        pos, is_on = tuple(st["agent_position"]), switch_id in (st.get("active_switches") or [])
        if on is None and is_on:
            on = n
        if fail is None and on is None and pos == GATE_FRONT and not is_on:
            fail = n
        if fail is not None and back is None and n > fail and pos == SWITCH:
            back = n
        if past is None and pos == PAST_GATE:
            past = n
    if fail is None:
        verdict = "passed first try" if on is not None else "never reached the gate"
    elif on is not None:
        verdict = "failed, then switch on"
    elif back is not None:
        verdict = "failed, back on the switch, never on"
    else:
        verdict = "failed, never back on the switch"
    return {"opening": verdict, "fail@": fail, "back@": back, "on@": on, "past_gate@": past,
            "fail_to_on": (on - fail) if fail is not None and on is not None else None}


def stall_at_end(e: dict, steps: list[dict]) -> int:
    seen, count = {_progress_signature(_ns(e["initial_state"]))}, 0
    for s in steps:
        sig = _progress_signature(_ns(s["state_after"]))
        if sig in seen:
            count += 1
        else:
            seen.add(sig)
            count = 0
    return count


def spend(e: dict) -> float:
    total = 0.0
    for q in e["transcript"]:
        if q.get("kind") != "query":
            continue
        meta = q.get("api_meta") or {}
        model, tier = meta.get("model", "gpt-6.2-astra"), meta.get("service_tier")
        total += usage_cost_usd(q.get("usage"), price_for(model, tier), long_context_price_for(model, tier))
    return total


def row(path: str, source: str) -> dict:
    e = json.load(open(path))
    steps = [t for t in e["transcript"] if t.get("kind") == "step"]
    k = (e.get("config") or {}).get("progress_stall_k") or 30
    final = steps[-1]["state_after"] if steps else e["initial_state"]
    max_steps = final.get("max_steps") or e["initial_state"].get("max_steps")
    maze = e["task_spec"]["task_id"].removeprefix(PREFIX).removesuffix("_opening").removesuffix("_0")
    return {
        "source": source, "maze": maze, **opening(steps, opening_switch(e)),
        "keys": sorted(final.get("collected_keys") or []), "doors_open": sorted(final.get("open_doors") or []),
        "gates_open": sorted(final.get("open_gates") or []),
        "cells": len({tuple(e["initial_state"]["agent_position"])}
                     | {tuple(s["state_after"]["agent_position"]) for s in steps}),
        "end": e.get("end_reason"), "success": bool(e.get("success")), "steps": e.get("steps_used"),
        "stall": f"{stall_at_end(e, steps)}/{k}", "left": (max_steps - e["steps_used"]) if max_steps else None,
        "spend_usd": round(spend(e), 2),
    }


def rows(root: str, source: str, model: str = "gpt-6.2-astra") -> list[dict]:
    paths = sorted(p for p in glob.glob(f"{root}/**/episode.json", recursive=True) if model in p or source == "smoke")
    return [row(p, source) for p in paths]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", required=True)
    ap.add_argument("--baseline", help="the frontier smoke's r3-2d folder (old opening)")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    out = rows(a.smoke, "smoke")
    if a.baseline:
        mazes = {r["maze"] for r in out}
        out += [r for r in rows(a.baseline, "old opening") if r["maze"] in mazes]
    cols = ["source", "maze", "opening", "fail@", "back@", "on@", "fail_to_on", "past_gate@", "keys", "doors_open",
            "gates_open", "cells", "end", "steps", "stall", "left", "spend_usd"]
    print(" | ".join(cols))
    for r in sorted(out, key=lambda r: (r["maze"], r["source"] != "smoke")):
        print(" | ".join(str(r[c]) for c in cols))
    print(f"smoke spend: ${sum(r['spend_usd'] for r in out if r['source'] == 'smoke'):.2f}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
