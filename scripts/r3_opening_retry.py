"""How long an agent has to retry the R3 opening switch after a first failure.

Every R3 maze as run (gridworld/fixtures/manifest.r3_as_run.json; the pre-run fix
in scripts/build_r3_prerun_fixes.py came out of this analysis) opens the same way, in a
one-cell corridor along row 1: start (1,1), switch s0 (2,1), rotating tiles
(3,1) (4,1) (5,1), gate g0 (6,1). s0 is a toggle switch worked by TOGGLE while
standing on it; g0 is on every route.

Definitions (all searches use gridworld.world_model.apply, the rulebook the env
steps, over the full world state: position, facing, every rotator's direction
(the phase clock), switch/gate state, the phased-floor tick and the floor and
shut timers; the actions are the six the env accepts besides DONE, so an action
that does nothing still counts as a step and still spins the rotators):

* First failure: the agent reaches the gate's front cell (5,1) with s0 off for
  the first time. All 20 R3 2D episodes that ended at the opening did exactly
  this, at step 6. The failure states are every state in which that can happen,
  found by search from the start without ever turning s0 on.
* Steps back: the fewest steps from a failure state until the agent stands on
  the switch again, so that its next action can be TOGGLE.
* Steps to toggle: the fewest steps from a failure state until s0 is on.
* Stall window: the stall rule (interface/progress_watchdog.py) ends the
  episode after K steps in a row with no new progress signature (cell, keys,
  doors, switches, gates; facing and rotator phase do not count). Arriving at
  (5,1) with s0 off is the last new signature the failed agent can make: every
  opening cell with s0 off is then seen, and the gate is shut. The next new one
  is s0 turned on. So the retry must turn s0 on within K steps of the failure,
  and the steps left at the switch are K minus the steps back.
* Walk-back: the obvious way back, done literally: on a plain cell turn until
  facing west, then press forward every step (on a rotating tile forward rides
  the tile's arrow, whatever the agent faces).
* Step budget: the pipeline caps max_steps at 3x the validator's optimal length
  (scripts/run_pipeline.py). Budget left = budget minus the step of the latest
  retry the stall rule allows (fastest failure + K) minus the optimal remainder
  from the switch at that step (validator planner settings: timers off, drop
  beside the pink key only).

Layouts: the maze as it is, and the candidates for the 2D redesign:
``no_middle_rotator`` (4,1) becomes floor, ``no_opening_rotators`` all three
become floor, ``no_opening_switch`` the probe variant that deletes s0 and g0
(scripts/build_r3_noswitch.py; nothing to retry).

    python scripts/r3_opening_retry.py                      # table + CSV, all 18 mazes
    python scripts/r3_opening_retry.py --no-budget          # skip the full-maze searches (fast)
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from collections import deque
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from gridworld.actions import MiniGridActions  # noqa: E402
from gridworld.task_spec import TaskSpecification  # noqa: E402
from gridworld.world_model import TaskPlanningContext, apply, shortest_plan  # noqa: E402

MANIFEST = REPO / "gridworld/fixtures/manifest.r3_as_run.json"
RUN_CONFIG_2D = REPO / "gridworld/fixtures/run_config.r3_2d.json"
OUT_CSV = REPO / "artifacts/r3_opening/retry_window.csv"  # script output, gitignored

START, SWITCH, GATE_FRONT, GATE, PAST_GATE = (1, 1), (2, 1), (5, 1), (6, 1), (7, 1)
OPENING_ROTATORS = ((3, 1), (4, 1), (5, 1))
BUDGET_MULTIPLIER = 3  # scripts/run_pipeline.RUNTIME_MAX_STEPS_OPTIMAL_MULTIPLIER
ACTIONS = tuple(int(a) for a in MiniGridActions if a != MiniGridActions.DONE)
WEST = 2
WALK_BACK_LIMIT = 200


def stall_k() -> int:
    return int(json.loads(RUN_CONFIG_2D.read_text())["experiment_config"]["progress_stall_k"])


def check_opening(d: dict) -> None:
    """Fail loudly if a maze does not open the way this script assumes."""
    m = d["mechanisms"]
    assert tuple(d["maze"]["start"]) == START, d["task_id"]
    s0 = [s for s in m["switches"] if s["id"] == "s0"]
    g0 = [g for g in m["gates"] if g["id"] == "g0"]
    assert len(s0) == 1 and tuple(s0[0]["position"]) == SWITCH and s0[0]["controls"] == ["g0"], d["task_id"]
    assert s0[0]["switch_type"] == "toggle" and s0[0]["initial_state"] == "off", d["task_id"]
    assert len(g0) == 1 and tuple(g0[0]["position"]) == GATE and g0[0]["initial_state"] == "closed", d["task_id"]
    rot = {tuple(p) for p in m["rotating_tiles"]}
    assert set(OPENING_ROTATORS) <= rot, d["task_id"]
    walls = {tuple(w) for w in d["maze"]["walls"]}
    for x in range(1, 7):  # one-cell corridor: wall (or border) above and below
        assert (x, 2) in walls, (d["task_id"], x)


def without_rotators(d: dict, cells, stable: bool = True) -> dict:
    """The rotating tiles at ``cells`` become plain floor.

    With ``stable`` (the default) and disappearing floor in the maze, the freed
    cells are also listed as stable tiles (floor that never disappears, already
    used by two R3 mazes): rotating tiles never disappear, and freed floor that
    did would seal the corridor back to the switch.
    """
    v = copy.deepcopy(d)
    m = v["mechanisms"]
    cells = [tuple(c) for c in cells]
    keep = [(p, r) for p, r in zip(m["rotating_tiles"], m["rotating_initial_directions"]) if tuple(p) not in cells]
    m["rotating_tiles"] = [p for p, _ in keep]
    m["rotating_initial_directions"] = [r for _, r in keep]
    if stable and v["rules"].get("disappear_after") is not None:
        have = [tuple(p) for p in m.get("stable_tiles", [])]
        m["stable_tiles"] = [list(p) for p in have] + [list(c) for c in cells if c not in have]
    return v


def without_opening_switch(d: dict) -> dict:
    from scripts.build_r3_noswitch import make_variant

    return make_variant(d)


LAYOUTS = {
    "current": lambda d: copy.deepcopy(d),
    "no_middle_rotator": lambda d: without_rotators(d, [(4, 1)]),
    "no_opening_rotators": lambda d: without_rotators(d, OPENING_ROTATORS),
    "no_opening_switch": without_opening_switch,
}
# What the stable tiles are for: the same candidates with freed floor that can disappear.
UNSTABLE_LAYOUTS = {
    "no_middle_rotator_unstable": lambda d: without_rotators(d, [(4, 1)], stable=False),
    "no_opening_rotators_unstable": lambda d: without_rotators(d, OPENING_ROTATORS, stable=False),
}
# Freeing the first or the last tile instead of the middle one leaves two rotating tiles touching.
OTHER_SINGLE_TILE_LAYOUTS = {
    "no_first_rotator": lambda d: without_rotators(d, [(3, 1)]),
    "no_last_rotator": lambda d: without_rotators(d, [(5, 1)]),
}
ALL_LAYOUTS = {**LAYOUTS, **UNSTABLE_LAYOUTS, **OTHER_SINGLE_TILE_LAYOUTS}


def s0_on(state) -> bool:
    return "s0" in state.active_switches


def first_failures(ctx: TaskPlanningContext) -> list:
    """Every state in which the agent first reaches (5,1) with s0 never turned on."""
    start = ctx.initial_state()
    seen, queue, found = {start}, deque([start]), set()
    while queue:
        state = queue.popleft()
        for action in ACTIONS:
            nxt = apply(ctx, state, action)
            if s0_on(nxt):
                continue
            assert nxt.agent_pos[0] <= GATE_FRONT[0] and nxt.agent_pos[1] == 1, "left the opening with g0 shut"
            if nxt.agent_pos == GATE_FRONT:
                found.add(nxt)
                continue
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return sorted(found, key=lambda s: (s.rotator_dirs, s.agent_dir, s.tick))


def plan_until(ctx: TaskPlanningContext, src, goal, limit: int = 400) -> list[int] | None:
    """A shortest action list from ``src`` to a state satisfying ``goal`` (exhaustive BFS)."""
    if goal(src):
        return []
    parent = {src: None}
    queue = deque([(src, 0)])
    while queue:
        state, n = queue.popleft()
        if n >= limit:
            continue
        for action in ACTIONS:
            nxt = apply(ctx, state, action)
            if nxt in parent:
                continue
            parent[nxt] = (state, action)
            if goal(nxt):
                plan = []
                while parent[nxt] is not None:
                    nxt, a = parent[nxt]
                    plan.append(a)
                return plan[::-1]
            queue.append((nxt, n + 1))
    return None


def steps_until(ctx: TaskPlanningContext, src, goal, limit: int = 400) -> int | None:
    """Fewest steps from ``src`` to a state satisfying ``goal`` (exhaustive BFS)."""
    plan = plan_until(ctx, src, goal, limit)
    return None if plan is None else len(plan)


def earliest_failure_step(ctx: TaskPlanningContext) -> int:
    return steps_until(ctx, ctx.initial_state(), lambda s: s.agent_pos == GATE_FRONT and not s0_on(s))


def walk_back(ctx: TaskPlanningContext, src) -> tuple[int | None, str]:
    """Face west and press forward every step; return (steps to the switch or None, x-trail)."""
    state, trail = src, [src.agent_pos[0]]
    for n in range(1, WALK_BACK_LIMIT + 1):
        on_rotator = state.agent_pos in ctx.rotating_index
        action = MiniGridActions.MOVE_FORWARD if on_rotator or state.agent_dir == WEST else MiniGridActions.TURN_LEFT
        state = apply(ctx, state, int(action))
        trail.append(state.agent_pos[0])
        if state.agent_pos == SWITCH:
            return n, "".join(map(str, trail))
    return None, "".join(map(str, trail[:24])) + "..."


def validator_optimal(spec: TaskSpecification) -> int:
    from gridworld.task_validator import compute_difficulty

    return int(compute_difficulty(spec).optimal_steps)


def remainder_after_toggle(spec: TaskSpecification, toggle_step: int) -> int:
    """Optimal steps to the goal from the switch, s0 just turned on at ``toggle_step``.

    Same planner settings as the validator's optimal (gridworld.baselines). Every
    clock in the state (rotators, phased tick) is a function of the step count,
    so the state is the start state advanced ``toggle_step`` steps with the agent
    on the switch; the facing that gives the shortest remainder is taken.
    """
    ctx = TaskPlanningContext(spec, drop_available=True, drop_beside_key_only=True, timers=False)
    s = ctx.initial_state()
    dirs = tuple((d + toggle_step) % 4 for d in s.rotator_dirs)
    tick = toggle_step % ctx.phase_period if ctx.phased else 0
    active = s.active_switches | {"s0"}
    best = None
    for facing in range(4):
        st = replace(s, agent_pos=SWITCH, agent_dir=facing, rotator_dirs=dirs, tick=tick,
                     active_switches=active, open_gates=ctx.recompute_open_gates(active))
        actions, end, _ = shortest_plan(ctx, st, lambda x: x.agent_pos == ctx.goal, max_states=2_000_000)
        assert end is not None, (spec.task_id, toggle_step, facing)
        best = len(actions) if best is None else min(best, len(actions))
    return best


def analyse(d: dict, layout: str, k: int, budget: bool = True) -> dict:
    v = ALL_LAYOUTS[layout](d)
    spec = TaskSpecification.from_dict(v)
    ctx = TaskPlanningContext(spec)
    row = {"maze": d["task_id"], "layout": layout, "stall_k": k,
           "rotators_at_opening": "".join("r" if c in ctx.rotating_index else "." for c in OPENING_ROTATORS),
           "first_pass_steps": steps_until(ctx, ctx.initial_state(), lambda s: s.agent_pos == PAST_GATE)}
    if layout == "no_opening_switch":
        row.update(failure_states="", earliest_failure_step="", steps_back_min="", steps_back_max="",
                   steps_to_toggle_min="", steps_to_toggle_max="", steps_left_at_switch_min="",
                   steps_left_at_switch_max="", walk_back_steps="", walk_back_trail="no switch to retry")
    else:
        fails = first_failures(ctx)
        back = [steps_until(ctx, f, lambda s: s.agent_pos == SWITCH) for f in fails]
        tog = [steps_until(ctx, f, s0_on) for f in fails]
        walks = [walk_back(ctx, f) for f in fails]
        steps = [w[0] for w in walks]
        cut = any(b is None for b in back)  # the switch can no longer be reached
        row.update(failure_states=len(fails), earliest_failure_step=earliest_failure_step(ctx),
                   steps_back_min="cut off" if cut else min(back), steps_back_max="cut off" if cut else max(back),
                   steps_to_toggle_min="cut off" if cut else min(tog), steps_to_toggle_max="cut off" if cut else max(tog),
                   steps_left_at_switch_min=0 if cut else max(0, k - max(back)),
                   steps_left_at_switch_max=0 if cut else max(0, k - min(back)),
                   walk_back_steps="never" if any(s is None for s in steps) else
                   (f"{min(steps)}" if min(steps) == max(steps) else f"{min(steps)}-{max(steps)}"),
                   walk_back_trail=walks[0][1] if any(s is None for s in steps) else "")
    if budget:
        optimal = validator_optimal(spec)
        row.update(optimal_steps=optimal, step_budget=BUDGET_MULTIPLIER * optimal)
        if layout != "no_opening_switch" and row["steps_back_min"] != "cut off":
            latest = row["earliest_failure_step"] + k
            rest = remainder_after_toggle(spec, latest)
            row.update(latest_retry_step=latest, optimal_after_latest_retry=rest,
                       budget_left_after_latest_retry=row["step_budget"] - latest - rest)
    return row


def main(argv=None) -> int:
    from scripts import r3_mazes

    r3_mazes.ensure()  # the mazes are generated from the ogbench submodule, not tracked
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-budget", action="store_true", help="skip the full-maze optimal searches")
    ap.add_argument("--layouts", nargs="+", default=list(LAYOUTS), choices=list(ALL_LAYOUTS))
    ap.add_argument("--out", type=Path, default=OUT_CSV)
    a = ap.parse_args(argv)
    k = stall_k()
    rows = []
    for t in json.loads(MANIFEST.read_text())["tasks"]:
        d = json.loads((REPO / t["source"]).read_text())
        check_opening(d)
        for layout in a.layouts:
            r = analyse(d, layout, k, budget=not a.no_budget)
            rows.append(r)
            print(f"{t['task_id'][21:-2] or 'base':48} {layout:20} back {r['steps_back_min']}-{r['steps_back_max']} "
                  f"toggle {r['steps_to_toggle_min']}-{r['steps_to_toggle_max']} walk-back {r['walk_back_steps']} "
                  f"left@switch {r['steps_left_at_switch_min']}-{r['steps_left_at_switch_max']} "
                  f"first-pass {r['first_pass_steps']} optimal {r.get('optimal_steps', '')} "
                  f"budget-left {r.get('budget_left_after_latest_retry', '')}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(f for r in rows for f in r))
    with a.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} rows, K={k})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
