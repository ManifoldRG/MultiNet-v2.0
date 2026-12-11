"""The retry window at the R3 opening (scripts/r3_opening_retry.py), pinned per maze.

A first failure is reaching the gate's front cell (5,1) with the opening switch
off; the retry must turn the switch on within the stall rule's K steps. The
numbers come from exhaustive search over the full world state (rotator phase
clock included); the last test replays them through the real env and the real
stall watchdog.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from gridworld.backends.minigrid_backend import MiniGridBackend
from gridworld.task_spec import TaskSpecification
from gridworld.world_model import TaskPlanningContext
from interface.progress_watchdog import ProgressStallWatchdog
from scripts import r3_mazes
from scripts import r3_opening_retry as R

r3_mazes.require()  # the as-run mazes are generated from the ogbench submodule's history, not tracked
REPO = Path(__file__).resolve().parents[1]
TASKS = json.loads(R.MANIFEST.read_text())["tasks"]
DISAPPEARING = {t["task_id"] for t in TASKS
                if json.loads((REPO / t["source"]).read_text())["rules"].get("disappear_after") is not None}

# layout -> (steps back to the switch, steps to turn it on, walk-back steps, first pass to (7,1))
EXPECTED = {
    "current": ((9, 9), (10, 10), "never", 11),
    "no_middle_rotator": ((5, 8), (6, 9), "8-11", 11),
    "no_opening_rotators": ((5, 5), (6, 6), "5", 7),
}


def _maze(task) -> dict:
    return json.loads((REPO / task["source"]).read_text())


def test_stall_k_is_r3s():
    assert R.stall_k() == 30
    assert len(TASKS) == 18 and len(DISAPPEARING) == 5


@pytest.mark.parametrize("task", TASKS, ids=[t["task_id"] for t in TASKS])
@pytest.mark.parametrize("layout", list(EXPECTED))
def test_retry_window_per_maze(task, layout):
    d = _maze(task)
    R.check_opening(d)
    row = R.analyse(d, layout, R.stall_k(), budget=False)
    back, toggle, walk, first_pass = EXPECTED[layout]
    assert (row["steps_back_min"], row["steps_back_max"]) == back
    assert (row["steps_to_toggle_min"], row["steps_to_toggle_max"]) == toggle
    assert row["walk_back_steps"] == walk
    assert row["first_pass_steps"] == first_pass
    assert row["earliest_failure_step"] == (6 if layout != "no_opening_rotators" else 4)
    if layout == "current":
        assert row["steps_left_at_switch_min"] == row["steps_left_at_switch_max"] == 21
        # The agent can only enter (5,1) on (4,1)'s east ride, so every failure has the same rotator phase.
        ctx = TaskPlanningContext(TaskSpecification.from_dict(d))
        phases = {tuple(f.rotator_dirs[ctx.rotating_index[c]] for c in R.OPENING_ROTATORS) for f in R.first_failures(ctx)}
        assert len(phases) == 1


@pytest.mark.parametrize("task", [t for t in TASKS if t["task_id"] in DISAPPEARING],
                         ids=[t["task_id"] for t in TASKS if t["task_id"] in DISAPPEARING])
@pytest.mark.parametrize("layout", list(R.UNSTABLE_LAYOUTS))
def test_freed_floor_that_can_disappear_cuts_off_the_retry(task, layout):
    row = R.analyse(_maze(task), layout, R.stall_k(), budget=False)
    assert row["steps_back_min"] == "cut off" and row["steps_left_at_switch_max"] == 0


def test_candidates_change_only_the_opening():
    d = _maze(TASKS[0])
    for layout in ("no_middle_rotator", "no_opening_rotators"):
        v = R.LAYOUTS[layout](d)
        assert v["maze"] == d["maze"] and v["rules"] == d["rules"] and v["goal"] == d["goal"]
        for k in d["mechanisms"]:
            if k not in ("rotating_tiles", "rotating_initial_directions", "stable_tiles"):
                assert v["mechanisms"][k] == d["mechanisms"][k], k
        removed = {tuple(p) for p in d["mechanisms"]["rotating_tiles"]} - {tuple(p) for p in v["mechanisms"]["rotating_tiles"]}
        assert removed <= set(R.OPENING_ROTATORS)


def _run_in_env(d: dict, actions: list[int], k: int):
    """Step the real env and the real stall watchdog; return per-step (pos, s0 on, stall count, stalled)."""
    be = MiniGridBackend(render_mode="rgb_array")
    be.configure(TaskSpecification.from_dict(d))
    _obs, state, _info = be.reset(seed=0)
    dog = ProgressStallWatchdog(k, state)
    out = []
    for a in actions:
        _obs, _r, terminated, _truncated, state, _info = be.step(a)
        stalled = dog.observe(state)
        out.append((tuple(state.agent_position), "s0" in state.active_switches, dog.stall_count, stalled))
        if stalled or terminated:
            break
    return out


@pytest.mark.parametrize("layout", ["current", "no_middle_rotator"])
def test_window_in_the_real_env_and_watchdog(layout):
    d = R.LAYOUTS[layout](_maze(TASKS[0]))
    k = R.stall_k()
    ctx = TaskPlanningContext(TaskSpecification.from_dict(d))
    start = ctx.initial_state()
    fail = R.plan_until(ctx, start, lambda s: s.agent_pos == R.GATE_FRONT and not R.s0_on(s))
    at_fail = start
    for a in fail:
        at_fail = R.apply(ctx, at_fail, a)
    retry = R.plan_until(ctx, at_fail, R.s0_on)
    steps = _run_in_env(d, fail + retry, k)
    assert steps[len(fail) - 1][:3] == (R.GATE_FRONT, False, 0)  # the failure is the last new progress
    assert [s[2] for s in steps[len(fail):-1]] == list(range(1, len(retry)))  # no progress on the way back
    assert steps[-1][1] and steps[-1][2] == 0 and not any(s[3] for s in steps)  # switch on, counter reset
    # Waiting at the gate instead: the stall rule ends the episode K steps after the failure.
    turn = int(R.MiniGridActions.TURN_LEFT)
    steps = _run_in_env(d, fail + [turn] * (k + 5), k)
    assert len(steps) == len(fail) + k and steps[-1][3] and not any(s[3] for s in steps[:-1])
    # The obvious way back, in the real env: face west, press forward.
    walk = []
    state = at_fail
    for _ in range(k):
        on_rot = state.agent_pos in ctx.rotating_index
        a = int(R.MiniGridActions.MOVE_FORWARD) if on_rot or state.agent_dir == R.WEST else turn
        walk.append(a)
        state = R.apply(ctx, state, a)
    steps = _run_in_env(d, fail + walk, k)
    reached = any(s[0] == R.SWITCH for s in steps[len(fail):])
    assert reached is (layout != "current")
    if layout == "current":
        assert steps[-1][3] and len(steps) == len(fail) + k  # stalled, never back on the switch


def test_committed_redesign_mazes_match_a_fresh_build():
    """gridworld/fixtures/r3_opening/ is what scripts/build_r3_opening_redesign.py writes, and only the opening moved."""
    from scripts.build_r3_opening_redesign import make_variant

    redesign = json.loads((REPO / "gridworld/fixtures/manifest.r3_opening.json").read_text())["tasks"]
    assert [t["variant_of"] for t in redesign] == [t["task_id"] for t in TASKS]
    for t, v in zip(TASKS, redesign):
        d = _maze(t)
        on_disk = json.loads((REPO / v["source"]).read_text())
        assert on_disk == make_variant(d, "no_middle_rotator")
        assert (4, 1) not in {tuple(p) for p in on_disk["mechanisms"]["rotating_tiles"]}
        stable = {tuple(p) for p in on_disk["mechanisms"].get("stable_tiles", [])}
        assert ((4, 1) in stable) is (t["task_id"] in DISAPPEARING)


@pytest.mark.parametrize("task", TASKS, ids=[t["task_id"] for t in TASKS])
@pytest.mark.parametrize("layout", list(R.OTHER_SINGLE_TILE_LAYOUTS))
def test_freeing_the_first_or_last_tile_does_not_fix_the_walk_back(task, layout):
    row = R.analyse(_maze(task), layout, R.stall_k(), budget=False)
    assert row["walk_back_steps"] == "never"  # two rotating tiles still touch
