"""The R3 pre-run maze fixes (scripts/build_r3_prerun_fixes.py), checked on all 18 mazes.

manifest.r3.json names the mazes a new run reads (ogbench submodule, fixed in
place); manifest.r3_as_run.json names the mazes as R3 ran them, which
scripts/r3_mazes.py generates from the submodule's history. Each fixed maze
must be the as-run maze with exactly the two fixes: the middle opening tile
freed (stable where floor disappears) and no death tile enterable before a
blue door that leads to the goal is open. The tests that compare with the
as-run mazes skip where that history is missing; the rest need only the
submodule's files.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pytest

from gridworld.backends.minigrid_backend import MiniGridBackend
from gridworld.baselines import plan_bfs_path
from gridworld.task_spec import TaskSpecification
from gridworld.task_validator import compute_difficulty
from scripts import build_r3_prerun_fixes as B
from scripts import r3_mazes
from scripts import r3_opening_retry as R

REPO = Path(__file__).resolve().parents[1]
FIXED = json.loads(B.MANIFEST.read_text())["tasks"]
AS_RUN = json.loads(B.AS_RUN_MANIFEST.read_text())["tasks"]
IDS = [t["task_id"] for t in FIXED]
PREFIX = "25x25_dense_kr_sg_kb_"

# Validator optimal length, the same as run and fixed (build_r3_prerun_fixes.py --report).
OPTIMAL = {
    "0": 180, "dynamic_phased_0": 141, "irreversible_disappear_0": 180, "irreversible_exclusive_key_0": 180,
    "irreversible_shut_0": 204, "planning_drop_0": 188, "planning_long_door_0": 167, "planning_portal_chain_0": 184,
    "planning_two_gates_0": 180, "irreversible_dynamic_disappear_shut_phased_0": 165,
    "irreversible_dynamic_exclusive_phased_0": 141, "irreversible_planning_exclusive_disappear_gates_0": 180,
    "irreversible_planning_shut_chain_long_door_0": 191, "planning_dynamic_chain_long_door_phased_0": 141,
    "planning_dynamic_drop_gates_phased_0": 153, "mix_all_0": 153, "mix_commitment_0": 165, "mix_recoverable_0": 165,
}
DISAPPEARING = {PREFIX + n for n in (
    "irreversible_disappear_0", "irreversible_dynamic_disappear_shut_phased_0",
    "irreversible_planning_exclusive_disappear_gates_0", "mix_all_0", "mix_commitment_0")}
# One blue key, two blue doors, and the door at (14,21) does not lead to the goal.
DECOY = {PREFIX + n for n in (
    "irreversible_exclusive_key_0", "irreversible_dynamic_exclusive_phased_0",
    "irreversible_planning_exclusive_disappear_gates_0", "mix_all_0", "mix_commitment_0")}
DECOY_DOOR, DECOY_FRONT, EAST = (14, 21), (13, 21), 0


def _load(task) -> dict:
    return json.loads((REPO / task["source"]).read_text())


@lru_cache(maxsize=None)
def _plan(index: int):
    return plan_bfs_path(TaskSpecification.from_dict(_load(FIXED[index])))


def _cells(points) -> set:
    return {tuple(p) for p in points}


def test_the_two_manifests_list_the_same_18_mazes():
    assert len(FIXED) == 18 and IDS == [t["task_id"] for t in AS_RUN]
    assert set(OPTIMAL) == {i[len(PREFIX):] for i in IDS}
    assert all(t["source"].startswith("ogbench/ogbench/procgen/maze_jsons/M1") for t in FIXED)
    assert all(t["source"].startswith("gridworld/fixtures/r3_as_run/") for t in AS_RUN)


@pytest.mark.parametrize("index", range(18), ids=IDS)
def test_fixed_maze_is_the_as_run_maze_with_only_the_two_fixes(index):
    r3_mazes.require()
    fixed_path = REPO / FIXED[index]["source"]
    a, f = _load(AS_RUN[index]), json.loads(fixed_path.read_text())
    assert fixed_path.read_text() == json.dumps(B.apply_fixes(a), indent=2) + "\n"  # what the builder writes
    for key in ("task_id", "version", "seed", "difficulty_tier", "description", "rules", "goal", "max_steps"):
        assert f[key] == a[key], key
    assert {k: v for k, v in f["maze"].items() if k != "walls"} == {k: v for k, v in a["maze"].items() if k != "walls"}
    assert _cells(f["maze"]["walls"]) - _cells(a["maze"]["walls"]) == {B.DEATH_MOVED_FROM, B.POCKET_SEALED}
    assert _cells(a["maze"]["walls"]) - _cells(f["maze"]["walls"]) == {B.DEATH_MOVED_TO}
    ma, mf = a["mechanisms"], f["mechanisms"]
    for key in set(ma) | set(mf):
        if key not in ("rotating_tiles", "rotating_initial_directions", "stable_tiles", "death_portals"):
            assert mf[key] == ma[key], key
    rot_a = dict(zip(map(tuple, ma["rotating_tiles"]), ma["rotating_initial_directions"]))
    rot_f = dict(zip(map(tuple, mf["rotating_tiles"]), mf["rotating_initial_directions"]))
    assert rot_f == {c: r for c, r in rot_a.items() if c != B.OPENING_FREED}
    assert {k: v for k, v in f["metadata"].items() if k != "prerun_fixes"} == a["metadata"]
    assert "(4,1)" in f["metadata"]["prerun_fixes"] and "(20,15)" in f["metadata"]["prerun_fixes"]
    # As run, both death tiles could be entered there: (12,23) from the route, (12,7) from the pocket's end.
    for by_tile in B.death_entry_cells(a).values():
        assert (13, 23) in by_tile["(12, 23)"] and by_tile["(12, 7)"] == [(11, 7)]


@pytest.mark.parametrize("index", range(18), ids=IDS)
def test_opening_tile_is_freed_and_stable_where_floor_disappears(index):
    d = _load(FIXED[index])
    R.check_opening({**d, "mechanisms": {**d["mechanisms"], "rotating_tiles": [*d["mechanisms"]["rotating_tiles"], [4, 1]]}})
    rotating = _cells(d["mechanisms"]["rotating_tiles"])
    assert B.OPENING_FREED not in rotating and {(3, 1), (5, 1)} <= rotating
    assert B.OPENING_FREED not in _cells(d["maze"]["walls"])
    disappearing = d["rules"].get("disappear_after") is not None
    assert disappearing is (d["task_id"] in DISAPPEARING)
    assert (B.OPENING_FREED in _cells(d["mechanisms"].get("stable_tiles", []))) is disappearing
    # The walk back from the shut gate reaches the switch, inside the stall window (K = 30).
    ctx = R.TaskPlanningContext(TaskSpecification.from_dict(d))
    fails = R.first_failures(ctx)
    assert fails
    for fail in fails:
        steps, _trail = R.walk_back(ctx, fail)
        assert steps is not None and steps < R.stall_k()
        assert R.steps_until(ctx, fail, R.s0_on) < R.stall_k()


@pytest.mark.parametrize("index", range(18), ids=IDS)
def test_death_tiles_cannot_be_entered_before_a_goal_side_blue_door(index):
    f = _load(FIXED[index])
    assert tuple(map(tuple, f["mechanisms"]["death_portals"])) == B.DEATH_FIXED
    entries = B.death_entry_cells(f)
    assert ("decoy_14_21_open" in entries) is (f["task_id"] in DECOY)
    for part, by_tile in entries.items():
        assert set(by_tile) == {str(c) for c in B.DEATH_FIXED}
        assert all(cells == [] for cells in by_tile.values()), (part, by_tile)
    # Each tile is still one step off a floor cell beyond the blue doors, and opens no way through.
    walls = _cells(f["maze"]["walls"])
    open_sides = {c: {(c[0] + dx, c[1] + dy) for dx, dy in B._N4} - walls for c in B.DEATH_FIXED}
    assert open_sides == {(20, 15): {(19, 15), (21, 15)}, (12, 7): {(13, 7)}}


@pytest.mark.parametrize("index", range(18), ids=IDS)
def test_beatable_with_the_as_run_optimal_length_under_both_stuck_rules(index):
    d = _load(FIXED[index])
    spec = TaskSpecification.from_dict(d)
    ok, errors = spec.validate()
    assert ok, errors
    plan = _plan(index)  # the validator's search (same graph, same settings), run once
    report = compute_difficulty(spec, validation_result=(plan.success, plan.positions, ""), bfs_path=plan)
    assert report.is_beatable and plan.success
    assert report.optimal_steps == len(plan.actions) == OPTIMAL[d["task_id"][len(PREFIX):]]
    route = _cells(plan.positions)
    assert (19, 15) in route  # the route passes the moved death tile's side in every maze
    assert not route & {B.POCKET_SEALED, B.DEATH_MOVED_FROM, *B.DEATH_FIXED}
    for rule in (False, True):  # the R3 rule (death tiles are walls) and the default (a death tile recovers)
        be = MiniGridBackend(render_mode="rgb_array")
        be.death_portal_recovers = rule
        be.configure(spec)
        be.reset(seed=0)
        for n, action in enumerate(plan.actions, start=1):
            _obs, _reward, terminated, _truncated, state, info = be.step(action)
            assert not info.get("stuck"), (rule, n)
            if terminated:
                break
        assert n == len(plan.actions) and terminated
        assert tuple(state.agent_position) == tuple(d["goal"]["target"])


@pytest.mark.parametrize("index", [i for i, t in enumerate(FIXED) if t["task_id"] in DECOY],
                         ids=[i for i in IDS if i in DECOY])
@pytest.mark.parametrize("death_tiles,rule,stuck", [("fixed", False, True), ("fixed", True, True),
                                                    ("as_run", False, True), ("as_run", True, False)])
def test_spending_the_blue_key_on_the_decoy_door_ends_the_episode(index, death_tiles, rule, stuck):
    """Follow the optimal route to the decoy door's front cell with the blue key, then open the decoy.

    With the death tiles as run (and the opening fixed, so the same route
    applies), the default stuck rule let the episode go on, because a death
    tile was still in reach. Fixed, both rules end it there.
    """
    if death_tiles == "fixed":
        d = _load(FIXED[index])
    else:
        r3_mazes.require()
        d = R.without_rotators(_load(AS_RUN[index]), [B.OPENING_FREED])
    be = MiniGridBackend(render_mode="rgb_array")
    be.death_portal_recovers = rule
    be.configure(TaskSpecification.from_dict(d))
    _obs, state, _info = be.reset(seed=0)
    for action in _plan(index).actions:  # same optimal route as run and fixed: no route cell changed
        if tuple(state.agent_position) == DECOY_FRONT and state.agent_carrying:
            break
        _obs, _reward, terminated, _truncated, state, info = be.step(action)
        assert not terminated
    assert tuple(state.agent_position) == DECOY_FRONT
    while state.agent_direction != EAST:
        _obs, _reward, terminated, _truncated, state, info = be.step(int(R.MiniGridActions.TURN_LEFT))
        assert not terminated
    _obs, _reward, terminated, _truncated, state, info = be.step(int(R.MiniGridActions.TOGGLE))
    assert tuple(state.agent_position) == DECOY_FRONT and state.agent_carrying is None
    assert bool(info.get("stuck")) is stuck and terminated is stuck
