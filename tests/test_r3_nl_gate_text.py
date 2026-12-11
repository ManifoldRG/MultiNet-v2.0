"""The R3 text view reads every gate, switch and door as its current state, in all 18 mazes.

R3's NL arm showed an initially open gate that a switch had closed as "open"
(fixed in 85c58e7). This drives every R3 maze through every combination of its
switches, as the world model computes the gates for it, and checks each gate,
switch and door line of the per-step text against the env's own state: the
coords text R3 runs, the json payload, and the cell descriptions. The 2D/3D
pictures draw from the same env objects, so they are checked too.
"""
from __future__ import annotations

import itertools
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from gridworld.backends.minigrid_backend import MiniGridBackend
from gridworld.task_spec import TaskSpecification
from interface.coords import describe_cell, to_row_col
from interface.renderer import render_initial_maze_text, render_user_observation_text

REPO = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((REPO / "gridworld/fixtures/manifest.r3.json").read_text())
TASKS = MANIFEST["tasks"]
GATE_RE = re.compile(r"There is a gate \(g\d+\) at \((\d+),(\d+)\)\. It is currently (\w+) \(initially (\w+)\)\.")
SWITCH_RE = re.compile(r"There is a \w+ switch \(s\d+\) at \((\d+),(\d+)\) \(currently (\w+)\)\.")
DOOR_RE = re.compile(r"There is a (\w+) \w+ door at \((\d+),(\d+)\)\.")


def test_all_18_r3_mazes_are_checked():
    assert len(TASKS) == 18
    initially_open = [t["task_id"] for t in TASKS
                      if any(g.initial_state == "open" for g in _spec(t).mechanisms.gates)]
    assert len(initially_open) == 6  # the mazes where R3's text showed a closed gate as open


def _spec(task) -> TaskSpecification:
    return TaskSpecification.from_dict(json.loads((REPO / task["source"]).read_text()))


def _states(spec):
    """The env state with each subset of switches on (gates as the world model sets them)."""
    be = MiniGridBackend(render_mode="rgb_array")
    be.configure(spec)
    be.reset(seed=0)
    env = be.env.unwrapped if hasattr(be.env, "unwrapped") else be.env
    ctx = env._planning_context()
    base = env._read_planner_state(ctx)
    ids = [s.id for s in spec.mechanisms.switches]
    for n in range(len(ids) + 1):
        for on in itertools.combinations(ids, n):
            active = frozenset(on)
            env._write_planner_state(ctx, replace(base, active_switches=active,
                                                  open_gates=ctx.recompute_open_gates(active)))
            yield active, be.get_state(), env


@pytest.mark.parametrize("task", TASKS, ids=[t["task_id"] for t in TASKS])
def test_text_view_reads_current_gate_switch_and_door_state(task):
    spec = _spec(task)
    gate_at = {to_row_col(g.position): g for g in spec.mechanisms.gates}
    switch_at = {to_row_col(s.position): s for s in spec.mechanisms.switches}
    door_at = {to_row_col(d.position): d for d in spec.mechanisms.doors}
    rows, cols = spec.maze.dimensions[1] - 2, spec.maze.dimensions[0] - 2
    walls = {to_row_col(w) for w in spec.maze.walls}
    closed_initially_open = 0
    for active, state, env in _states(spec):
        open_gates = set(state.open_gates)
        text = render_user_observation_text(spec, state, observation_text_format="coords")
        gates = {(int(r), int(c)): (cur, init) for r, c, cur, init in GATE_RE.findall(text)}
        assert set(gates) == set(gate_at), text
        for rc, gate in gate_at.items():
            want = "open" if gate.id in open_gates else "closed"
            assert gates[rc] == (want, gate.initial_state), (task["task_id"], sorted(active), gate.id)
            assert env.gates[gate.id].is_open is (want == "open")  # what the 2D/3D pictures draw
            cell = describe_cell(spec, state, *rc, walls=walls, goal=to_row_col(spec.resolved_goal()),
                                 rows=rows, cols=cols)
            assert cell.startswith(f"{want} gate"), (task["task_id"], gate.id, cell)
            closed_initially_open += want == "closed" and gate.initial_state == "open"
        switches = {(int(r), int(c)): cur for r, c, cur in SWITCH_RE.findall(text)}
        assert switches == {rc: ("on" if s.id in active else "off") for rc, s in switch_at.items()}
        doors = {(int(r), int(c)): st for st, r, c in DOOR_RE.findall(text)}
        assert doors == {rc: "locked" for rc in door_at}  # no door is opened here
        payload = json.loads(render_user_observation_text(spec, state, observation_text_format="json"))
        assert {(g["row"], g["col"]): g["status"] for g in payload["map_contents"]["gates"]} == {
            rc: gates[rc][0] for rc in gates}
    if any(g.initial_state == "open" for g in spec.mechanisms.gates):
        assert closed_initially_open > 0  # the case R3 got wrong was exercised


@pytest.mark.parametrize("task", TASKS, ids=[t["task_id"] for t in TASKS])
def test_initial_maze_text_reads_initial_gate_state(task):
    """The system prompt's maze (no state yet) gives each gate's and switch's initial state."""
    spec = _spec(task)
    text = render_initial_maze_text(spec)
    gates = {(int(r), int(c)): (cur, init) for r, c, cur, init in GATE_RE.findall(text)}
    assert gates == {to_row_col(g.position): (g.initial_state, g.initial_state) for g in spec.mechanisms.gates}
    switches = {(int(r), int(c)): cur for r, c, cur in SWITCH_RE.findall(text)}
    assert switches == {to_row_col(s.position): s.initial_state for s in spec.mechanisms.switches}
