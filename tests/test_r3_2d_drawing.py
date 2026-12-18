"""The 2D picture and the feedback line agree with the state on the R3 mazes."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gridworld.backends.minigrid_backend import MiniGridBackend
from gridworld.custom_env import PhasedTile, Wall
from gridworld.task_spec import TaskSpecification
from gridworld.world_model import MiniGridActions
from interface.feedback import format_step_feedback

REPO = Path(__file__).resolve().parents[1]
TASKS = {t["task_id"].removeprefix("25x25_dense_kr_sg_kb_").removesuffix("_0") or "base": REPO / t["source"]
         for t in json.loads((REPO / "gridworld/fixtures/manifest.r3.json").read_text())["tasks"]}


def load(name):
    spec = TaskSpecification.from_dict(json.loads(TASKS[name].read_text()))
    backend = MiniGridBackend(render_mode="rgb_array")
    backend.configure(spec)
    backend.reset(seed=0)
    return spec, backend, backend.env


def picture(env):
    return env.get_frame(highlight=False)


PHASED = [n for n, p in TASKS.items() if json.loads(p.read_text())["mechanisms"].get("phased_patches")]


def test_eight_r3_mazes_have_phased_cells():
    assert len(PHASED) == 8


@pytest.mark.parametrize("name", PHASED)
def test_the_first_frame_shows_the_phase_of_tick_zero(name):
    _, _, env = load(name)
    first = picture(env)
    ctx = env._planning_context()
    env._write_planner_state(ctx, env._read_planner_state(ctx))  # what every later step does
    assert np.array_equal(first, picture(env))
    assert any(tile.closed for tile, *_ in env.phase_tiles)


def test_floor_restored_by_a_death_tile_is_drawn_as_floor_again():
    _, _, env = load("irreversible_disappear")
    ctx = env._planning_context()
    start, before = env._read_planner_state(ctx), picture(env)
    gone = frozenset({(7, 1), (7, 2), (7, 3)})
    env._write_planner_state(ctx, replace(start, sealed=gone))
    assert all(isinstance(env.grid.get(*p), Wall) for p in gone)
    env._write_planner_state(ctx, replace(start, sealed=frozenset({(7, 3)})))
    assert env.grid.get(7, 1) is None and isinstance(env.grid.get(7, 3), Wall)
    env._write_planner_state(ctx, start)
    assert np.array_equal(before, picture(env))


def test_a_key_lifted_off_a_phased_or_vanished_cell_leaves_what_was_there():
    _, _, env = load("mix_all")
    ctx = env._planning_context()
    start, before = env._read_planner_state(ctx), picture(env)
    key_id = next(iter(start.key_positions))[0]
    others = frozenset(k for k in start.key_positions if k[0] != key_id)
    x, y = next((x, y) for x in range(env.width) for y in range(env.height)
                if isinstance(env.grid.get(x, y), PhasedTile))
    env._write_planner_state(ctx, replace(start, key_positions=others | {(key_id, x, y)}))
    env._write_planner_state(ctx, replace(start, key_positions=others, carrying_key=key_id))
    assert isinstance(env.grid.get(x, y), PhasedTile)
    sealed = frozenset({(7, 2)})
    env._write_planner_state(ctx, replace(start, sealed=sealed, key_positions=others | {(key_id, 7, 2)}))
    env._write_planner_state(ctx, replace(start, sealed=sealed, key_positions=others, carrying_key=key_id))
    assert isinstance(env.grid.get(7, 2), Wall)
    env._write_planner_state(ctx, start)
    assert np.array_equal(before, picture(env))


def test_a_timer_running_out_under_a_useless_toggle_is_not_toggled():
    spec, backend, _ = load("irreversible_shut")
    state = backend.get_state()
    switch = spec.mechanisms.switches[0]
    on = replace(state, active_switches={switch.id}, open_gates=set(switch.controls))
    off = replace(state, active_switches=set(), open_gates=set())
    x, y = switch.position.to_tuple()
    for at, word in (((x + 2, y), "NOTHING"), ((x, y), "TOGGLED")):
        prev, curr = replace(on, agent_position=at), replace(off, agent_position=at)
        line, _ = format_step_feedback("TOGGLE", prev, curr, 0.0, False, spec, level="minimal")
        assert word in line and ("TOGGLED" in line) == (word == "TOGGLED")
