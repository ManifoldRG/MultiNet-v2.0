"""Probe-only prompt options (system_note, image_history_feedback, model_notes):
off by default and out of to_dict; when on, the prompt changes only as stated."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from gridworld.backends.minigrid_backend import MiniGridBackend
from gridworld.task_spec import TaskSpecification
from interface.agents.reply import Reply
from interface.config import ExperimentConfig
from interface.episode_step import EpisodeStepper
from interface.runner import build_runner, last_model_notes

REPO = Path(__file__).resolve().parents[1]
SPEC = REPO / "ogbench/ogbench/procgen/maze_jsons/M11/25x25_dense_kr_sg_kb_0.json"
R3_2D = {"prompting": "minimal", "observation": "image_only", "context_window": "full", "chat_history": "stateless",
         "in_context_learning": "zero_shot", "action_space": "egocentric", "querying": "step_by_step",
         "progress_stall_k": 30, "prompt_cache": True}


def _stepper(**extra):
    cfg = ExperimentConfig.from_dict({**ExperimentConfig().to_dict(), **R3_2D, **extra})
    spec = TaskSpecification.from_dict(json.loads(SPEC.read_text()))
    be = MiniGridBackend(render_mode="rgb_array")
    be.configure(spec)
    st = EpisodeStepper(build_runner(cfg, be, spec), verbose=False)
    st.start()
    return st


def _texts(messages):
    out = []
    for m in messages:
        c = m["content"]
        out += [c] if isinstance(c, str) else [b.get("text", "") for b in c if b.get("type") == "text"]
    return out


def test_defaults_are_off_and_not_serialised():
    d = ExperimentConfig().to_dict()
    for key in ("system_note", "image_history_feedback", "model_notes"):
        assert key not in d
    with pytest.raises(ValueError):
        ExperimentConfig(system_note="  ")
    with pytest.raises(ValueError):
        ExperimentConfig(model_notes="yes")


def test_default_prompt_unchanged_by_the_options_code():
    st = _stepper()
    system = _texts(st.next_query())[0]
    assert system == ("Task: Solve the maze by reaching the goal.\n"
                      "Valid actions: TURN_LEFT, TURN_RIGHT, MOVE_FORWARD, PICKUP, DROP, TOGGLE, DONE.")


def test_system_note_is_one_line_after_the_actions():
    note = "A key is picked up with PICKUP while you stand on its cell."
    system = _texts(_stepper(system_note=note).next_query())[0]
    assert system.splitlines()[-1] == note and system.count("\n") == 2


def test_image_history_feedback_adds_the_outcome_line():
    plain, fed = _stepper(), _stepper(image_history_feedback=True)
    for st in (plain, fed):
        st.next_query()
        st.apply_reply(Reply(text="FINAL_OUTPUT: MOVE_FORWARD", usage={}))
    plain_hist = [t for t in _texts(plain.next_query()) if "FINAL_OUTPUT: MOVE_FORWARD" in t]
    fed_hist = [t for t in _texts(fed.next_query()) if "FINAL_OUTPUT: MOVE_FORWARD" in t]
    assert plain_hist and "Feedback:" not in plain_hist[0]
    assert fed_hist and fed_hist[0].rstrip().splitlines()[-1].startswith("Feedback: ")


def test_model_notes_round_trip():
    st = _stepper(model_notes=True)
    first = _texts(st.next_query())
    assert "NOTES:" in first[0]  # the instruction is in the system prompt
    assert "Your notes from your last step: (none yet)" in first[-1]
    assert "NOTES: <your notes>\nFINAL_OUTPUT: <action>" in first[-1]
    st.apply_reply(Reply(text="NOTES: switch is at my feet;\n gate east.\nFINAL_OUTPUT: TOGGLE", usage={}))
    assert st.transcript[-1]["parsed_actions"] == ["TOGGLE"]  # NOTES do not disturb the action parse
    nxt = _texts(st.next_query())[-1]
    assert "Your notes from your last step: switch is at my feet; gate east." in nxt
    assert last_model_notes([{"kind": "query", "assistant_reply": "FINAL_OUTPUT: TURN_LEFT"}]) is None


def test_probe_stop_on_doors_ends_at_the_door():
    from gridworld.backends.minigrid_backend import MiniGridBackend as MB

    assert "probe_stop_on_doors" not in ExperimentConfig().to_dict()
    with pytest.raises(ValueError):
        ExperimentConfig(probe_stop_on_doors=[])
    # A 7x5 room: red key underfoot after one step, red door two cells on.
    spec = TaskSpecification.from_dict({
        "task_id": "stop_on_door", "version": "2.0", "seed": 0, "difficulty_tier": 1, "description": "t",
        "maze": {"dimensions": [7, 5], "walls": [[x, y] for x in range(7) for y in range(5) if x in (0, 6) or y in (0, 4)]
                 + [[4, 1], [4, 3]], "start": [1, 2], "goal": [5, 2]},
        "mechanisms": {"keys": [{"id": "kR", "position": [2, 2], "color": "red"}],
                       "doors": [{"id": "DR", "position": [4, 2], "color": "red", "requires_key": "red", "initial_state": "locked"}],
                       "switches": [], "gates": [], "blocks": [], "teleporters": [], "hazards": [], "rotating_tiles": [],
                       "rotating_initial_directions": [], "frozen_tiles": [], "freeze_steps": 5, "death_portals": [],
                       "phased_patches": []},
        "rules": {"key_consumption": True}, "goal": {"type": "reach_position", "target": [5, 2]}, "max_steps": 50})
    cfg = ExperimentConfig.from_dict({**ExperimentConfig().to_dict(), **R3_2D, "probe_stop_on_doors": ["DR"]})
    be = MB(render_mode="rgb_array")
    be.configure(spec)
    st = EpisodeStepper(build_runner(cfg, be, spec), verbose=False)
    st.start()
    for action in ("MOVE_FORWARD", "PICKUP", "MOVE_FORWARD", "TOGGLE", "MOVE_FORWARD"):
        if st.next_query() is None:
            break
        st.apply_reply(Reply(text=f"FINAL_OUTPUT: {action}", usage={}))
    st.next_query()
    assert st.finished and st.end_reason == "probe_decision"
    assert [r["action"] for r in st.transcript if r.get("kind") == "step"][-1] == "TOGGLE"
