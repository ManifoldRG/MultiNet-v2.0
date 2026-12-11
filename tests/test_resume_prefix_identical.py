"""A resumed episode must send exactly the request the original run would have sent.

Plays a small full-context, prompt-cache episode for N steps (scripted replies),
stops it on the hidden probe budget, resumes it through resume_from_archive's
checkpoint path with a larger budget, and compares the OpenAI request body of
the next query with what an uninterrupted run sends at that same step: messages,
images (bytes) and cache-breakpoint positions must all match.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from gridworld.backends.minigrid_backend import MiniGridBackend
from gridworld.task_spec import TaskSpecification
from interface.agents.openai_agent import _build_body, _to_openai_messages
from interface.agents.reply import Reply
from interface.config import ExperimentConfig
from interface.episode_checkpoint import resume_stepper
from interface.episode_log import _json_safe
from interface.episode_step import EpisodeStepper
from interface.runner import build_runner
from scripts.resume_from_archive import build_checkpoint_payload

SPEC = {
    "task_id": "resume_prefix", "seed": 0, "difficulty_tier": 1,
    "maze": {"dimensions": [8, 5], "walls": [], "start": [1, 1], "goal": [6, 3]},
    "mechanisms": {"keys": [{"id": "k1", "position": [3, 1], "color": "red"}],
                   "doors": [{"id": "d1", "position": [5, 2], "requires_key": "red", "initial_state": "locked"}]},
    "goal": {"type": "reach_position", "target": [6, 3]}, "max_steps": 60,
}
EXP = {"prompting": "minimal", "observation": "image_only", "context_window": "full", "chat_history": "stateless",
       "in_context_learning": "zero_shot", "action_space": "egocentric", "querying": "step_by_step",
       "progress_stall_k": 30, "prompt_cache": True}
ACTIONS = ["MOVE_FORWARD", "MOVE_FORWARD", "PICKUP", "TURN_RIGHT", "TURN_LEFT", "MOVE_FORWARD", "TURN_RIGHT", "TURN_LEFT"]


def _runner(budget):
    spec = TaskSpecification.from_dict(SPEC)
    be = MiniGridBackend(render_mode="rgb_array"); be.configure(spec)
    return build_runner(ExperimentConfig.from_dict({**ExperimentConfig().to_dict(), **EXP, "probe_step_budget": budget}), be, spec)


def _body(messages):
    return _build_body(_to_openai_messages(messages, "high", True), model="gpt-6-astra", max_tokens=1000,
                       reasoning_effort="xhigh", service_tier="flex", prompt_cache=True)


def test_resumed_request_is_byte_identical():
    n = len(ACTIONS)
    # the original run, stopped by the hidden budget after n steps
    st = EpisodeStepper(_runner(n), verbose=False); st.start()
    for a in ACTIONS:
        st.apply_reply(Reply(text=f"FINAL_OUTPUT: {a}", usage={})) if st.next_query() is not None else None
    assert st.next_query() is None
    episode = _json_safe(st.result())
    episode["task_spec"] = SPEC
    assert episode["end_reason"] == "probe_budget"
    # what an uninterrupted run sends at query n+1
    ref = EpisodeStepper(_runner(n + 5), verbose=False); ref.start()
    for a in ACTIONS:
        ref.next_query(); ref.apply_reply(Reply(text=f"FINAL_OUTPUT: {a}", usage={}))
    expected = _body(ref.next_query())
    # the resumed run's query n+1
    payload = build_checkpoint_payload(episode, allow_probe_budget=True)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "ckpt.json"; p.write_text(json.dumps(payload))
        rs = resume_stepper(p, runner=_runner(n + 5))
    got = _body(rs.next_query())
    assert json.dumps(got, sort_keys=True) == json.dumps(expected, sort_keys=True)
    marks = [i for i, b in enumerate(got["messages"][1]["content"]) if "prompt_cache_breakpoint" in b]
    assert len(marks) == 2  # read at the previous query's boundary, write at the newest
