"""Probe-only controls for the R3 no-switch probe (2026-11-25).

- ``probe_step_budget`` ends an episode after N env steps with end_reason
  ``probe_budget`` and is never shown to the model ("Moves remaining" still
  counts down from the task's max_steps).
- ``ClaudeAnthropicConfig.spend_cap_usd`` refuses requests once the
  process-wide Claude spend reaches the cap.
- The no-switch variants delete s0/g0 and nothing else.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gridworld.backends.minigrid_backend import MiniGridBackend
from gridworld.task_spec import TaskSpecification
from interface.agents.reply import Reply
from interface.config import ExperimentConfig
from interface.episode_step import EpisodeStepper
from scripts import r3_mazes
from interface.runner import build_runner

REPO = Path(__file__).resolve().parents[1]

_OPEN_SPEC = {
    "task_id": "probe_budget",
    "seed": 0,
    "difficulty_tier": 1,
    "maze": {"dimensions": [9, 3], "walls": [], "start": [1, 1], "goal": [7, 1]},
    "mechanisms": {},
    "goal": {"type": "reach_position", "target": [7, 1]},
    "max_steps": 40,
}


class _Spin:
    """Turns left forever: never reaches the goal."""

    def __init__(self):
        self.seen = []

    def __call__(self, messages):
        self.seen.append(messages)
        return "FINAL_OUTPUT: TURN_LEFT"


def _run(spec_dict, agent, **cfg):
    spec = TaskSpecification.from_dict(spec_dict)
    backend = MiniGridBackend(render_mode="rgb_array")
    backend.configure(spec)
    runner = build_runner(ExperimentConfig(**cfg), backend, spec)
    stepper = EpisodeStepper(runner, verbose=False)
    stepper.start()
    while (messages := stepper.next_query()) is not None:
        stepper.apply_reply(Reply(text=agent(messages), usage={"input_tokens": 1, "output_tokens": 1}))
    return stepper.result()


def _texts(messages):
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            out.append(c)
        elif isinstance(c, list):
            out += [b.get("text", "") for b in c if isinstance(b, dict)]
    return "\n".join(out)


def test_probe_budget_stops_quietly():
    agent = _Spin()
    res = _run(_OPEN_SPEC, agent, probe_step_budget=5, in_context_learning="zero_shot")
    assert res["end_reason"] == "probe_budget"
    assert res["steps_used"] == 5
    first = _texts(agent.seen[0])
    assert "Moves remaining: 40" in first and "5" not in first.split("Moves remaining:")[1].split("\n")[0]


def test_no_budget_runs_to_max_steps():
    res = _run(_OPEN_SPEC, _Spin(), in_context_learning="zero_shot")
    assert res["end_reason"] == "truncated" and res["steps_used"] == 40  # env truncates at max_steps


def test_probe_budget_validated():
    with pytest.raises(ValueError):
        ExperimentConfig(probe_step_budget=0)


def test_claude_spend_cap(monkeypatch):
    from interface.agents import claude as claude_mod

    claude_mod.CLAUDE_SPEND.reset()
    calls = []

    def fake_post(*a, **k):
        calls.append(1)
        # 1,000 output tokens on Opus = $0.02
        return Reply(text="FINAL_OUTPUT: TURN_LEFT", usage={"input_tokens": 0, "output_tokens": 1000})

    monkeypatch.setattr(claude_mod, "_post_messages", fake_post)
    agent = claude_mod.ClaudeAnthropicAgent(
        config=claude_mod.ClaudeAnthropicConfig(model="claude-opus-5-5", spend_cap_usd=0.11), api_key="x")
    # Worst next call: 8k input written at 1.25x ($0.04) + 1,024 output ($0.0205).
    assert agent.worst_next_call_usd() == pytest.approx(0.06048)
    for _ in range(3):  # $0.00/$0.02/$0.04 + $0.0605 stay within $0.11
        agent.generate([{"role": "user", "content": "hi"}])
    with pytest.raises(claude_mod.ClaudeSpendCapReached):  # $0.06 + $0.0605 > $0.11
        agent.generate([{"role": "user", "content": "hi"}])
    assert len(calls) == 3
    assert claude_mod.CLAUDE_SPEND.usd == pytest.approx(0.06)
    claude_mod.CLAUDE_SPEND.reset()


def test_claude_spend_cap_fails_closed_for_unpriced_model():
    from interface.agents import claude as claude_mod

    with pytest.raises(ValueError):
        claude_mod.ClaudeAnthropicAgent(
            config=claude_mod.ClaudeAnthropicConfig(model="claude-unknown", spend_cap_usd=1.0), api_key="x")


def test_noswitch_variants_only_drop_s0_g0():
    r3_mazes.require()
    man = REPO / "gridworld/fixtures/manifest.r3_noswitch.json"
    if not man.exists():
        pytest.skip("variants not built (scripts/build_r3_noswitch.py)")
    for t in json.loads(man.read_text())["tasks"]:
        v = json.loads((REPO / t["source"]).read_text())
        orig_src = json.loads((REPO / "gridworld/fixtures/manifest.r3_as_run.json").read_text())
        src = next(o for o in orig_src["tasks"] if o["task_id"] == t["variant_of"])["source"]
        o = json.loads((REPO / src).read_text())
        mo, mv = o["mechanisms"], v["mechanisms"]
        assert [s for s in mo["switches"] if s["id"] != "s0"] == mv["switches"]
        assert [g for g in mo["gates"] if g["id"] != "g0"] == mv["gates"]
        for k in mo:
            if k not in ("switches", "gates"):
                assert mo[k] == mv[k], (t["task_id"], k)
        assert o["maze"] == v["maze"] and o["rules"] == v["rules"] and o["goal"] == v["goal"]
        assert o["max_steps"] == v["max_steps"]


def test_short_variants_only_open_the_listed_walls():
    r3_mazes.require()
    man = REPO / "gridworld/fixtures/manifest.r3_noswitch_short.json"
    if not man.exists():
        pytest.skip("short variants not built (scripts/build_r3_noswitch_short.py)")
    for t in json.loads(man.read_text())["tasks"]:
        v = json.loads((REPO / t["source"]).read_text())
        parent = json.loads((REPO / "gridworld/fixtures/r3_noswitch" / f"{t['variant_of']}.json").read_text())
        cuts = v["metadata"]["corridor_cuts"]
        assert sorted(map(tuple, parent["maze"]["walls"])) == sorted(map(tuple, v["maze"]["walls"] + cuts))
        assert all(c in parent["maze"]["walls"] for c in cuts)
        for k in ("mechanisms", "rules", "goal", "max_steps"):
            assert v[k] == parent[k], (t["task_id"], k)
        assert v["maze"]["start"] == parent["maze"]["start"] and v["maze"]["dimensions"] == parent["maze"]["dimensions"]


def test_late_start_variant_changes_only_start_s1_g1():
    r3_mazes.require()
    man = REPO / "gridworld/fixtures/manifest.r3_late.json"
    if not man.exists():
        pytest.skip("late variant not built (scripts/build_r3_late_start.py)")
    (t,) = json.loads(man.read_text())["tasks"]
    v = json.loads((REPO / t["source"]).read_text())
    p = json.loads((REPO / "gridworld/fixtures/r3_noswitch" / f"{t['variant_of']}.json").read_text())
    assert v["maze"]["start"] == [15, 3] and p["maze"]["start"] == [1, 1]
    assert {k: v["maze"][k] for k in v["maze"] if k != "start"} == {k: p["maze"][k] for k in p["maze"] if k != "start"}
    assert v["mechanisms"]["switches"] == [] and [s["id"] for s in p["mechanisms"]["switches"]] == ["s1"]
    vg = {g["id"]: g for g in v["mechanisms"]["gates"]}
    pg = {g["id"]: g for g in p["mechanisms"]["gates"]}
    assert vg["g1"]["initial_state"] == "open" and pg["g1"]["initial_state"] == "closed"
    assert {**vg["g1"], "initial_state": "closed"} == pg["g1"]
    for k in p["mechanisms"]:
        if k not in ("switches", "gates"):
            assert v["mechanisms"][k] == p["mechanisms"][k], k
    for k in ("rules", "goal", "max_steps"):
        assert v[k] == p[k]


def test_resume_final_state_compare_ignores_set_order():
    from scripts.resume_from_archive import mismatched_state_keys, states_match

    a = {"collected_keys": ["kR", "kB"], "open_doors": ["DR"], "agent_position": [10, 14]}
    b = {"collected_keys": ["kB", "kR"], "open_doors": ["DR"], "agent_position": [10, 14]}
    assert states_match(a, b)
    assert mismatched_state_keys(a, {**b, "agent_position": [9, 14]}) == ["agent_position"]
