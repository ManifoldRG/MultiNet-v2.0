"""Frontier smoke (Fable 5.2, GPT-6.2 Astra on R3): prices, caps, retry
reservation, response metadata, and the NL current-state text fix."""
from __future__ import annotations

import dataclasses
import io
import json
import socket
import urllib.request
from pathlib import Path

import pytest

from interface.agents import claude as claude_mod
from interface.agents import openai_agent as oa
from interface.agents.http_retry import may_have_billed
from interface.agents.reply import Reply

REPO = Path(__file__).resolve().parents[1]
MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": [{"type": "text", "text": "look"}]}]


def _completion(input_tokens=1000, cached=0, out=400, tier=None):
    body = {
        "model": "gpt-6.2-astra-2026-11-17",
        "choices": [{"message": {"content": "FINAL_OUTPUT: TURN_LEFT"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": input_tokens, "completion_tokens": out,
                  "prompt_tokens_details": {"cached_tokens": cached}},
    }
    if tier:
        body["service_tier"] = tier
    return body


class _Resp(io.BytesIO):
    headers = {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_gpt62_astra_prices_and_no_flex():
    assert oa.price_for("gpt-6.2-astra", None) == (8.00, 0.40, 40.00)
    assert oa.long_context_price_for("gpt-6.2-astra", None) == (16.00, 0.80, 60.00)
    with pytest.raises(ValueError, match="no Flex"):
        oa.OpenAIAgent(oa.OpenAIConfig(model="gpt-6.2-astra", service_tier="flex"), api_key="k")


def test_long_context_rate_applies_only_above_272k():
    short, long_ = oa.price_for("gpt-6.2-astra", None), oa.long_context_price_for("gpt-6.2-astra", None)
    at = {"input_tokens": 272_000, "cached_input_tokens": 0, "output_tokens": 1000}
    over = {"input_tokens": 272_001, "cached_input_tokens": 0, "output_tokens": 1000}
    assert oa.usage_cost_usd(at, short, long_) == pytest.approx((272_000 * 8 + 1000 * 40) / 1e6)
    assert oa.usage_cost_usd(over, short, long_) == pytest.approx((272_001 * 16 + 1000 * 60) / 1e6)
    # gpt-6-astra flex had the same tier (R3 3D reached it on 15 queries).
    assert oa.long_context_price_for("gpt-6-astra", "flex") == (10.00, 1.00, 37.50)


def test_openai_records_served_tier_and_model(monkeypatch):
    oa.SPEND.reset()
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout: _Resp(json.dumps(_completion(tier="default")).encode()))
    agent = oa.OpenAIAgent(oa.OpenAIConfig(model="gpt-6.2-astra", spend_cap_usd=5.0), api_key="k")
    reply = agent.generate(MSGS)
    assert reply.meta == {"model": "gpt-6.2-astra-2026-11-17", "service_tier": "default"}
    assert oa.SPEND.usd == pytest.approx((1000 * 8 + 400 * 40) / 1e6)
    oa.SPEND.reset()


def test_openai_timeout_retry_reserves_a_worst_case_call(monkeypatch):
    oa.SPEND.reset()
    calls = {"n": 0}

    def fake(req, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            raise socket.timeout("read timed out")
        return _Resp(json.dumps(_completion()).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    monkeypatch.setattr("interface.agents.http_retry.time.sleep", lambda s: None)
    agent = oa.OpenAIAgent(oa.OpenAIConfig(model="gpt-6.2-astra", max_tokens=1000, spend_cap_usd=5.0), api_key="k")
    reserve = agent.worst_next_call_usd()
    reply = agent.generate(MSGS)
    assert reply.meta["http_retries"] == ["TimeoutError"]  # socket.timeout is TimeoutError
    # The hold for the lost attempt is released once the retried call returns its usage.
    assert oa.SPEND.usd == pytest.approx((1000 * 8 + 400 * 40) / 1e6)
    oa.SPEND.reset()


def test_may_have_billed():
    import urllib.error

    assert may_have_billed(socket.timeout())
    assert may_have_billed(urllib.error.URLError("reset"))
    assert not may_have_billed(urllib.error.HTTPError("u", 529, "overloaded", {}, None))


def test_a_connection_dropped_mid_reply_is_retried_and_may_have_billed():
    import http.client

    from interface.agents.http_retry import call_with_retry, is_retryable_error

    dropped = [http.client.RemoteDisconnected("closed"), ConnectionResetError(104, "reset"),
               http.client.IncompleteRead(b"{", 10)]
    assert all(is_retryable_error(e) and may_have_billed(e) for e in dropped)
    assert not is_retryable_error(ValueError("bad body"))
    todo, lost = list(dropped), []

    def request():
        if todo:
            raise todo.pop(0)
        return "reply"

    assert call_with_retry(request, sleep=lambda s: None, on_retry=lambda e, n: lost.append(n)) == "reply"
    assert lost == [1, 2, 3]


def test_claude_fable_worst_call_and_price():
    assert claude_mod.CLAUDE_PRICES["claude-fable-5-2"] == (8.00, 0.20, 40.00)
    # 100k prompt written at 1.25x ($1.00) + 64k output ($2.56).
    assert claude_mod.claude_worst_call_usd("claude-fable-5-2", 100_000, 64_000) == pytest.approx(3.56)
    usage = {"input_tokens": 10_000, "cache_read_input_tokens": 8_000, "cache_creation_5m_input_tokens": 1_000,
             "output_tokens": 2_000}
    assert claude_mod.claude_usage_usd("claude-fable-5-2", usage) == pytest.approx(
        (1_000 * 8 + 8_000 * 0.20 + 1_000 * 10 + 2_000 * 40) / 1e6)


def test_claude_response_meta():
    payload = {"model": "claude-fable-5-2", "usage": {"service_tier": "standard", "inference_geo": "global"}}
    assert claude_mod._response_meta(payload, []) == {
        "model": "claude-fable-5-2", "service_tier": "standard", "inference_geo": "global"}
    assert claude_mod._response_meta({}, ["timeout"]) == {"http_retries": ["timeout"]}


def test_claude_timeout_retry_reserves_a_worst_case_call(monkeypatch):
    claude_mod.CLAUDE_SPEND.reset()

    held = []

    def fake_post(*a, on_retry=None, **k):
        on_retry(socket.timeout("read timed out"), 1)
        held.append(claude_mod.CLAUDE_SPEND.usd)
        return Reply(text="FINAL_OUTPUT: TURN_LEFT", usage={"input_tokens": 0, "output_tokens": 1000},
                     meta={"http_retries": ["timeout"]})

    monkeypatch.setattr(claude_mod, "_post_messages", fake_post)
    agent = claude_mod.ClaudeAnthropicAgent(
        config=claude_mod.ClaudeAnthropicConfig(model="claude-fable-5-2", max_tokens=1000, spend_cap_usd=5.0),
        api_key="x")
    reserve = agent.worst_next_call_usd()
    agent.generate([{"role": "user", "content": "hi"}])
    # Held while the call is open, released when it returns with its real usage.
    assert held == [pytest.approx(reserve)]
    assert claude_mod.CLAUDE_SPEND.usd == pytest.approx(1000 * 40 / 1e6) == pytest.approx(agent.spend_usd)
    claude_mod.CLAUDE_SPEND.reset()


@pytest.mark.parametrize("provider", ["claude", "openai"])
def test_timeouts_cannot_carry_the_ledger_past_the_cap(monkeypatch, provider):
    """Seven timeouts of one call each held a worst case and were never released:
    a ledger at $200 ended at $243.90 against a $225 cap for a $0.45 call."""
    if provider == "claude":
        agent = claude_mod.ClaudeAnthropicAgent(
            config=claude_mod.ClaudeAnthropicConfig(model="claude-fable-5-2", max_tokens=64000, spend_cap_usd=225.0),
            api_key="x")
        stop, patch = claude_mod.ClaudeSpendCapReached, (claude_mod, "_post_messages")
        ok = lambda: Reply(text="x", usage={"input_tokens": 0, "output_tokens": 11250})  # noqa: E731
    else:
        agent = oa.OpenAIAgent(config=oa.OpenAIConfig(model="gpt-6.2-astra", max_tokens=64000, spend_cap_usd=225.0),
                               api_key="x")
        stop, patch = oa.OpenAISpendCapReached, (oa.OpenAIAgent, "_post")
        ok = lambda: ({"model": "gpt-6.2-astra", "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],  # noqa: E731
                       "usage": {"prompt_tokens": 0, "completion_tokens": 11250}}, {})
    agent.use_private_ledger()
    agent._spend.add(200.0)
    reserve = agent.worst_next_call_usd()
    timeouts = [3]

    def post(*a, on_retry=None, **k):
        for n in range(timeouts[0]):
            on_retry(socket.timeout("read timed out"), n + 1)
        return ok()

    monkeypatch.setattr(*patch, post)
    agent.generate([{"role": "user", "content": "hi"}])
    assert agent.spend_usd == pytest.approx(200.45)  # three lost attempts held, then released
    timeouts[0] = 50
    with pytest.raises(stop, match="while retrying"):
        agent.generate([{"role": "user", "content": "hi"}])
    assert agent.spend_usd <= 225.0 and agent.spend_usd + reserve > 225.0  # holds stay: the call never returned


def test_nl_text_shows_a_closed_gate_as_closed():
    """R3's NL text fell back to a gate's initial state when it was not open, so an
    initially open gate that had been closed still read "open" (bug b)."""
    from gridworld.backends.minigrid_backend import MiniGridBackend
    from gridworld.task_spec import TaskSpecification
    from interface.renderer import _mechanism_lines

    spec_path = REPO / "ogbench/ogbench/procgen/maze_jsons/M14/25x25_dense_kr_sg_kb_mix_all_0.json"
    spec = TaskSpecification.from_dict(json.loads(spec_path.read_text()))
    be = MiniGridBackend(render_mode="rgb_array")
    be.configure(spec)
    _frame, state, _info = be.reset(seed=0)
    init_open = [g for g in spec.mechanisms.gates if g.initial_state == "open"]
    assert init_open, "fixture should have an initially open gate"
    closed = dataclasses.replace(state, open_gates=frozenset(set(state.open_gates) - {g.id for g in init_open}))
    text = "\n".join(_mechanism_lines(spec, closed))
    from interface.coords import to_row_col

    row, col = to_row_col(init_open[0].position)
    gate_lines = [line for line in text.splitlines() if "gate" in line.lower() and f"{row}" in line and f"{col}" in line]
    assert gate_lines and all("closed" in line for line in gate_lines), gate_lines


def _walled_goal_scene(with_portal: bool):
    """7x5 room; the goal sits behind a locked red door whose only key lies behind it."""
    W, H = 7, 5
    walls = [[x, y] for x in range(W) for y in range(H) if x in (0, W - 1) or y in (0, H - 1)]
    walls += [[4, 1], [4, 3]]
    mech = {"keys": [{"id": "kR", "position": [5, 3], "color": "red"}], "doors": [{"id": "DR", "position": [4, 2], "color": "red", "requires_key": "red",
                                   "initial_state": "locked"}],
            "switches": [], "gates": [], "blocks": [], "teleporters": [], "hazards": [], "rotating_tiles": [],
            "rotating_initial_directions": [], "frozen_tiles": [], "freeze_steps": 5,
            "death_portals": [[2, 3]] if with_portal else [], "phased_patches": []}
    return {"task_id": "stuck_rule_scene", "version": "2.0", "seed": 0, "difficulty_tier": 1, "description": "t",
            "maze": {"dimensions": [W, H], "walls": walls, "start": [1, 2], "goal": [5, 2]},
            "mechanisms": mech, "rules": {"key_consumption": True},
            "goal": {"type": "reach_position", "target": [5, 2]}, "max_steps": 50}


@pytest.mark.parametrize("with_portal,recovers", [(True, True), (False, False)])
def test_death_portal_recovers_flag(with_portal, recovers):
    """Both rules, asked for explicitly; the default is r3_mazes' (portal recovers)."""
    from gridworld.task_spec import TaskSpecification
    from gridworld.world_model import DEATH_PORTAL_RECOVERS_DEFAULT, TaskPlanningContext, goal_still_reachable
    from gridworld.backends.minigrid_backend import MiniGridBackend

    spec = TaskSpecification.from_dict(_walled_goal_scene(with_portal))
    be = MiniGridBackend(render_mode="rgb_array")
    be.configure(spec)
    be.reset(seed=0)
    env = be.env.unwrapped if hasattr(be.env, "unwrapped") else be.env
    ctx = env._planning_context()
    state = env._read_planner_state(ctx)
    assert DEATH_PORTAL_RECOVERS_DEFAULT is True
    assert goal_still_reachable(ctx, state, death_portal_recovers=False) is False  # the R3 rule: stuck either way
    assert goal_still_reachable(ctx, state, death_portal_recovers=True) is recovers
    assert goal_still_reachable(ctx, state) is recovers  # the default


def test_claude_spend_log(monkeypatch, tmp_path):
    claude_mod.CLAUDE_SPEND.reset()
    monkeypatch.setattr(claude_mod, "_post_messages", lambda *a, on_retry=None, **k: Reply(
        text="FINAL_OUTPUT: TURN_LEFT", usage={"input_tokens": 1000, "output_tokens": 500}, stop_reason="end_turn"))
    log, pause = tmp_path / "spend.jsonl", tmp_path / "PAUSE"
    monkeypatch.setenv("MULTINET_SPEND_LOG", str(log))
    monkeypatch.setenv("MULTINET_PAUSE_FILE", str(pause))
    agent = claude_mod.ClaudeAnthropicAgent(
        config=claude_mod.ClaudeAnthropicConfig(model="claude-fable-5-2", max_tokens=1000, spend_cap_usd=5.0), api_key="x")
    agent.generate([{"role": "user", "content": "hi"}])
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    assert rows[0]["call"] == 1 and rows[0]["output_tokens"] == 500
    assert rows[0]["usd"] == pytest.approx((1000 * 8 + 500 * 40) / 1e6)
    assert not pause.exists()  # no pause file: the call went straight through
    claude_mod.CLAUDE_SPEND.reset()


def test_claude_pause_blocks_until_removed(tmp_path):
    import threading
    import time as _time

    pause = tmp_path / "PAUSE"
    pause.write_text("")
    agent = claude_mod.ClaudeAnthropicAgent(
        config=claude_mod.ClaudeAnthropicConfig(model="claude-fable-5-2", pause_file=str(pause)), api_key="x")
    done = threading.Event()
    t = threading.Thread(target=lambda: (agent._wait_while_paused(poll_s=0.01), done.set()))
    t.start()
    _time.sleep(0.1)
    assert not done.is_set()
    pause.unlink()
    t.join(timeout=2)
    assert done.is_set()
