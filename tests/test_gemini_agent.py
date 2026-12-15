"""Gemini 4 agent (Neon, Carbon) over scripted HTTP: no network, no key."""
from __future__ import annotations

import datetime
import io
import json
import socket
import urllib.error
import urllib.request

import pytest

from interface.agents import gemini
from interface.agents.gemini import (
    SPEND,
    GeminiAgent,
    GeminiConfig,
    GeminiSpendCapReached,
    price_for,
    usage_cost_usd,
)
from interface.telemetry import token_count_from_record
from scripts.run_pipeline import _build_agent_from_spec


class _FakeResponse:
    def __init__(self, payload=None, lines=None):
        self._payload, self._lines = payload, lines or []
        self.headers = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __iter__(self):
        return iter(self._lines)


# Usage shaped as the thinking guide's example: thinking counted apart from output.
_INTERACTION = {
    "id": "v1_abc",
    "model": "gemini-4-neon",
    "status": "completed",
    "service_tier": "standard",
    "steps": [
        {"type": "thought", "signature": "sig", "summary": [{"type": "text", "text": "plan the turn"}]},
        {"type": "model_output", "content": [{"type": "text", "text": "FINAL_OUTPUT: MOVE_FORWARD"}]},
    ],
    "usage": {"total_input_tokens": 10_000, "total_cached_tokens": 8_000, "total_output_tokens": 100,
              "total_thought_tokens": 300, "total_tokens": 10_400},
}

_MESSAGES = [
    {"role": "system", "content": "system prompt"},
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "look", "cache_breakpoint": True},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc123"}},
        ],
    },
]


@pytest.fixture(autouse=True)
def _reset_spend(monkeypatch):
    monkeypatch.delenv("MULTINET_SPEND_LOG", raising=False)
    monkeypatch.delenv("MULTINET_PAUSE_FILE", raising=False)
    SPEND.reset()
    yield
    SPEND.reset()


def _capture(monkeypatch, payload=_INTERACTION, lines=None):
    seen = {"calls": 0}

    def fake_urlopen(req, timeout):
        seen["calls"] += 1
        seen["url"] = req.full_url
        seen["key"] = req.get_header("X-goog-api-key")
        seen["authorization"] = req.get_header("Authorization")
        seen["timeout"] = timeout
        seen["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResponse(payload, lines)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return seen


def test_neon_and_carbon_are_priced_separately():
    # https://aistudio.google.com/docs/pricing, read 2026-12-11: (input, cached input, output incl. thinking).
    assert price_for("gemini-4-neon", None) == (3.00, 0.15, 15.00)
    assert price_for("gemini-4-neon", "flex") == (1.50, 0.075, 7.50)
    assert price_for("gemini-4-neon", "priority") == (5.40, 0.27, 27.00)
    assert price_for("gemini-4-carbon", None) == (4.00, 0.20, 20.00)
    assert price_for("gemini-4-carbon", "flex") == (2.00, 0.10, 10.00)
    assert price_for("gemini-4-carbon", "priority") == (7.20, 0.36, 36.00)
    assert gemini.GEMINI_PRICES["gemini-4-neon"] != gemini.GEMINI_PRICES["gemini-4-carbon"]


def test_request_is_a_stateless_interaction(monkeypatch):
    seen = _capture(monkeypatch)
    agent = GeminiAgent(
        GeminiConfig(model="gemini-4-neon", max_tokens=64000, thinking_level="xhigh", timeout=1800, temperature=1.0),
        api_key="secret",
    )
    reply = agent.generate(_MESSAGES)

    assert seen["url"] == "https://generativelanguage.googleapis.com/v1beta/interactions"
    assert seen["key"] == "secret" and seen["authorization"] is None
    assert seen["timeout"] == 1800
    body = seen["body"]
    assert body["model"] == "gemini-4-neon"
    assert body["system_instruction"] == "system prompt"
    assert body["generation_config"] == {"max_output_tokens": 64000, "thinking_level": "xhigh"}
    assert body["store"] is False
    # Sampling params are ignored or rejected by Gemini 4; default tier and no stream are left unsaid.
    for banned in ("temperature", "top_p", "top_k", "service_tier", "stream", "cache_control"):
        assert banned not in body and banned not in body["generation_config"]
    # Runner-only cache markers never reach the API (caching is implicit only).
    assert body["input"] == [{"type": "user_input", "content": [
        {"type": "text", "text": "look"},
        {"type": "image", "data": "abc123", "mime_type": "image/png"},
    ]}]
    assert "cache_breakpoint" in _MESSAGES[1]["content"][0]  # the runner's list is not mutated
    assert reply.text == "FINAL_OUTPUT: MOVE_FORWARD"
    assert reply.thinking == "plan the turn"
    assert reply.stop_reason == "completed" and reply.token_truncated is False
    assert reply.meta == {"model": "gemini-4-neon", "service_tier": "standard"}


def test_assistant_turns_split_text_tier_and_resolution(monkeypatch):
    seen = _capture(monkeypatch)
    agent = GeminiAgent(GeminiConfig(service_tier="flex", media_resolution="low", thinking_summaries="auto"),
                        api_key="k")
    agent.generate([
        {"role": "user", "content": [{"type": "text", "text": "a", "text_continues": True},
                                     {"type": "text", "text": "b"},
                                     {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,xyz"}}]},
        {"role": "assistant", "content": " FINAL_OUTPUT: TURN_LEFT\n"},
        {"role": "user", "content": "next"},
    ])
    body = seen["body"]
    assert body["service_tier"] == "flex"
    assert body["generation_config"]["thinking_summaries"] == "auto"
    assert [s["type"] for s in body["input"]] == ["user_input", "model_output", "user_input"]
    assert body["input"][0]["content"] == [
        {"type": "text", "text": "ab"},
        {"type": "image", "data": "xyz", "mime_type": "image/jpeg", "resolution": "low"},
    ]
    assert body["input"][1]["content"] == [{"type": "text", "text": "FINAL_OUTPUT: TURN_LEFT"}]
    assert "system_instruction" not in body


def test_usage_counts_thinking_as_output_and_cached_as_part_of_input(monkeypatch):
    _capture(monkeypatch)
    reply = GeminiAgent(GeminiConfig(), api_key="k").generate(_MESSAGES)
    assert reply.usage == {"input_tokens": 10_000, "output_tokens": 400, "total_tokens": 10_400,
                           "reasoning_tokens": 300, "cached_input_tokens": 8_000}
    # Re-normalizing downstream must not fold cached tokens into input again.
    assert token_count_from_record({"usage": reply.usage}) == 10_400


def test_thinking_already_inside_output_is_not_counted_twice():
    usage = gemini._usage_from_payload({"total_input_tokens": 1000, "total_output_tokens": 400,
                                        "total_thought_tokens": 300, "total_tokens": 1400})
    assert (usage["output_tokens"], usage["reasoning_tokens"], usage["total_tokens"]) == (400, 300, 1400)
    assert gemini._usage_from_payload({"total_output_tokens": 5}) is None  # no input count: not a usage block


def test_cost_prices_cached_input_and_thinking():
    usage = {"input_tokens": 10_000, "cached_input_tokens": 8_000, "output_tokens": 400}
    assert usage_cost_usd(usage, price_for("gemini-4-neon", None)) == pytest.approx(
        (2_000 * 3.00 + 8_000 * 0.15 + 400 * 15.00) / 1e6)
    assert usage_cost_usd(usage, price_for("gemini-4-carbon", None)) == pytest.approx(
        (2_000 * 4.00 + 8_000 * 0.20 + 400 * 20.00) / 1e6)
    assert usage_cost_usd(None, price_for("gemini-4-neon", None)) == 0.0
    # More cached than input cannot make the uncached part negative.
    assert usage_cost_usd({"input_tokens": 100, "cached_input_tokens": 500, "output_tokens": 0},
                          (3.00, 0.15, 15.00)) == pytest.approx(100 * 0.15 / 1e6)


def test_cache_writes_bill_at_125_percent_from_2027_01_12():
    assert gemini.cache_write_multiplier(datetime.date(2027, 1, 11)) == 1.0
    assert gemini.cache_write_multiplier(datetime.date(2027, 1, 12)) == 1.25
    prices = price_for("gemini-4-neon", None)
    big = {"input_tokens": 10_000, "cached_input_tokens": 8_000, "output_tokens": 0}
    assert usage_cost_usd(big, prices, 1.25) == pytest.approx((2_000 * 3.00 * 1.25 + 8_000 * 0.15) / 1e6)
    # Under 4,096 input tokens nothing is cacheable, so nothing is written.
    small = {"input_tokens": 4_095, "cached_input_tokens": 0, "output_tokens": 0}
    assert usage_cost_usd(small, prices, 1.25) == pytest.approx(4_095 * 3.00 / 1e6)


@pytest.mark.parametrize("status", ["incomplete", "requires_continuation"])
def test_output_cap_statuses_are_token_truncated(monkeypatch, status):
    payload = {"status": status, "steps": [],
               "usage": {"total_input_tokens": 10, "total_output_tokens": 0, "total_thought_tokens": 128}}
    _capture(monkeypatch, payload)
    reply = GeminiAgent(GeminiConfig(max_tokens=128), api_key="k").generate(_MESSAGES)
    assert reply.text == "" and reply.stop_reason == status and reply.token_truncated is True
    assert reply.usage["output_tokens"] == 128  # thinking is billed even when nothing visible came back


def test_failed_interaction_raises(monkeypatch):
    _capture(monkeypatch, {"status": "failed", "errors": [{"code": "api_error", "message": "boom"}]})
    with pytest.raises(RuntimeError, match="interaction failed.*boom"):
        GeminiAgent(GeminiConfig(), api_key="k").generate(_MESSAGES)


def _sse(*events):
    return [f"data: {json.dumps(e)}\n".encode() for e in events] + [b"\n", b"data: [DONE]\n"]


def test_streamed_reply_is_folded_into_one_interaction(monkeypatch):
    lines = _sse(
        {"event_type": "interaction.created", "interaction": {"id": "v1_x", "model": "gemini-4-carbon",
                                                              "status": "in_progress"}},
        {"event_type": "step.start", "index": 0, "step": {"type": "thought"}},
        {"event_type": "step.delta", "index": 0, "delta": {"type": "thought_summary",
                                                           "content": {"type": "text", "text": "weigh the doors"}}},
        {"event_type": "step.start", "index": 1, "step": {"type": "model_output"}},
        {"event_type": "step.delta", "index": 1, "delta": {"type": "text", "text": "FINAL_OUTPUT: "}},
        {"event_type": "step.delta", "index": 1, "delta": {"type": "text", "text": "TOGGLE"}},
        {"event_type": "step.stop", "index": 1},
        {"event_type": "interaction.completed", "interaction": {
            "id": "v1_x", "model": "gemini-4-carbon", "status": "completed",
            "usage": {"total_input_tokens": 5000, "total_cached_tokens": 4500, "total_output_tokens": 6,
                      "total_thought_tokens": 40_000, "total_tokens": 45_006}}},
    )
    seen = _capture(monkeypatch, lines=lines)
    agent = GeminiAgent(GeminiConfig(model="gemini-4-carbon", max_tokens=64000, thinking_level="high",
                                     stream=True, spend_cap_usd=50), api_key="k")
    reply = agent.generate(_MESSAGES)
    assert seen["body"]["stream"] is True
    assert reply.text == "FINAL_OUTPUT: TOGGLE" and reply.thinking == "weigh the doors"
    assert reply.stop_reason == "completed" and reply.meta == {"model": "gemini-4-carbon"}
    assert reply.usage["output_tokens"] == 40_006 and reply.usage["cached_input_tokens"] == 4500
    assert SPEND.usd == pytest.approx((500 * 4.00 + 4500 * 0.20 + 40_006 * 20.00) / 1e6)


def test_stream_error_event_raises(monkeypatch):
    _capture(monkeypatch, lines=_sse({"event_type": "error", "error": {"code": "api_error", "message": "boom"}}))
    with pytest.raises(RuntimeError, match="stream error api_error: boom"):
        GeminiAgent(GeminiConfig(stream=True), api_key="k").generate(_MESSAGES)


def test_a_capped_reply_without_usage_is_charged_the_worst_case(monkeypatch):
    _capture(monkeypatch, lines=_sse({"event_type": "step.delta", "index": 0,
                                      "delta": {"type": "text", "text": "FINAL_OUTPUT: DONE"}}))
    agent = GeminiAgent(GeminiConfig(stream=True, max_tokens=1000, spend_cap_usd=5), api_key="k")
    reserve = agent.worst_next_call_usd()
    assert agent.generate(_MESSAGES).usage is None
    assert SPEND.usd == pytest.approx(reserve) and reserve > 0


def test_each_model_has_its_own_thinking_levels():
    GeminiAgent(GeminiConfig(model="gemini-4-neon", thinking_level="xhigh"), api_key="k")
    GeminiAgent(GeminiConfig(model="gemini-4-carbon", thinking_level="high", ), api_key="k")
    with pytest.raises(ValueError, match="gemini-4-carbon accepts"):
        GeminiAgent(GeminiConfig(model="gemini-4-carbon", thinking_level="xhigh"), api_key="k")
    for model in ("gemini-4-neon", "gemini-4-carbon"):
        with pytest.raises(ValueError, match="accepts thinking_level"):
            GeminiAgent(GeminiConfig(model=model, thinking_level="minimal"), api_key="k")


def test_carbon_needs_streaming_above_its_non_streaming_cap():
    with pytest.raises(ValueError, match="32768.*stream"):
        GeminiAgent(GeminiConfig(model="gemini-4-carbon", max_tokens=64000), api_key="k")
    GeminiAgent(GeminiConfig(model="gemini-4-carbon", max_tokens=32768), api_key="k")
    GeminiAgent(GeminiConfig(model="gemini-4-carbon", max_tokens=64000, stream=True), api_key="k")
    GeminiAgent(GeminiConfig(model="gemini-4-neon", max_tokens=64000), api_key="k")  # Neon: 65,536 either way
    for model in ("gemini-4-neon", "gemini-4-carbon"):
        with pytest.raises(ValueError, match="65536"):
            GeminiAgent(GeminiConfig(model=model, max_tokens=65537, stream=True), api_key="k")


def test_bad_tier_and_resolution_rejected():
    with pytest.raises(ValueError, match="service_tier"):
        GeminiAgent(GeminiConfig(service_tier="batch"), api_key="k")
    with pytest.raises(ValueError, match="media_resolution"):
        GeminiAgent(GeminiConfig(media_resolution="auto"), api_key="k")


def test_spend_cap_requires_a_known_price():
    with pytest.raises(ValueError, match="No Gemini price"):
        GeminiAgent(GeminiConfig(model="gemini-4-argon", spend_cap_usd=5), api_key="k")
    with pytest.raises(ValueError, match="No Gemini price"):
        GeminiAgent(GeminiConfig(model="gemini-5-unknown", spend_cap_usd=5), api_key="k")
    GeminiAgent(GeminiConfig(model="gemini-5-unknown"), api_key="k")  # uncapped use is not blocked


def test_spend_cap_blocks_before_the_call_that_could_pass_it(monkeypatch):
    seen = _capture(monkeypatch)
    # Worst first call on Neon: 8k input written at 1.25x ($0.03) + 4,096 output ($0.06144) = $0.09144.
    cfg = GeminiConfig(model="gemini-4-neon", spend_cap_usd=0.10)
    agent = GeminiAgent(cfg, api_key="k")
    assert agent.worst_next_call_usd() == pytest.approx(0.09144)
    agent.generate(_MESSAGES)
    assert SPEND.usd == pytest.approx((2_000 * 3.00 + 8_000 * 0.15 + 400 * 15.00) / 1e6)
    # The ledger is process-wide: a fresh agent is blocked too, before any request.
    with pytest.raises(GeminiSpendCapReached):
        GeminiAgent(cfg, api_key="k").generate(_MESSAGES)
    assert seen["calls"] == 1 and SPEND.usd <= cfg.spend_cap_usd


def test_timeout_retry_reserves_a_worst_case_call(monkeypatch):
    calls = {"n": 0}

    def fake(req, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            raise socket.timeout("read timed out")
        return _FakeResponse(_INTERACTION)

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    monkeypatch.setattr("interface.agents.http_retry.time.sleep", lambda s: None)
    agent = GeminiAgent(GeminiConfig(model="gemini-4-carbon", max_tokens=1000, spend_cap_usd=5.0), api_key="k")
    reserve = agent.worst_next_call_usd()
    reply = agent.generate(_MESSAGES)
    assert reply.meta["http_retries"] == ["TimeoutError"]
    assert SPEND.usd == pytest.approx(reserve + (2_000 * 4.00 + 8_000 * 0.20 + 400 * 20.00) / 1e6)


def _http_error(code, body):
    def fake_urlopen(req, timeout):
        fake_urlopen.calls += 1
        raise urllib.error.HTTPError(req.full_url, code, "err", {}, io.BytesIO(body))

    fake_urlopen.calls = 0
    return fake_urlopen


@pytest.mark.parametrize("code,body", [
    (402, b'{"error": {"code": "payment_required", "message": "Your Prepay credit balance is depleted."}}'),
    (429, b'{"error": {"code": "quota_exceeded", "message": "daily quota"}}'),
])
def test_billing_stops_are_not_retried(monkeypatch, code, body):
    fake = _http_error(code, body)
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    with pytest.raises(RuntimeError, match=f"quota exhausted \\(HTTP {code}\\)"):
        GeminiAgent(GeminiConfig(max_attempts=5), api_key="k").generate(_MESSAGES)
    assert fake.calls == 1


@pytest.mark.parametrize("code,body", [
    (429, b'{"error": {"code": "rate_limit_exceeded", "message": "slow down"}}'),
    (503, b'{"error": {"code": "service_unavailable", "message": "The system is currently at capacity."}}'),
])
def test_rate_limits_and_capacity_are_retried_without_a_reserve(monkeypatch, code, body):
    fake = _http_error(code, body)
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    monkeypatch.setattr("interface.agents.http_retry.time.sleep", lambda s: None)
    with pytest.raises(RuntimeError, match=f"HTTP {code}"):
        GeminiAgent(GeminiConfig(max_attempts=3, spend_cap_usd=5), api_key="k").generate(_MESSAGES)
    assert fake.calls == 3
    assert SPEND.usd == 0.0  # an HTTP error answer is not billed


def test_bad_request_reports_body_and_is_not_retried(monkeypatch):
    fake = _http_error(400, b'{"error": {"code": "invalid_request", "message": "bad level"}}')
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    with pytest.raises(RuntimeError, match="HTTP 400.*bad level"):
        GeminiAgent(GeminiConfig(), api_key="k").generate(_MESSAGES)
    assert fake.calls == 1


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiAgent(GeminiConfig())


def test_spend_log_and_pause_file(monkeypatch, tmp_path):
    _capture(monkeypatch)
    log, pause = tmp_path / "ep.spend.jsonl", tmp_path / "PAUSE"
    monkeypatch.setenv("MULTINET_SPEND_LOG", str(log))
    monkeypatch.setenv("MULTINET_PAUSE_FILE", str(pause))
    agent = GeminiAgent(GeminiConfig(spend_cap_usd=5), api_key="k")
    assert agent(_MESSAGES) == "FINAL_OUTPUT: MOVE_FORWARD"
    assert agent.last_usage["reasoning_tokens"] == 300 and agent.last_thinking == "plan the turn"
    (row,) = [json.loads(line) for line in log.read_text().splitlines()]
    assert (row["call"], row["input_tokens"], row["cache_read"], row["output_tokens"]) == (1, 10_000, 8_000, 400)
    assert row["usd"] == pytest.approx(0.0132) and row["stop_reason"] == "completed"
    # While the pause file exists the agent waits; it goes on when the file is removed.
    pause.touch()
    monkeypatch.setattr(gemini.time, "sleep", lambda s: pause.unlink())
    agent.generate(_MESSAGES)
    assert len(log.read_text().splitlines()) == 2


@pytest.mark.parametrize("name,entry,expected", [
    ("neon", {"provider": "gemini", "model": "gemini-4-neon", "thinking_level": "xhigh", "max_tokens": 64000,
              "timeout": 1800, "max_attempts": 8, "spend_cap_usd": 30}, ("gemini-4-neon", "xhigh", False)),
    ("carbon", {"provider": "gemini", "model": "gemini-4-carbon", "thinking_level": "high", "stream": True,
                "max_tokens": 64000, "timeout": 1800, "max_attempts": 8, "spend_cap_usd": 40},
     ("gemini-4-carbon", "high", True)),
])
def test_factory_and_resume_build_the_same_agent(monkeypatch, name, entry, expected):
    from scripts.resume_from_archive import build_live_agent

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    agent, model = _build_agent_from_spec(name, {**entry, "group": "g", "tasks": ["t"]})
    assert isinstance(agent, GeminiAgent) and model == expected[0]
    c = agent.config
    assert (c.model, c.thinking_level, c.stream) == expected
    assert (c.max_tokens, c.timeout, c.max_attempts, c.spend_cap_usd) == (64000, 1800.0, 8, float(entry["spend_cap_usd"]))
    with pytest.raises(SystemExit, match="spend-cap-usd"):
        build_live_agent(entry, spend_cap_usd=None, log=lambda _m: None)
    resumed = build_live_agent({**entry, "group": "g", "tasks": ["t"]}, spend_cap_usd=7, log=lambda _m: None)
    assert isinstance(resumed, GeminiAgent)
    assert (resumed.config.model, resumed.config.thinking_level, resumed.config.stream) == expected
    assert resumed.config.spend_cap_usd == 7.0 and resumed.config.max_tokens == 64000


def test_topology_asks_for_the_gemini_key():
    from scripts.distributed_topology import derive_topology

    topo = derive_topology({"models": {"neon": {"provider": "gemini", "group": "neon-smoke"}}}, "run1")
    assert "GEMINI_API_KEY" in json.dumps(topo)


def test_api_key_file_line_4_is_gemini(monkeypatch, tmp_path):
    from interface.agents import api_keys

    (tmp_path / "api_key.txt").write_text("a\nm\no\ng-key\n")
    monkeypatch.setattr(api_keys, "_API_KEY_FILE", tmp_path / "api_key.txt")
    for name in ("ANTHROPIC_API_KEY", "MOONSHOT_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    api_keys.ensure_api_keys_from_file()
    import os

    assert os.environ["GEMINI_API_KEY"] == "g-key" and os.environ["OPENAI_API_KEY"] == "o"
