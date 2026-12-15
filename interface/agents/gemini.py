"""Google Gemini 4 agent (Gemini 4 Neon, Gemini 4 Carbon) via the Interactions API.

Neon and Carbon are two different models of one generation (as Opus/Fable or
Sol/Astra are): each has its own price row, thinking levels and output limits
below, and nothing is copied from one to the other.

Wire shape, from the Google AI docs read 2026-12-11 (URLs beside each table):
``POST {base_url}/interactions`` with ``x-goog-api-key``; ``input`` is a list of
``user_input`` / ``model_output`` steps whose content items are
``{"type": "text"}`` and ``{"type": "image", "data": <base64>, "mime_type"}``;
``system_instruction`` is a string. ``generation_config.thinking_level`` selects
depth and ``generation_config.max_output_tokens`` caps thinking AND visible
output together. ``temperature``/``top_p``/``top_k`` are ignored (Carbon) or
400 when out of range (Neon), so no sampling parameter is ever sent. The agent
sends ``store: false``: the runner is stateless and resends the whole prompt,
so nothing needs to be kept on Google's side (stored interactions are retained
55 days on the paid tier).

Caching is implicit only on Gemini 4 (no breakpoints, no explicit caches): a
prompt of 4,096+ tokens whose prefix was seen recently reads that prefix at 5%
of the input rate, best effort. The runner's cache-breakpoint markers are
dropped. From 2027-01-12 tokens written to the cache bill at 1.25x input.

Optional hard spend cap (``spend_cap_usd``): a per-process running total of
priced usage across every agent instance; once the total plus the worst case of
the next call would pass it, further requests raise instead of spending.
Restarting the process resets it, so pair it with an AI Studio project spend cap.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

from interface.agents.http_retry import call_with_retry, may_have_billed
from interface.agents.reply import Reply
from interface.agents.runner_messages import join_split_text, parse_runner_content

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-4-neon"
_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_AGENT_NAME = "Gemini agent"

# USD per 1M tokens: (input, cached input, output incl. thinking), by service
# tier. Source: https://aistudio.google.com/docs/pricing (ai.google.dev/gemini-api/docs/pricing
# redirects there), read 2026-12-11; each model's row was read separately and
# matches its own page (docs/whats-new-gemini-4-neon, docs/whats-new-gemini-4-carbon).
# Batch has the Flex rates but is not wired up here (no Batch-API path). No
# long-context tier is listed for either model. Neither model has a free tier.
# A model missing from this table cannot be given a spend cap (fails closed).
GEMINI_PRICES: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "gemini-4-neon": {
        "standard": (3.00, 0.15, 15.00),
        "flex": (1.50, 0.075, 7.50),
        "priority": (5.40, 0.27, 27.00),
    },
    "gemini-4-carbon": {
        "standard": (4.00, 0.20, 20.00),
        "flex": (2.00, 0.10, 10.00),
        "priority": (7.20, 0.36, 36.00),
    },
}

# Thinking levels each model accepts (API defaults: Neon high, Carbon medium).
# "minimal" is rejected by Gemini 4.
# Source: https://aistudio.google.com/docs/thinking and the two model pages
# (docs/models/gemini-4-neon, docs/models/gemini-4-carbon), read 2026-12-11.
THINKING_LEVELS: Dict[str, Tuple[str, ...]] = {
    "gemini-4-neon": ("low", "medium", "high", "xhigh"),
    "gemini-4-carbon": ("low", "medium", "high"),
}

# Most thinking + output one foreground request can return. Both models: 65,536
# (model pages). Carbon returns only 32,768 per NON-streaming request and then
# asks for a continuation; a streaming request gets the full 65,536
# (https://aistudio.google.com/docs/long-decode, docs/thinking, read 2026-12-11).
# Larger outputs need background execution, which this agent does not use.
SYNC_OUTPUT_CAP = 65_536
NON_STREAMING_OUTPUT_CAP: Dict[str, int] = {"gemini-4-carbon": 32_768}

# Implicit caching (https://aistudio.google.com/docs/caching, read 2026-12-11):
# hits need a 4,096-token prompt on both models; from 2027-01-12 "tokens written
# to the cache are billed at 1.25x your service tier's base input rate". The
# docs name no usage field for written tokens, so from that date the ledger
# prices every uncached input token of a cacheable prompt as written (an upper
# bound, which is the safe side for a cap).
MIN_CACHEABLE_INPUT_TOKENS = 4_096
CACHE_WRITE_MULTIPLIER = 1.25
CACHE_WRITE_BILLED_FROM = datetime.date(2027, 1, 12)

# Tokens per image by ``resolution`` (https://aistudio.google.com/docs/media-resolution,
# table "Gemini 4 and Gemini 3 models", read 2026-12-11). Unset = 1,120.
IMAGE_TOKENS = {"low": 280, "medium": 560, "high": 1120, "ultra_high": 2240}
DEFAULT_IMAGE_TOKENS = 1120

_SERVICE_TIERS = ("standard", "flex", "priority")
_TRUNCATED_STATUSES = ("incomplete", "requires_continuation")


def price_for(model: str, service_tier: Optional[str]) -> Tuple[float, float, float]:
    """Per-1M-token (input, cached input, output) USD for ``model`` on ``service_tier``."""
    try:
        return GEMINI_PRICES[model][service_tier or "standard"]
    except KeyError:
        raise ValueError(
            f"No Gemini price on record for model {model!r} (tier {service_tier or 'standard'!r})"
        ) from None


def cache_write_multiplier(today: Optional[datetime.date] = None) -> float:
    """1.25 once Google bills implicit cache writes (2027-01-12), 1.0 before."""
    today = today or datetime.date.today()
    return CACHE_WRITE_MULTIPLIER if today >= CACHE_WRITE_BILLED_FROM else 1.0


def usage_cost_usd(
    usage: Optional[Mapping[str, int]],
    prices: Tuple[float, float, float],
    write_multiplier: float = 1.0,
) -> float:
    """Price one normalized usage dict. ``input_tokens`` is the whole prompt and
    ``cached_input_tokens`` the part read from the cache; ``output_tokens``
    already includes thinking. With ``write_multiplier`` above 1, the uncached
    input of a cacheable prompt is priced as a cache write."""
    if not usage:
        return 0.0
    p_in, p_cached, p_out = prices
    total_in = int(usage.get("input_tokens", 0))
    cached = min(int(usage.get("cached_input_tokens", 0)), total_in)
    uncached_rate = p_in * (write_multiplier if total_in >= MIN_CACHEABLE_INPUT_TOKENS else 1.0)
    return (
        (total_in - cached) * uncached_rate
        + cached * p_cached
        + int(usage.get("output_tokens", 0)) * p_out
    ) / 1_000_000


class _SpendLedger:
    """Process-wide priced-usage total, shared by every agent instance."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.usd = 0.0

    def add(self, usd: float) -> float:
        with self._lock:
            self.usd += usd
            return self.usd

    def reset(self) -> None:
        with self._lock:
            self.usd = 0.0


SPEND = _SpendLedger()


class GeminiSpendCapReached(RuntimeError):
    """Raised before a request once the process-wide spend cap is reached."""


def _content_items(content: object, resolution: Optional[str]) -> List[Dict[str, object]]:
    content = join_split_text(content)
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    items: List[Dict[str, object]] = []
    for part in parse_runner_content(content):
        if part.kind == "text":
            if part.text:
                items.append({"type": "text", "text": part.text})
        elif part.image is not None:
            item: Dict[str, object] = {
                "type": "image",
                "data": part.image.data_b64,
                "mime_type": part.image.media_type,
            }
            if resolution:
                item["resolution"] = resolution
            items.append(item)
    return items


def _to_interaction_input(
    messages: List[dict], resolution: Optional[str]
) -> Tuple[Optional[str], List[Dict[str, object]]]:
    """Runner messages -> (system_instruction, step list)."""
    system: List[str] = []
    steps: List[Dict[str, object]] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content", "")
        if role == "system":
            system.append(str(content))
        elif role in ("user", "assistant"):
            if role == "assistant" and isinstance(content, str):
                content = content.strip()
            steps.append(
                {
                    "type": "user_input" if role == "user" else "model_output",
                    "content": _content_items(content, resolution),
                }
            )
        else:
            raise ValueError(f"Unsupported message role for {_AGENT_NAME}: {role!r}")
    return ("\n\n".join(system) if system else None), steps


def _build_body(
    system: Optional[str],
    steps: List[Dict[str, object]],
    *,
    model: str,
    max_tokens: int,
    thinking_level: Optional[str],
    thinking_summaries: Optional[str],
    service_tier: Optional[str],
    stream: bool,
    store: bool,
) -> Dict[str, object]:
    generation_config: Dict[str, object] = {"max_output_tokens": max_tokens}
    if thinking_level:
        generation_config["thinking_level"] = thinking_level
    if thinking_summaries:
        generation_config["thinking_summaries"] = thinking_summaries
    body: Dict[str, object] = {
        "model": model,
        "input": steps,
        "generation_config": generation_config,
        "store": store,
    }
    if system:
        body["system_instruction"] = system
    if service_tier:
        body["service_tier"] = service_tier
    if stream:
        body["stream"] = True
    return body


def _usage_from_payload(raw: object) -> Optional[Dict[str, int]]:
    """Interactions ``usage`` -> the runner's keys. ``output_tokens`` is the
    billed output: visible output plus thinking. The docs' own example counts
    thinking apart from ``total_output_tokens`` (62 in + 171 out + 297 thought
    = 530 total); when a response's ``total_tokens`` shows its output already
    includes thinking, thinking is not added a second time."""
    if not isinstance(raw, dict) or raw.get("total_input_tokens") is None:
        return None
    total_in = int(raw.get("total_input_tokens") or 0)
    visible = int(raw.get("total_output_tokens") or 0)
    thought = int(raw.get("total_thought_tokens") or 0)
    total = raw.get("total_tokens")
    if thought and total is not None and total_in + visible == int(total):
        visible = max(0, visible - thought)
    usage = {
        "input_tokens": total_in,
        "output_tokens": visible + thought,
        "total_tokens": total_in + visible + thought,
        "reasoning_tokens": thought,
    }
    # Named as the OpenAI agent names it (NOT cache_read_input_tokens, which
    # normalize_token_usage would fold back into input_tokens): cached tokens
    # are a subset of total_input_tokens.
    if raw.get("total_cached_tokens") is not None:
        usage["cached_input_tokens"] = int(raw["total_cached_tokens"])
    return usage


def _steps_text(steps: object) -> Tuple[str, Optional[str]]:
    """(visible text, thought summary) from an interaction's ``steps``."""
    text: List[str] = []
    thoughts: List[str] = []
    for step in steps if isinstance(steps, list) else []:
        if not isinstance(step, dict):
            continue
        if step.get("type") == "model_output":
            text += [str(c.get("text") or "") for c in step.get("content") or []
                     if isinstance(c, dict) and c.get("type") == "text"]
        elif step.get("type") == "thought":
            thoughts += [str(c.get("text") or "") for c in step.get("summary") or []
                         if isinstance(c, dict) and c.get("text")]
    return "".join(text).strip(), ("\n".join(thoughts) or None)


def _interaction_from_stream(lines) -> Dict[str, object]:
    """Fold a ``stream: true`` SSE body into one interaction-shaped dict: text
    from ``step.delta`` events of type ``text`` (thought summaries arrive as
    ``thought_summary`` deltas and are kept apart), status/usage/model from the
    ``interaction.*`` events (the last ones seen win)."""
    out: Dict[str, object] = {}
    text: List[str] = []
    thoughts: List[str] = []
    for raw in lines:
        line = raw.decode("utf-8", errors="replace").strip() if isinstance(raw, bytes) else str(raw).strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        event = json.loads(data)
        kind = event.get("event_type")
        if kind == "error":
            err = event.get("error") or {}
            raise RuntimeError(f"Gemini API stream error {err.get('code')}: {err.get('message')}")
        if kind == "step.delta":
            delta = event.get("delta") or {}
            if delta.get("type") == "text":
                text.append(str(delta.get("text") or ""))
            elif delta.get("type") == "thought_summary":
                content = delta.get("content") or {}
                if isinstance(content, dict) and content.get("text"):
                    thoughts.append(str(content["text"]))
            if event.get("total_usage"):
                out["usage"] = event["total_usage"]
        elif kind == "interaction.status_update":
            out.update({k: event[k] for k in ("status", "usage", "continuation_token") if event.get(k)})
        elif isinstance(event.get("interaction"), dict):
            out.update({k: v for k, v in event["interaction"].items() if v is not None and k != "steps"})
    out["_text"] = "".join(text).strip()
    out["_thinking"] = "\n".join(thoughts) or None
    return out


def _reply_from_interaction(payload: Dict[str, object]) -> Reply:
    if "_text" in payload:
        text, thinking = str(payload["_text"]), payload.get("_thinking")
    else:
        text, thinking = _steps_text(payload.get("steps"))
    status = payload.get("status")
    if status == "failed":
        raise RuntimeError(f"Gemini API interaction failed: {payload.get('errors')}")
    if status == "requires_continuation":
        logger.warning("%s: the request hit its per-request output cap (requires_continuation); "
                       "the reply is recorded as token-truncated, not continued.", _AGENT_NAME)
    # What was served: a Flex request is billed at the tier that ran it.
    meta = {k: payload[k] for k in ("model", "service_tier") if payload.get(k) is not None}
    return Reply(
        text=text,
        usage=_usage_from_payload(payload.get("usage")),
        thinking=thinking,  # type: ignore[arg-type]
        stop_reason=None if status is None else str(status),
        token_truncated=status in _TRUNCATED_STATUSES,
        meta=meta or None,
    )


@dataclass
class GeminiConfig:
    model: str = DEFAULT_GEMINI_MODEL
    # Provenance only: Gemini 4 ignores or rejects sampling params, so it is never sent.
    temperature: float = 0.0
    # Sent as generation_config.max_output_tokens (thinking + visible output together).
    max_tokens: int = 4096
    # Neon: low/medium/high/xhigh (API default high). Carbon: low/medium/high
    # (API default medium). None leaves the API default.
    thinking_level: Optional[str] = None
    # "auto" returns thought summaries (recorded as Reply.thinking); None leaves the API default.
    thinking_summaries: Optional[str] = None
    # "flex" (half price, 1-15 min queue) | "priority" | None = standard.
    service_tier: Optional[str] = None
    # Per-image ``resolution``: low/medium/high/ultra_high; None = API default (1,120 tokens).
    media_resolution: Optional[str] = None
    # Server-sent events. Required on Carbon above 32,768 max_tokens.
    stream: bool = False
    store: bool = False
    timeout: Optional[float] = 900.0
    max_attempts: int = 5
    spend_cap_usd: Optional[float] = None
    base_url: str = _DEFAULT_BASE_URL
    # In-flight monitoring, as the Claude agent: one JSON line per call
    # ($MULTINET_SPEND_LOG), and wait before the next call while the pause file
    # exists ($MULTINET_PAUSE_FILE).
    spend_log_path: Optional[str] = None
    pause_file: Optional[str] = None


@dataclass
class GeminiAgent:
    """Gemini 4 Neon or Carbon via the Interactions API (`GEMINI_API_KEY`). Supports vision user turns."""

    config: GeminiConfig = field(default_factory=GeminiConfig)
    api_key: Optional[str] = None
    last_usage: Optional[Dict[str, int]] = field(default=None, init=False)
    last_thinking: Optional[str] = field(default=None, init=False)
    _last_input_tokens: int = field(default=0, init=False)
    _calls: int = field(default=0, init=False)
    _own_usd: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        c = self.config
        c.spend_log_path = c.spend_log_path or os.environ.get("MULTINET_SPEND_LOG") or None
        c.pause_file = c.pause_file or os.environ.get("MULTINET_PAUSE_FILE") or None
        key = (self.api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
        if not key:
            raise ValueError(
                "No Gemini API key found. Set GEMINI_API_KEY or pass api_key=... to GeminiAgent."
            )
        self.api_key = key
        if c.service_tier is not None and c.service_tier not in _SERVICE_TIERS:
            raise ValueError(f"service_tier {c.service_tier!r} is not one of {_SERVICE_TIERS}")
        if c.media_resolution is not None and c.media_resolution not in IMAGE_TOKENS:
            raise ValueError(f"media_resolution {c.media_resolution!r} is not one of {tuple(IMAGE_TOKENS)}")
        levels = THINKING_LEVELS.get(c.model)
        if c.thinking_level is not None and levels is not None and c.thinking_level not in levels:
            raise ValueError(f"{c.model} accepts thinking_level {levels}, not {c.thinking_level!r}")
        if c.max_tokens > SYNC_OUTPUT_CAP:
            raise ValueError(
                f"max_tokens {c.max_tokens} is over the {SYNC_OUTPUT_CAP} a foreground Gemini 4 request returns"
            )
        hop = NON_STREAMING_OUTPUT_CAP.get(c.model)
        if hop is not None and c.max_tokens > hop and not c.stream:
            raise ValueError(
                f"{c.model} returns at most {hop} tokens per non-streaming request; "
                f"set stream: true for max_tokens {c.max_tokens}."
            )
        # Fail closed at construction: a spend cap we cannot price is no cap at all.
        self._prices = price_for(c.model, c.service_tier) if c.spend_cap_usd is not None else None

    def worst_next_call_usd(self) -> float:
        """Most the next request can cost: the estimated prompt all uncached and
        written to the cache, plus a full max_tokens of output."""
        if self._prices is None:
            return 0.0
        est_in = int(self._last_input_tokens * 1.1) + 8000
        p_in, _p_cached, p_out = self._prices
        return (est_in * p_in * CACHE_WRITE_MULTIPLIER + self.config.max_tokens * p_out) / 1_000_000

    def _wait_while_paused(self, poll_s: float = 30.0) -> None:
        pause = self.config.pause_file
        if not pause or not os.path.exists(pause):
            return
        logger.warning("%s paused by %s; waiting before the next call", _AGENT_NAME, pause)
        while os.path.exists(pause):
            time.sleep(poll_s)
        logger.warning("%s resumed (%s removed)", _AGENT_NAME, pause)

    def _log_call(self, usage: Mapping[str, int], usd: float, reserved: float, latency: float, reply: Reply) -> None:
        path = self.config.spend_log_path
        if not path:
            return
        row = {"t": round(time.time(), 1), "call": self._calls, "usd": round(usd, 5),
               "own_usd": round(self._own_usd, 4), "ledger_usd": round(SPEND.usd, 4),
               "reserved_for_retries_usd": round(reserved, 4), "input_tokens": usage.get("input_tokens"),
               "cache_read": usage.get("cached_input_tokens"), "output_tokens": usage.get("output_tokens"),
               "reasoning_tokens": usage.get("reasoning_tokens"), "latency_s": round(latency, 1),
               "http_retries": (reply.meta or {}).get("http_retries", []), "stop_reason": reply.stop_reason}
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def _post(self, body: Dict[str, object], on_retry=None) -> Dict[str, object]:
        req = urllib.request.Request(
            f"{self.config.base_url.rstrip('/')}/interactions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": str(self.api_key)},
            method="POST",
        )
        timeout = self.config.timeout or 900.0

        def _do_request():
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    if self.config.stream:
                        return _interaction_from_stream(resp)
                    return json.loads(resp.read().decode())
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")
                # Billing stops that never clear on retry (docs/api-errors, docs/billing):
                # 402 payment_required = Prepay credits depleted; 429 quota_exceeded =
                # daily quota spent. Rate limits (429 rate_limit_exceeded /
                # too_many_requests) and Flex capacity (429/503) do retry.
                if exc.code == 402 or (exc.code == 429 and "quota_exceeded" in detail):
                    raise RuntimeError(
                        f"Gemini API quota exhausted (HTTP {exc.code}): {detail}"
                    ) from exc
                exc.detail = detail  # type: ignore[attr-defined]
                raise

        try:
            return call_with_retry(_do_request, max_attempts=self.config.max_attempts, on_retry=on_retry)
        except urllib.error.HTTPError as exc:
            detail = getattr(exc, "detail", "")
            raise RuntimeError(f"Gemini API HTTP {exc.code}: {detail}") from exc
        except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
            if isinstance(exc, urllib.error.URLError) and not isinstance(
                exc.reason, (TimeoutError, socket.timeout)
            ):
                raise RuntimeError(f"Gemini API request failed: {exc}") from exc
            raise RuntimeError(f"Gemini API timed out after {timeout:.0f}s.") from exc

    def generate(self, messages: List[dict]) -> Reply:
        self._wait_while_paused()
        cap = self.config.spend_cap_usd
        reserve = self.worst_next_call_usd() if cap is not None else 0.0
        if cap is not None and SPEND.usd + reserve > cap:
            raise GeminiSpendCapReached(
                f"Gemini spend cap ${cap:.2f} reached: running total ${SPEND.usd:.2f} plus the worst case "
                f"of the next call ${reserve:.2f} would pass it; refusing request."
            )
        retries: List[str] = []
        reserved = [0.0]

        def _on_retry(exc: BaseException, attempt: int) -> None:
            retries.append(type(exc).__name__)
            # The lost attempt may still be billed: hold a worst-case call for it.
            if cap is not None and may_have_billed(exc):
                SPEND.add(reserve)
                reserved[0] += reserve

        t0 = time.time()
        system, steps = _to_interaction_input(messages, self.config.media_resolution)
        body = _build_body(
            system,
            steps,
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            thinking_level=self.config.thinking_level,
            thinking_summaries=self.config.thinking_summaries,
            service_tier=self.config.service_tier,
            stream=self.config.stream,
            store=self.config.store,
        )
        reply = _reply_from_interaction(self._post(body, on_retry=_on_retry))
        meta = dict(reply.meta or {})
        if retries:
            meta["http_retries"] = retries
        requested_tier = self.config.service_tier or "standard"
        if meta.get("service_tier") not in (None, requested_tier):
            logger.warning(
                "%s: requested service_tier=%s but the response says %s; spend is priced at the requested tier.",
                _AGENT_NAME, requested_tier, meta.get("service_tier"),
            )
        reply.meta = meta or None
        usage = reply.usage or {}
        self._last_input_tokens = int(usage.get("input_tokens") or 0) or self._last_input_tokens
        usd = 0.0
        if self._prices is not None:
            # A reply without usage cannot be priced: charge the worst case rather than nothing.
            usd = usage_cost_usd(usage, self._prices, cache_write_multiplier()) if usage else reserve
            SPEND.add(usd)
        self._calls += 1
        self._own_usd += usd + reserved[0]
        self._log_call(usage, usd, reserved[0], time.time() - t0, reply)
        return reply

    def __call__(self, messages: List[dict]) -> str:
        reply = self.generate(messages)
        self.last_usage = reply.usage
        self.last_thinking = reply.thinking
        return reply.text
