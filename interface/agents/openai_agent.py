"""OpenAI reasoning-model agent (GPT-6 Astra, GPT-5.6 Sol/Terra/Luna) via Chat Completions.

Wire shape follows the OpenAI reasoning-model rules (developers.openai.com, 2026-09):
``max_completion_tokens`` caps visible AND reasoning tokens together;
``reasoning_effort`` selects depth (Astra: low/medium/high/xhigh/max — ``none``
400s); ``temperature``/``top_p`` are unsupported on reasoning models, so no
sampling parameter is ever sent. Chat Completions returns no reasoning text —
only its size, in ``usage.completion_tokens_details.reasoning_tokens`` (billed as
output), which is surfaced as ``usage["reasoning_tokens"]``.

``service_tier="flex"`` bills at Batch-API rates on synchronous calls; when flex
capacity is short OpenAI answers ``429 Resource Unavailable`` (not charged), which
the shared retry helper backs off on like any other 429.

Optional hard spend cap (``spend_cap_usd``): a per-process running total of
priced usage across every agent instance; once reached, further requests raise
instead of spending. Restarting the process resets it, so pair it with an
OpenAI project budget limit.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from interface.agents.http_retry import call_with_retry, lost_after_send
from interface.agents.reply import Reply, detect_token_truncated
from interface.telemetry import normalize_token_usage

logger = logging.getLogger(__name__)

DEFAULT_OPENAI_MODEL = "gpt-6-astra"
_DEFAULT_BASE_URL = "https://api.openai.com/v1"
_AGENT_NAME = "OpenAI agent"
_BREAKPOINT = {"mode": "explicit"}
_MAX_BREAKPOINTS = 4
_CACHE_WRITE_MULTIPLIER = 1.25

# USD per 1M tokens: (input, cached input, output). Source:
# https://developers.openai.com/api/docs/pricing (fetched 2026-09-12; Astra rows
# re-read 2026-11-28). Flex and Batch share one rate; "default" is the standard
# tier. Requests over LONG_CONTEXT_INPUT_TOKENS input tokens bill at the
# OPENAI_LONG_CONTEXT_PRICES rates instead (full-history 3D episodes reach them).
OPENAI_PRICES: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "gpt-6-astra": {"default": (10.00, 1.00, 50.00), "flex": (5.00, 0.50, 25.00)},
    # GPT-6.2 Astra has no Flex tier (pricing page, 2026-11-28).
    "gpt-6.2-astra": {"default": (8.00, 0.40, 40.00)},
    # GPT-6.3 Astra: same rates as 6.2, no Flex tier (pricing page, 2026-12-15).
    "gpt-6.3-astra": {"default": (8.00, 0.40, 40.00)},
    # gpt-6-sol / gpt-6-luna: same pricing page, fetched 2026-09-26.
    "gpt-6-sol": {"default": (2.00, 0.20, 10.00), "flex": (1.00, 0.10, 5.00)},
    "gpt-6-luna": {"default": (0.10, 0.01, 0.50), "flex": (0.05, 0.005, 0.25)},
    "gpt-5.6-sol": {"default": (4.00, 0.40, 20.00), "flex": (2.00, 0.20, 10.00)},
    "gpt-5.6-terra": {"default": (2.00, 0.20, 12.00), "flex": (1.00, 0.10, 6.00)},
    "gpt-5.6-luna": {"default": (0.20, 0.02, 1.20), "flex": (0.10, 0.01, 0.60)},
}

# "Long context: >272K input tokens": input and cached input x2, output x1.5.
LONG_CONTEXT_INPUT_TOKENS = 272_000
OPENAI_LONG_CONTEXT_PRICES: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "gpt-6-astra": {"default": (20.00, 2.00, 75.00), "flex": (10.00, 1.00, 37.50)},
    "gpt-6.2-astra": {"default": (16.00, 0.80, 60.00)},
    "gpt-6.3-astra": {"default": (16.00, 0.80, 60.00)},
}
# Models whose pricing page lists no Flex tier: service_tier="flex" fails closed.
NO_FLEX = frozenset({"gpt-6.2-astra", "gpt-6.3-astra"})

_RATE_LIMIT_HEADERS = (
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
)


def price_for(model: str, service_tier: Optional[str]) -> Tuple[float, float, float]:
    """Per-1M-token (input, cached input, output) USD for ``model`` on ``service_tier``."""
    tier = "flex" if service_tier == "flex" else "default"
    try:
        return OPENAI_PRICES[model][tier]
    except KeyError:
        raise ValueError(f"No OpenAI price on record for model {model!r}") from None


def long_context_price_for(model: str, service_tier: Optional[str]) -> Optional[Tuple[float, float, float]]:
    """Per-1M-token long-context rates, or None when the model has none on record."""
    tier = "flex" if service_tier == "flex" else "default"
    return OPENAI_LONG_CONTEXT_PRICES.get(model, {}).get(tier)


def usage_cost_usd(
    usage: Optional[Mapping[str, int]],
    prices: Tuple[float, float, float],
    long_prices: Optional[Tuple[float, float, float]] = None,
) -> float:
    """Price one normalized usage dict, including cache reads and writes. With
    ``long_prices``, a request over LONG_CONTEXT_INPUT_TOKENS uses those rates."""
    if not usage:
        return 0.0
    total_in = int(usage.get("input_tokens", 0))
    if long_prices is not None and total_in > LONG_CONTEXT_INPUT_TOKENS:
        prices = long_prices
    p_in, p_cached, p_out = prices
    cached = min(int(usage.get("cached_input_tokens", 0)), total_in)
    written = min(
        int(usage.get("cache_creation_input_tokens", 0)),
        total_in - cached,
    )
    out = int(usage.get("output_tokens", 0))
    uncached = total_in - cached - written
    return (
        uncached * p_in
        + cached * p_cached
        + written * p_in * _CACHE_WRITE_MULTIPLIER
        + out * p_out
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


class OpenAISpendCapReached(RuntimeError):
    """Raised before a request once the process-wide spend cap is reached."""


class OpenAISpendCapReachedWhileRetrying(OpenAISpendCapReached):
    """Retrying stopped because the holds for lost attempts (each may be billed)
    plus one more attempt would pass the cap. Unlike the plain cap stop this is a
    transport failure: the holds stay on the ledger and the stop is not routine."""


def _as_parts(content: object) -> List[object]:
    if isinstance(content, list):
        return list(content)
    return [{"type": "text", "text": "" if content is None else str(content)}]


def _is_text(block: object) -> bool:
    return (
        isinstance(block, dict)
        and block.get("type") == "text"
        and bool(block.get("text"))
    )


def _translate_markers(content: object, enabled: bool) -> object:
    """Translate runner breakpoints and always strip runner-only metadata."""
    if not isinstance(content, list):
        return content
    out = []
    for block in content:
        if not isinstance(block, dict):
            out.append(block)
            continue
        block = dict(block)
        block.pop("text_continues", None)
        marked = block.pop("cache_breakpoint", False)
        if marked and enabled and _is_text(block):
            block["prompt_cache_breakpoint"] = dict(_BREAKPOINT)
        out.append(block)
    return out


def _mark_last_text(message: Dict[str, object]) -> None:
    parts = _as_parts(message["content"])
    if (
        parts
        and _is_text(parts[-1])
        and isinstance(parts[-1], dict)
        and "prompt_cache_breakpoint" not in parts[-1]
    ):
        parts[-1] = {**parts[-1], "prompt_cache_breakpoint": dict(_BREAKPOINT)}
        message["content"] = parts


def _to_openai_messages(
    messages: List[dict],
    image_detail: Optional[str],
    prompt_cache: bool = False,
) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for message in messages:
        role = message.get("role")
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"Unsupported message role for {_AGENT_NAME}: {role!r}")
        content = message.get("content", "")
        if role == "assistant" and isinstance(content, str):
            content = content.strip()
        if image_detail and isinstance(content, list):
            content = [
                {**block, "image_url": {**block["image_url"], "detail": image_detail}}
                if block.get("type") == "image_url" and isinstance(block.get("image_url"), dict)
                else block
                for block in content
            ]
        out.append(
            {
                "role": role,
                "content": _translate_markers(content, prompt_cache),
            }
        )
    if prompt_cache:
        system = next((message for message in out if message["role"] == "system"), None)
        if system is not None:
            _mark_last_text(system)
        assistant = next(
            (message for message in reversed(out) if message["role"] == "assistant"),
            None,
        )
        if assistant is not None:
            _mark_last_text(assistant)
        used = sum(
            1
            for message in out
            if isinstance(message["content"], list)
            for block in message["content"]
            if isinstance(block, dict) and "prompt_cache_breakpoint" in block
        )
        if used > _MAX_BREAKPOINTS:
            raise ValueError(
                f"{used} cache breakpoints; OpenAI allows {_MAX_BREAKPOINTS} writes per request"
            )
    return out


def _build_body(
    messages: List[Dict[str, object]],
    *,
    model: str,
    max_tokens: int,
    reasoning_effort: Optional[str],
    service_tier: Optional[str],
    prompt_cache: bool = False,
) -> Dict[str, object]:
    body: Dict[str, object] = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_tokens,
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if service_tier:
        body["service_tier"] = service_tier
    if prompt_cache:
        body["prompt_cache_options"] = {"mode": "explicit"}
    return body


def _usage_from_payload(raw: object) -> Optional[Dict[str, int]]:
    usage = normalize_token_usage(raw)
    if usage is None or not isinstance(raw, dict):
        return usage
    reasoning = (raw.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if reasoning is not None:
        usage["reasoning_tokens"] = int(reasoning)
    # Deliberately NOT ``cache_read_input_tokens``: normalize_token_usage folds that
    # Anthropic key back INTO input_tokens, and OpenAI's prompt_tokens already
    # includes cached tokens — reusing the name would double-count on re-normalize.
    cached = (raw.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is not None:
        usage["cached_input_tokens"] = int(cached)
    return usage


def _reply_from_completion(payload: Dict[str, object], *, max_tokens: int) -> Reply:
    choice = (payload.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = str(message.get("content") or "").strip()
    if not text and message.get("refusal"):
        logger.warning("%s: model refused: %s", _AGENT_NAME, str(message["refusal"])[:200])
    usage = _usage_from_payload(payload.get("usage"))
    stop_reason = choice.get("finish_reason")
    # The served tier and model snapshot: a flex request served at another tier
    # bills at that tier's price, so record what the response says.
    meta = {k: payload[k] for k in ("model", "service_tier") if payload.get(k) is not None}
    return Reply(
        text=text,
        usage=usage,
        thinking=None,
        stop_reason=stop_reason,
        token_truncated=detect_token_truncated(stop_reason, usage, max_tokens),
        meta=meta or None,
    )


@dataclass
class OpenAIConfig:
    model: str = DEFAULT_OPENAI_MODEL
    # Provenance only: reasoning models reject sampling params, so it is never sent.
    temperature: float = 0.0
    # Sent as max_completion_tokens (reasoning + visible output together).
    max_tokens: int = 4096
    reasoning_effort: Optional[str] = None
    service_tier: Optional[str] = None
    # "low" | "high" | "auto"; None leaves the API default.
    image_detail: Optional[str] = None
    timeout: Optional[float] = 900.0
    max_attempts: int = 5
    spend_cap_usd: Optional[float] = None
    base_url: str = _DEFAULT_BASE_URL
    enable_prompt_cache: bool = False


@dataclass
class OpenAIAgent:
    """OpenAI reasoning model via Chat Completions (`OPENAI_API_KEY`). Supports vision user turns."""

    config: OpenAIConfig = field(default_factory=OpenAIConfig)
    api_key: Optional[str] = None
    last_usage: Optional[Dict[str, int]] = field(default=None, init=False)
    last_thinking: Optional[str] = field(default=None, init=False)
    last_rate_limits: Dict[str, str] = field(default_factory=dict, init=False)
    _last_input_tokens: int = field(default=0, init=False)
    # None: the process-wide ledger (SPEND). use_private_ledger() gives this agent
    # its own, so spend_cap_usd caps one agent (one episode on a fleet worker, which
    # builds an agent per unit) instead of the whole process.
    _private_spend: Optional[_SpendLedger] = field(default=None, init=False, repr=False)
    before_retry: Optional[Callable[[], None]] = field(default=None, init=False, repr=False)

    def use_private_ledger(self) -> None:
        self._private_spend = _SpendLedger()

    @property
    def _spend(self) -> _SpendLedger:
        return self._private_spend if self._private_spend is not None else SPEND

    @property
    def spend_usd(self) -> float:
        """Spend counted against spend_cap_usd so far (0 when no cap is set)."""
        return self._spend.usd

    def __post_init__(self) -> None:
        key = (self.api_key or os.environ.get("OPENAI_API_KEY") or "").strip()
        if not key:
            raise ValueError(
                "No OpenAI API key found. Set OPENAI_API_KEY or pass api_key=... to OpenAIAgent."
            )
        self.api_key = key
        if self.config.reasoning_effort == "none":
            # Astra 400s on "none"; the whole R1 comparison is thinking-on anyway.
            raise ValueError("reasoning_effort='none' is rejected by gpt-6-astra; pick low..max.")
        if self.config.service_tier == "flex" and self.config.model in NO_FLEX:
            raise ValueError(f"{self.config.model} has no Flex tier; leave service_tier unset (Standard).")
        # Fail closed at construction: a spend cap we cannot price is no cap at all.
        self._prices = (
            price_for(self.config.model, self.config.service_tier)
            if self.config.spend_cap_usd is not None
            else None
        )
        self._long_prices = long_context_price_for(self.config.model, self.config.service_tier)

    def worst_next_call_usd(self) -> float:
        """Most the next request can cost: the estimated prompt all uncached and
        written to the cache, plus a full max_tokens of output, at long-context
        rates once the prompt can pass the threshold."""
        if self._prices is None:
            return 0.0
        est_in = int(self._last_input_tokens * 1.1) + 8000
        p_in, _p_cached, p_out = self._prices
        if self._long_prices is not None and est_in > LONG_CONTEXT_INPUT_TOKENS:
            p_in, _p_cached, p_out = self._long_prices
        return (est_in * p_in * _CACHE_WRITE_MULTIPLIER + self.config.max_tokens * p_out) / 1_000_000

    def _post(self, body: Dict[str, object], on_retry=None) -> Tuple[Dict[str, object], Dict[str, str]]:
        req = urllib.request.Request(
            f"{self.config.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        timeout = self.config.timeout or 900.0

        def _do_request():
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    headers = {
                        h: resp.headers.get(h)
                        for h in _RATE_LIMIT_HEADERS
                        if getattr(resp, "headers", None) is not None and resp.headers.get(h)
                    }
                    return json.loads(resp.read().decode()), headers
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")
                # Billing exhaustion is also a 429 but will never clear on retry.
                if exc.code == 429 and "insufficient_quota" in detail:
                    raise RuntimeError(
                        f"OpenAI API quota exhausted (HTTP 429 insufficient_quota): {detail}"
                    ) from exc
                exc.detail = detail  # type: ignore[attr-defined]
                raise

        try:
            return call_with_retry(
                _do_request, max_attempts=self.config.max_attempts, on_retry=on_retry,
                before_retry=self.before_retry,
            )
        except urllib.error.HTTPError as exc:
            detail = getattr(exc, "detail", "")
            raise RuntimeError(f"OpenAI API HTTP {exc.code}: {detail}") from exc
        except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
            if isinstance(exc, urllib.error.URLError) and not isinstance(
                exc.reason, (TimeoutError, socket.timeout)
            ):
                raise RuntimeError(f"OpenAI API request failed: {exc}") from exc
            raise RuntimeError(f"OpenAI API timed out after {timeout:.0f}s.") from exc

    def generate(self, messages: List[dict]) -> Reply:
        cap = self.config.spend_cap_usd
        reserve = self.worst_next_call_usd() if cap is not None else 0.0
        if cap is not None and self._spend.usd + reserve > cap:
            raise OpenAISpendCapReached(
                f"OpenAI spend cap ${cap:.2f} reached: running total ${self._spend.usd:.2f} plus the worst case "
                f"of the next call ${reserve:.2f} would pass it; refusing request."
            )
        retries: List[str] = []
        held, lost = [0.0], [0]

        def _on_retry(exc: BaseException, attempt: int) -> None:
            retries.append(type(exc).__name__)
            # Not streamed: a reply lost after the request was sent was probably
            # generated and billed. Hold a worst-case call for it while this call
            # is open and stop retrying once the holds plus the retry would pass
            # the cap. When the call returns each hold becomes an estimate equal
            # to the call's real cost. A failure before the request left holds nothing.
            if not lost_after_send(exc):
                return
            lost[0] += 1
            if cap is not None:
                self._spend.add(reserve)
                held[0] += reserve
                if self._spend.usd + reserve > cap:
                    raise OpenAISpendCapReachedWhileRetrying(
                        f"OpenAI spend cap ${cap:.2f} reached while retrying: ${self._spend.usd:.2f} is held "
                        f"(including {attempt} lost attempt(s) that may be billed); refusing another attempt."
                    ) from exc

        body = _build_body(
            _to_openai_messages(
                messages,
                self.config.image_detail,
                self.config.enable_prompt_cache,
            ),
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            reasoning_effort=self.config.reasoning_effort,
            service_tier=self.config.service_tier,
            prompt_cache=self.config.enable_prompt_cache,
        )
        payload, headers = self._post(body, on_retry=_on_retry)
        if headers:
            self.last_rate_limits = headers
        reply = _reply_from_completion(payload, max_tokens=self.config.max_tokens)
        meta = dict(reply.meta or {})
        if retries:
            meta["http_retries"] = retries
        if self.config.service_tier and meta.get("service_tier") not in (None, self.config.service_tier):
            logger.warning(
                "%s: requested service_tier=%s but the response says %s; spend is priced at the requested tier.",
                _AGENT_NAME, self.config.service_tier, meta.get("service_tier"),
            )
        reply.meta = meta or None
        self._last_input_tokens = int((reply.usage or {}).get("input_tokens") or 0) or self._last_input_tokens
        if held[0]:
            self._spend.add(-held[0])
        if self._prices is not None:
            usd = usage_cost_usd(reply.usage, self._prices, self._long_prices)
            self._spend.add(usd * (1 + lost[0]))
            if lost[0]:  # an estimate, not a measured amount: marked for reconciliation
                reply.meta = {**(reply.meta or {}), "lost_attempts": lost[0],
                              "estimated_lost_usd": round(usd * lost[0], 5)}
        return reply

    def __call__(self, messages: List[dict]) -> str:
        reply = self.generate(messages)
        self.last_usage = reply.usage
        self.last_thinking = reply.thinking
        return reply.text
