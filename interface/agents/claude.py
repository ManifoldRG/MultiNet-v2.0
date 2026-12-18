"""Claude agent (Sonnet/Opus/Fable) via the Anthropic Messages API."""

from __future__ import annotations

import json
import logging
import os
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from interface.agents.anthropic_batch import run_message_batch
from interface.agents.http_retry import call_with_retry, lost_after_send
from interface.agents.reply import Reply, detect_token_truncated
from interface.agents.runner_messages import (
    ContentPart,
    parse_runner_content,
    split_system_prompt,
)
from interface.telemetry import normalize_token_usage

logger = logging.getLogger(__name__)

DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-6"
_AGENT_NAME = "Claude agent"
_CACHE_TTLS = ("5m", "1h")

# Model families that REJECT sampling params (temperature/top_p/top_k) with an
# HTTP 400: Opus 4.7+ (incl. the Opus 5 line: "claude-opus-5" also matches
# "claude-opus-5-5"), Fable, Mythos, Sonnet 5 / 5.5 ("claude-sonnet-5") and
# Haiku 5.5 (both checked live 2026-10-21: "`temperature` is deprecated for this
# model"). Sonnet 4.6 and Opus <=4.6 still accept `temperature`, so we only drop
# it for these. Depth on the thinking families is controlled by adaptive
# thinking + `output_config.effort`, never `temperature`.
_SAMPLING_UNSUPPORTED_PREFIXES = (
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-5",
    "claude-fable",
    "claude-mythos",
    "claude-sonnet-5",
    "claude-haiku-5-5",
)


def _omits_sampling_params(model: str) -> bool:
    m = (model or "").lower()
    return any(m.startswith(prefix) for prefix in _SAMPLING_UNSUPPORTED_PREFIXES)


def _build_request_body(
    *,
    model: str,
    max_tokens: int,
    temperature: float,
    system: object,
    messages: List[Dict[str, object]],
    enable_thinking: bool = False,
    effort: Optional[str] = None,
) -> Dict[str, object]:
    """Assemble the Anthropic Messages request body.

    `temperature` is omitted for model families that reject it (see
    `_omits_sampling_params`) and whenever thinking is on, where the API accepts
    only its default of 1 (Sonnet 4.6 400s on 0.0); sending it there would 400.
    Thinking is opt-in: when enabled we send adaptive thinking, and `effort`
    (low..max) tunes depth.
    """
    body: Dict[str, object] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if not enable_thinking and not _omits_sampling_params(model):
        body["temperature"] = temperature
    if enable_thinking:
        # display="summarized" makes thinking text loggable — Opus 4.8 defaults
        # to "omitted", which would leave Reply.thinking empty for the whole paid
        # run (billing is identical either way). Per
        # docs/batch-api-lockstep-runner-design.md. Shared by the sync and batch
        # paths (both build the body here), so they can never drift.
        body["thinking"] = {"type": "adaptive", "display": "summarized"}
    if effort:
        output_config = body.setdefault("output_config", {})
        assert isinstance(output_config, dict)
        output_config["effort"] = effort
    if system:
        body["system"] = system
    return body


def _parts_to_anthropic(parts: List[ContentPart]) -> List[dict]:
    blocks: List[dict] = []
    for part in parts:
        if part.kind == "text":
            block: dict = {"type": "text", "text": part.text}
        elif part.image is not None:
            block = {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": part.image.media_type,
                    "data": part.image.data_b64,
                },
            }
        else:
            continue
        if part.cache_breakpoint:
            block[_MARKER] = True
        blocks.append(block)
    return blocks


_MARKER = "_cache_breakpoint"
_MAX_BREAKPOINTS = 4


def _anthropic_turn_content(content: object, role: str) -> object:
    if isinstance(content, str):
        return content.strip() if role == "assistant" else content
    parsed = parse_runner_content(content)
    if isinstance(parsed, str):
        return parsed.strip() if role == "assistant" else parsed
    blocks = _parts_to_anthropic(parsed)
    if not blocks:
        return ""
    if (
        len(blocks) == 1
        and blocks[0].get("type") == "text"
        and _MARKER not in blocks[0]
    ):
        text = str(blocks[0].get("text", ""))
        return text.strip() if role == "assistant" else text
    return blocks


def _to_anthropic_turns(messages: List[dict]) -> Tuple[Optional[str], List[Dict[str, object]]]:
    system, raw_turns = split_system_prompt(messages)
    turns: List[Dict[str, object]] = []
    for message in raw_turns:
        role = message.get("role")
        if role not in ("user", "assistant"):
            raise ValueError(f"Unsupported message role for {_AGENT_NAME}: {role!r}")
        turns.append(
            {
                "role": role,
                "content": _anthropic_turn_content(message.get("content", ""), role),
            }
        )
    return system, turns


def _as_block_list(content: object) -> List[dict]:
    if isinstance(content, list):
        return [dict(block) for block in content]
    return [{"type": "text", "text": "" if content is None else str(content)}]


def _cache_control(ttl: str) -> Dict[str, str]:
    if ttl not in _CACHE_TTLS:
        raise ValueError(f"cache ttl must be one of {_CACHE_TTLS}, got {ttl!r}")
    return {"type": "ephemeral", "ttl": "1h"} if ttl == "1h" else {"type": "ephemeral"}


def _is_empty_text(block: dict) -> bool:
    return block.get("type") == "text" and not block.get("text")


def _resolve_cache_markers(
    system: Optional[str],
    turns: List[Dict[str, object]],
    *,
    ttl: str,
    enabled: bool,
) -> Tuple[object, List[Dict[str, object]]]:
    """Convert private runner markers into Anthropic cache-control fields."""
    cc = _cache_control(ttl)
    used = 0
    system_out: object = system
    if system and enabled:
        system_out = [{"type": "text", "text": system, "cache_control": dict(cc)}]
        used += 1

    out: List[Dict[str, object]] = []
    for turn in turns:
        content = turn["content"]
        if not isinstance(content, list):
            out.append(turn)
            continue
        blocks = []
        for block in content:
            block = dict(block)
            marked = block.pop(_MARKER, False)
            if marked and enabled and not _is_empty_text(block):
                block["cache_control"] = dict(cc)
                used += 1
            blocks.append(block)
        out.append({**turn, "content": blocks})

    if enabled:
        for i in range(len(out) - 1, -1, -1):
            if out[i]["role"] == "assistant":
                blocks = _as_block_list(out[i]["content"])
                if (
                    blocks
                    and not _is_empty_text(blocks[-1])
                    and "cache_control" not in blocks[-1]
                ):
                    blocks[-1] = {**blocks[-1], "cache_control": dict(cc)}
                    out[i] = {**out[i], "content": blocks}
                    used += 1
                break
    if used > _MAX_BREAKPOINTS:
        raise ValueError(
            f"{used} cache breakpoints requested; Anthropic allows {_MAX_BREAKPOINTS}"
        )
    return system_out, out


def _parse_response(
    payload: Dict[str, object],
) -> Tuple[str, Optional[Dict[str, int]], Optional[str]]:
    """Split an Anthropic Messages response into (final text, usage, thinking).

    The visible answer is the concatenation of `text` blocks; the model's
    reasoning lives in separate `thinking` blocks which the pipeline otherwise
    discards (only ~a handful of the reported output tokens are the FINAL_OUTPUT).
    We keep the thinking so the episode log can show *why* the model chose an
    action.
    """
    parts: List[str] = []
    thinking_parts: List[str] = []
    for block in payload.get("content", []) or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            parts.append(str(block.get("text", "")))
        elif block.get("type") == "thinking":
            thinking_parts.append(str(block.get("thinking", "")))
    thinking = "\n".join(t for t in thinking_parts if t).strip() or None
    return "".join(parts).strip(), _usage_from_payload(payload.get("usage")), thinking


def _usage_from_payload(raw: object) -> Optional[Dict[str, int]]:
    """Normalized usage plus the billed thinking-token count.

    `usage.output_tokens_details.thinking_tokens` is the raw reasoning size
    (billed inside `output_tokens`), reported even when the thinking text comes
    back empty. Surfaced as ``reasoning_tokens``, the key the OpenAI agent uses,
    so cross-provider analysis reads one field.
    """
    usage = normalize_token_usage(raw)
    if usage is None or not isinstance(raw, dict):
        return usage
    thinking_tokens = (raw.get("output_tokens_details") or {}).get("thinking_tokens")
    if thinking_tokens is not None:
        usage["reasoning_tokens"] = int(thinking_tokens)
    return usage


def _post_messages(
    api_key: str,
    *,
    model: str,
    max_tokens: int,
    temperature: float,
    system: object,
    messages: List[Dict[str, object]],
    timeout: Optional[float],
    max_attempts: int = 5,
    enable_thinking: bool = False,
    effort: Optional[str] = None,
    on_retry=None,
    before_retry=None,
) -> Reply:
    body = _build_request_body(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system,
        messages=messages,
        enable_thinking=enable_thinking,
        effort=effort,
    )

    raw = json.dumps(body).encode("utf-8")
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("Anthropic request: model=%s json_bytes=%d", model, len(raw))

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=raw,
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    effective_timeout = timeout or 180.0
    t0 = time.perf_counter()

    def _do_request():
        with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
            return json.loads(resp.read().decode())

    retries: List[str] = []

    def _retried(exc: BaseException, attempt: int) -> None:
        retries.append(type(exc).__name__)
        if on_retry is not None:
            on_retry(exc, attempt)

    try:
        payload = call_with_retry(
            _do_request, max_attempts=max_attempts, on_retry=_retried,
            before_retry=before_retry,
        )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise RuntimeError(f"Anthropic API HTTP {exc.code}: {detail}") from exc
    except (TimeoutError, socket.timeout, urllib.error.URLError) as exc:
        if isinstance(exc, urllib.error.URLError) and not isinstance(
            exc.reason, (TimeoutError, socket.timeout)
        ):
            raise RuntimeError(f"Anthropic API request failed: {exc}") from exc
        raise RuntimeError(
            f"Anthropic API timed out after {effective_timeout:.0f}s "
            f"(vision payloads can be slow; pass a larger timeout via ClaudeAnthropicConfig)."
        ) from exc

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "Anthropic Messages API: model=%s elapsed=%.2fs",
            model,
            time.perf_counter() - t0,
        )

    text, usage, thinking = _parse_response(payload)
    stop_reason = payload.get("stop_reason")
    return Reply(
        text=text,
        usage=usage,
        thinking=thinking,
        stop_reason=stop_reason,
        token_truncated=detect_token_truncated(stop_reason, usage, max_tokens),
        meta=_response_meta(payload, retries),
    )


def _response_meta(payload: Dict[str, object], retries: List[str]) -> Optional[Dict[str, object]]:
    """Billing facts the token counts do not carry: the served model, service
    tier and inference geography (US-only inference bills 1.1x), plus the HTTP
    retries behind this reply (a retried timeout may have been billed too)."""
    raw = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    meta: Dict[str, object] = {}
    for key, value in (
        ("model", payload.get("model")),
        ("service_tier", raw.get("service_tier")),
        ("inference_geo", raw.get("inference_geo")),
    ):
        if value is not None:
            meta[key] = value
    if retries:
        meta["http_retries"] = list(retries)
    return meta or None


# Standard-API USD per 1M tokens: (input, cache read, output). Cache writes are
# billed at input x1.25 (5m TTL) or x2 (1h TTL). Used only for spend_cap_usd.
CLAUDE_PRICES: Dict[str, Tuple[float, float, float]] = {
    "claude-opus-5-5": (4.00, 0.20, 20.00),
    "claude-fable-5-2": (8.00, 0.20, 40.00),
}


def claude_usage_usd(model: str, usage: Optional[Dict[str, int]]) -> float:
    """Standard-API cost of one normalized usage dict (input_tokens = whole prompt)."""
    if not usage:
        return 0.0
    p_in, p_read, p_out = CLAUDE_PRICES[model]
    total_in = int(usage.get("input_tokens") or 0)
    read = int(usage.get("cache_read_input_tokens") or 0)
    w5 = int(usage.get("cache_creation_5m_input_tokens") or 0)
    w1 = int(usage.get("cache_creation_1h_input_tokens") or 0)
    if w5 + w1 == 0:
        w5 = int(usage.get("cache_creation_input_tokens") or 0)
    uncached = max(0, total_in - read - w5 - w1)
    return (uncached * p_in + read * p_read + w5 * p_in * 1.25 + w1 * p_in * 2.0
            + int(usage.get("output_tokens") or 0) * p_out) / 1_000_000


def claude_worst_call_usd(model: str, input_tokens: int, max_tokens: int, write_multiplier: float = 1.25) -> float:
    """Most one request can cost: every input token written to the cache (or,
    with caching off, billed uncached) plus a full ``max_tokens`` of output."""
    p_in, _p_read, p_out = CLAUDE_PRICES[model]
    return (input_tokens * p_in * max(1.0, write_multiplier) + max_tokens * p_out) / 1_000_000


def next_input_estimate(last_input_tokens: int) -> int:
    """Upper estimate of the next prompt from the last one: the prompt grows by
    one observation per step, so 10% plus 8k tokens covers a new frame."""
    return int(last_input_tokens * 1.1) + 8000


class _ClaudeSpend:
    """Process-wide running total of Claude spend (all agents in the process)."""

    def __init__(self) -> None:
        import threading

        self._lock = threading.Lock()
        self.usd = 0.0

    def add(self, usd: float) -> float:
        with self._lock:
            self.usd += usd
            return self.usd

    def reset(self) -> None:
        with self._lock:
            self.usd = 0.0


CLAUDE_SPEND = _ClaudeSpend()


class ClaudeSpendCapReached(RuntimeError):
    """Raised before a request once the process-wide Claude spend cap is reached."""


class ClaudeSpendCapReachedWhileRetrying(ClaudeSpendCapReached):
    """Retrying stopped because the holds for lost attempts (each may be billed)
    plus one more attempt would pass the cap. Unlike the plain cap stop this is a
    transport failure: the holds stay on the ledger and the stop is not routine."""


@dataclass
class ClaudeAnthropicConfig:
    model: str = DEFAULT_CLAUDE_MODEL
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout: Optional[float] = 180.0
    max_attempts: int = 5
    enable_prompt_cache: bool = True
    enable_thinking: bool = False
    effort: Optional[str] = None
    cache_ttl: str = "5m"
    batch_cache_ttl: str = "1h"
    # Message Batches API polling knobs (used only by generate_batch).
    batch_poll_interval_s: float = 30.0
    batch_deadline_s: float = 7200.0
    batch_cancel_grace_s: float = 300.0
    # Optional hard cap on this process's Claude spend (standard-API prices).
    # Checked before every sync request against spend so far plus the worst
    # case of the next request (claude_worst_call_usd), so the cap is never
    # passed. A retry after a timeout or dropped connection also reserves one
    # worst-case call, since the provider may have billed the lost attempt.
    spend_cap_usd: Optional[float] = None
    # In-flight monitoring (smoke runs): append one JSON line per call to this
    # file (spend, tokens, latency, retries) as each call returns; default from
    # $MULTINET_SPEND_LOG. While the pause file exists (default from
    # $MULTINET_PAUSE_FILE) the agent waits before its next call, so an episode
    # can be paused without losing its state.
    spend_log_path: Optional[str] = None
    pause_file: Optional[str] = None


@dataclass
class ClaudeAnthropicAgent:
    """Claude via Anthropic Messages API (`ANTHROPIC_API_KEY`). Supports vision user turns."""

    config: ClaudeAnthropicConfig = field(default_factory=ClaudeAnthropicConfig)
    api_key: Optional[str] = None
    last_usage: Optional[Dict[str, int]] = field(default=None, init=False)
    last_thinking: Optional[str] = field(default=None, init=False)
    _batch_rounds: int = field(default=0, init=False)
    _last_input_tokens: int = field(default=0, init=False)
    _calls: int = field(default=0, init=False)
    _own_usd: float = field(default=0.0, init=False)
    # None: the process-wide ledger (CLAUDE_SPEND). use_private_ledger() gives this
    # agent its own, so spend_cap_usd caps one agent (one episode on a fleet worker,
    # which builds an agent per unit) instead of the whole process.
    _private_spend: Optional[_ClaudeSpend] = field(default=None, init=False, repr=False)
    before_retry: Optional[Callable[[], None]] = field(default=None, init=False, repr=False)

    def use_private_ledger(self) -> None:
        self._private_spend = _ClaudeSpend()

    @property
    def _spend(self) -> _ClaudeSpend:
        return self._private_spend if self._private_spend is not None else CLAUDE_SPEND

    @property
    def spend_usd(self) -> float:
        """Spend counted against spend_cap_usd so far (0 when no cap is set)."""
        return self._spend.usd

    def __post_init__(self) -> None:
        self.config.spend_log_path = self.config.spend_log_path or os.environ.get("MULTINET_SPEND_LOG") or None
        self.config.pause_file = self.config.pause_file or os.environ.get("MULTINET_PAUSE_FILE") or None
        _cache_control(self.config.cache_ttl)
        _cache_control(self.config.batch_cache_ttl)
        # Only the 5m TTL is worth a construction-time warning: the fix is to switch
        # to 1h. The default 1h TTL sits under the default 2h deadline, but the
        # deadline is a cap, not a round length; generate_batch warns when a round
        # actually reads nothing back.
        batch_cache_ttl_s = 300 if self.config.batch_cache_ttl == "5m" else 3600
        if (
            self.config.enable_prompt_cache
            and self.config.batch_cache_ttl == "5m"
            and self.config.batch_deadline_s > batch_cache_ttl_s
        ):
            logger.warning(
                "Claude batch deadline %.0fs exceeds the %s prompt-cache TTL (%ds). "
                "Cache lifetime is measured from the start of the request that writes it, "
                "so a batch round longer than the TTL pays the write premium without reads "
                "(1h write 2.00x, 5m write 1.25x, versus 1.00x uncached).",
                self.config.batch_deadline_s,
                self.config.batch_cache_ttl,
                batch_cache_ttl_s,
            )
        if self.config.spend_cap_usd is not None and self.config.model not in CLAUDE_PRICES:
            # Fail closed: a cap we cannot price is no cap at all.
            raise ValueError(f"spend_cap_usd set but no price for {self.config.model!r}")
        key = (self.api_key or os.environ.get("ANTHROPIC_API_KEY") or "").strip()
        if not key:
            raise ValueError(
                "No Anthropic API key found. Set ANTHROPIC_API_KEY or pass api_key=... "
                "to ClaudeAnthropicAgent."
            )
        self.api_key = key

    def worst_next_call_usd(self) -> float:
        write = 1.0
        if self.config.enable_prompt_cache:
            write = 2.0 if self.config.cache_ttl == "1h" else 1.25
        return claude_worst_call_usd(
            self.config.model, next_input_estimate(self._last_input_tokens), self.config.max_tokens, write
        )

    def _wait_while_paused(self, poll_s: float = 30.0) -> None:
        pause = self.config.pause_file
        if not pause or not os.path.exists(pause):
            return
        logger.warning("Claude agent paused by %s; waiting before the next call", pause)
        while os.path.exists(pause):
            time.sleep(poll_s)
        logger.warning("Claude agent resumed (%s removed)", pause)

    def _log_call(self, usage: Dict[str, int], usd: float, reserved: float, latency: float, reply: Reply,
                  lost_attempts: int = 0, estimated_lost_usd: float = 0.0) -> None:
        path = self.config.spend_log_path
        if not path:
            return
        row = {"t": round(time.time(), 1), "call": self._calls, "usd": round(usd, 5),
               "own_usd": round(self._own_usd, 4), "ledger_usd": round(self._spend.usd, 4),
               "reserved_for_retries_usd": round(reserved, 4),
               # usd is this call's measured cost; estimated_lost_usd is what the lost attempts
               # are charged at (lost_attempts x usd) and is NOT a measured amount.
               "lost_attempts": lost_attempts, "estimated_lost_usd": round(estimated_lost_usd, 5),
               "input_tokens": usage.get("input_tokens"),
               "cache_read": usage.get("cache_read_input_tokens"), "cache_write": usage.get("cache_creation_input_tokens"),
               "output_tokens": usage.get("output_tokens"), "latency_s": round(latency, 1),
               "http_retries": (reply.meta or {}).get("http_retries", []), "stop_reason": reply.stop_reason}
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def generate(self, messages: List[dict]) -> Reply:
        self._wait_while_paused()
        cap = self.config.spend_cap_usd
        reserve = self.worst_next_call_usd() if cap is not None else 0.0
        if cap is not None and self._spend.usd + reserve > cap:
            raise ClaudeSpendCapReached(
                f"Claude spend cap ${cap:.2f} reached: running total ${self._spend.usd:.2f} plus the "
                f"worst case of the next call ${reserve:.2f} would pass it; refusing request."
            )

        reserved, lost = [0.0], [0]

        def _on_retry(exc: BaseException, attempt: int) -> None:
            # The request is not streamed, so a reply lost after it was sent was
            # probably generated and billed. Hold a worst-case call for it while
            # this call is open, and stop retrying once the holds plus the retry
            # itself would pass the cap. When the call returns, each hold becomes
            # an estimate equal to the call's real cost (the same request); if it
            # never returns, the holds stay. A failure before the request left
            # (connection refused, no route, DNS) holds and costs nothing.
            if not lost_after_send(exc):
                return
            lost[0] += 1
            if cap is not None:
                self._spend.add(reserve)
                reserved[0] += reserve
                if self._spend.usd + reserve > cap:
                    raise ClaudeSpendCapReachedWhileRetrying(
                        f"Claude spend cap ${cap:.2f} reached while retrying: ${self._spend.usd:.2f} is held "
                        f"(including {attempt} lost attempt(s) that may be billed); refusing another attempt."
                    ) from exc

        t0 = time.time()
        system, turns = self._prepared(messages, ttl=self.config.cache_ttl)
        reply = _post_messages(
            self.api_key,
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            system=system,
            messages=turns,
            timeout=self.config.timeout,
            max_attempts=self.config.max_attempts,
            enable_thinking=self.config.enable_thinking,
            effort=self.config.effort,
            on_retry=_on_retry,
            before_retry=self.before_retry,
        )
        usage = getattr(reply, "usage", None) or {}
        self._last_input_tokens = int(usage.get("input_tokens") or 0) or self._last_input_tokens
        usd = claude_usage_usd(self.config.model, usage) if self.config.model in CLAUDE_PRICES else 0.0
        self._calls += 1
        estimated = usd * lost[0]
        self._own_usd += usd + estimated
        if cap is not None:
            self._spend.add(usd + estimated - reserved[0])
        if lost[0]:
            # Not on the invoice as such: an estimate, marked so the ledger can be reconciled.
            reply.meta = {**(reply.meta or {}), "lost_attempts": lost[0], "estimated_lost_usd": round(estimated, 5)}
        self._log_call(usage, usd, reserved[0], time.time() - t0, reply, lost[0], estimated)
        return reply

    def _prepared(
        self, messages: List[dict], *, ttl: str
    ) -> Tuple[object, List[Dict[str, object]]]:
        system, turns = _to_anthropic_turns(messages)
        return _resolve_cache_markers(
            system,
            turns,
            ttl=ttl,
            enabled=self.config.enable_prompt_cache,
        )

    def _params_for(self, messages: List[dict]) -> Dict[str, object]:
        """Build the batch request body with the batch cache TTL.

        Request fields are shared with `generate`; only the configured cache TTL
        differs for the longer-lived batch workload.
        """
        system, turns = self._prepared(messages, ttl=self.config.batch_cache_ttl)
        return _build_request_body(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            system=system,
            messages=turns,
            enable_thinking=self.config.enable_thinking,
            effort=self.config.effort,
        )

    def _reply_from_result(self, result: Optional[dict]) -> Reply:
        """Turn one batch `result` object into a Reply.

        Absent ids (missing after a deadline cancel) map to ``batch_expired``;
        non-succeeded results (errored/canceled/expired) become empty stubs with
        ``batch_<type>``. Succeeded messages parse exactly like the sync path.
        """
        if result is None:
            return Reply(text="", stop_reason="batch_expired")
        result_type = result.get("type")
        if result_type != "succeeded":
            return Reply(text="", stop_reason=f"batch_{result_type}")
        message = result.get("message", {})
        text, usage, thinking = _parse_response(message)
        stop_reason = message.get("stop_reason")
        return Reply(
            text=text,
            usage=usage,
            thinking=thinking,
            stop_reason=stop_reason,
            token_truncated=detect_token_truncated(stop_reason, usage, self.config.max_tokens),
        )

    def generate_batch(self, batch: List[List[dict]]) -> List[Reply]:
        """Run every message list through the Message Batches API, in input order.

        Does not touch ``last_usage``/``last_thinking`` — batch calls carry their
        result in the returned ``Reply`` so N calls can be in flight at once.
        """
        requests = [
            {"custom_id": f"i{i}", "params": self._params_for(messages)}
            for i, messages in enumerate(batch)
        ]
        results = run_message_batch(
            requests,
            api_key=self.api_key,
            poll_interval_s=self.config.batch_poll_interval_s,
            deadline_s=self.config.batch_deadline_s,
            cancel_grace_s=self.config.batch_cancel_grace_s,
        )
        replies = [
            self._reply_from_result(results.get(f"i{i}")) for i in range(len(batch))
        ]
        cache_reads = sum(
            (reply.usage or {}).get("cache_read_input_tokens", 0) or 0
            for reply in replies
        )
        cache_writes = sum(
            (reply.usage or {}).get("cache_creation_input_tokens", 0) or 0
            for reply in replies
        )
        self._batch_rounds += 1
        logger.info(
            "Claude batch round %d cache usage: reads=%d writes=%d",
            self._batch_rounds,
            cache_reads,
            cache_writes,
        )
        if (
            self.config.enable_prompt_cache
            and self._batch_rounds > 1
            and cache_writes > 0
            and cache_reads == 0
        ):
            logger.warning(
                "Claude batch round %d wrote prompt cache but read none; cache may be "
                "expiring before the next round (batch_cache_ttl=%s, batch_deadline_s=%s).",
                self._batch_rounds,
                self.config.batch_cache_ttl,
                self.config.batch_deadline_s,
            )
        return replies

    def __call__(self, messages: List[dict]) -> str:
        reply = self.generate(messages)
        self.last_usage = reply.usage
        self.last_thinking = reply.thinking
        return reply.text
