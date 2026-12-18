"""Bounded retry-with-backoff for the urllib-based API agents.

Transient API failures (HTTP 429/5xx, timeouts, connection errors) are retried so
a single blip does not abort an in-flight episode and discard the tokens it has
already spent. Non-retryable errors (auth, bad request) propagate immediately.
"""

from __future__ import annotations

import http.client
import random
import socket
import time
import urllib.error
from typing import Callable, Optional, TypeVar

T = TypeVar("T")

# 429 = rate limit; 500/502/503/504 = transient server-side failures;
# 529 = Anthropic "overloaded" (transient; other providers never send it);
# 520-524 = Cloudflare, in front of the OpenAI API, got no usable answer from it.
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529})

# The proxy gave up on the provider, which may have finished, and billed, the request.
# 521 and 523 are not here: the proxy never reached the provider.
_PROXY_LOST_REPLY = frozenset({520, 522, 524})


_DROPPED_CONNECTION = (http.client.HTTPException, ConnectionError)


def is_retryable_error(exc: BaseException) -> bool:
    """True for transient failures worth retrying. HTTPError is checked before
    URLError because it is a subclass."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in _RETRYABLE_STATUS
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError):
        return True
    # A connection dropped while the reply was being read is raised bare, not as a
    # URLError: RemoteDisconnected / IncompleteRead (HTTPException), ConnectionResetError.
    return isinstance(exc, _DROPPED_CONNECTION)


def may_have_billed(exc: BaseException) -> bool:
    """True when the provider may still have run, and billed, the request that
    failed: a client-side timeout, a dropped connection, or a proxy that lost the
    reply (520/522/524). Other HTTP errors (429, 5xx, 529) are answers that
    replace the completion, so they are not billed."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in _PROXY_LOST_REPLY
    return isinstance(exc, (TimeoutError, socket.timeout, urllib.error.URLError) + _DROPPED_CONNECTION)


def failed_before_send(exc: BaseException) -> bool:
    """True only when the request provably never left: the connection could not
    be opened (refused, no route, name not resolved). Nothing was generated, so
    nothing can be billed. A timeout is not in this set: urllib does not say
    whether it happened while connecting or while waiting for the reply."""
    reason = getattr(exc, "reason", None) if isinstance(exc, urllib.error.URLError) else exc
    return isinstance(reason, (ConnectionRefusedError, socket.gaierror)) or (
        isinstance(reason, OSError) and getattr(reason, "errno", None) in (101, 113)  # ENETUNREACH, EHOSTUNREACH
    )


def lost_after_send(exc: BaseException) -> bool:
    """The attempt may have been generated, and billed, without its reply arriving."""
    return may_have_billed(exc) and not failed_before_send(exc)


def retry_after_seconds(exc: BaseException) -> Optional[float]:
    """Parse a numeric ``Retry-After`` header (seconds) if present. The HTTP-date
    form is unsupported and falls back to exponential backoff."""
    headers = getattr(exc, "headers", None)
    if headers is None:
        return None
    raw = headers.get("Retry-After")
    if not raw:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _backoff_delay(
    exc: BaseException, attempt: int, base_delay: float, max_delay: float,
    rand: Callable[[], float],
) -> float:
    server = retry_after_seconds(exc)
    if server is not None:
        return min(server, max_delay)
    capped = min(max_delay, base_delay * (2 ** (attempt - 1)))
    return capped + rand() * base_delay  # full jitter on the base step


def call_with_retry(
    do_request: Callable[[], T],
    *,
    max_attempts: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
    rand: Callable[[], float] = random.random,
    on_retry: Optional[Callable[[BaseException, int], None]] = None,
    before_retry: Optional[Callable[[], None]] = None,
) -> T:
    """Call ``do_request`` with up to ``max_attempts`` tries, sleeping with
    exponential backoff (or the server's Retry-After) between retryable failures.
    Re-raises the last exception once attempts are exhausted or it is not
    retryable. ``on_retry(exc, attempt)`` runs before each retry, so callers can
    count retries and reserve spend for attempts that may have been billed.
    ``before_retry`` runs after backoff, immediately before the next send."""
    for attempt in range(1, max_attempts + 1):
        if attempt > 1 and before_retry is not None:
            before_retry()
        try:
            return do_request()
        except Exception as exc:
            if attempt >= max_attempts or not is_retryable_error(exc):
                raise
            if on_retry is not None:
                on_retry(exc, attempt)
            sleep(_backoff_delay(exc, attempt, base_delay, max_delay, rand))
    raise AssertionError("unreachable")  # pragma: no cover
