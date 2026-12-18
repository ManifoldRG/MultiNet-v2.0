"""A worker must still have permission when a provider retry is ready to send."""
from urllib.error import HTTPError

import pytest

from scripts import distributed_run_pipeline as dist
from tests.test_frontier_smoke_support import _agent_over_fake_urlopen


@pytest.mark.parametrize("provider", ["claude", "openai"])
@pytest.mark.parametrize("decision", ["paused", "unreachable", "revoked"])
def test_recheck_before_retry(monkeypatch, provider, decision):
    rate_limited = HTTPError("https://example.invalid", 429, "try again", {}, None)
    agent, _, sent = _agent_over_fake_urlopen(monkeypatch, provider, [rate_limited])
    checks = []

    class Client:
        def heartbeat(self, *args, **kwargs):
            checks.append((len(sent), kwargs["attempt"]))
            if len(checks) == 2:
                if decision == "unreachable":
                    raise ConnectionError("coordinator unavailable")
                return {"paused": decision == "paused", "stop": decision == "revoked"}
            return {"ok": True}

    waits = []
    gate = dist.BudgetGate(Client(), "worker", "unit", attempt="original", sleep=waits.append)
    wrapped = dist._BudgetedAgent(agent, gate)
    messages = [{"role": "user", "content": "hi"}]
    if decision == "revoked":
        with pytest.raises(dist.BudgetStopped):
            wrapped.generate(messages)
        assert len(sent) == 1 and not waits
        assert checks == [(0, "original"), (1, "original")]
    else:
        wrapped.generate(messages)
        assert len(sent) == 2 and len(waits) == 1
        assert checks == [(0, "original"), (1, "original"), (1, "original")]
    assert agent.before_retry is None
