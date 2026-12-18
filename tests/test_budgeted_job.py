"""Budgeted distributed jobs: the money rules of the R3 full run, driven through the
real coordinator store and worker loop with the real Claude/OpenAI agents over a
faked transport (no network, no key).

Covered: a per-episode cap at worker concurrency above 1, the run total across two
workers, a lost coordinator (workers stop spending), PAUSE, a died / stale / capped
unit never handed out again without a requeue, finished units never re-run, and
prepare-time refusal of a bad model entry or a missing static score.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from interface.agents import claude as claude_mod
from interface.agents import openai_agent as oa
from interface.agents.reply import Reply
from scorer import load_scorer_config
from scripts import distributed_run_pipeline as dist
from scripts import run_pipeline as pipeline

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "gridworld" / "fixtures" / "manifest.json"
TASKS = ["validation_10_v01_empty_room", "validation_10_v02_winding_corridor"]
DMAX = 100000.0


class Transport:
    """Both providers' HTTP calls: a fixed price per call, a count, and a hook that
    runs after each call (a test flips PAUSE or cuts the coordinator there)."""

    def __init__(self, usd: dict[str, float]):
        self.usd = usd
        self.calls: list[str] = []
        self.after_call = None
        self._lock = threading.Lock()

    def _hit(self, provider: str) -> int:
        with self._lock:
            self.calls.append(provider)
            n = len(self.calls)
        if self.after_call is not None:
            self.after_call(n)
        return int(self.usd[provider] / 40 * 1_000_000)  # both models: $40 per million output tokens

    def claude(self, *args, on_retry=None, **kwargs):
        return Reply(text="FINAL_OUTPUT: TURN_LEFT", usage={"input_tokens": 0, "output_tokens": self._hit("claude")},
                     stop_reason="end_turn")

    def openai(self, agent, body, on_retry=None):
        out = self._hit("openai")
        return {"model": "gpt-6.2-astra", "choices": [{"message": {"content": "FINAL_OUTPUT: TURN_LEFT"},
                                                        "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": out}}, {}


@pytest.fixture
def transport(monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("network call in a budget test")

    t = Transport({"claude": 1.0, "openai": 1.0})
    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    monkeypatch.setattr(claude_mod, "_post_messages", t.claude)
    monkeypatch.setattr(oa.OpenAIAgent, "_post", lambda agent, body, on_retry=None: t.openai(agent, body, on_retry))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    claude_mod.CLAUDE_SPEND.reset()
    oa.SPEND.reset()
    return t


@pytest.fixture(scope="module")
def scored(tmp_path_factory) -> Path:
    """Static scores of the two test mazes, computed once."""
    root = tmp_path_factory.mktemp("prescored")
    rows = [r for r in pipeline.load_manifest(MANIFEST) if r["task_id"] in TASKS]
    pipeline.score_tasks(rows, MANIFEST, root, load_scorer_config())
    return root


# One call costs $1 (Transport) and reserves $1.08 (8k prompt tokens written at
# 1.25x plus 25k output tokens), so a $3.50 cap ends an episode after 3 calls.
def fable(**over) -> dict:
    return {"provider": "claude", "model": "claude-fable-5-2", "max_tokens": 25000, "spend_cap_usd": 3.5,
            "spend_cap_scope": "episode", "group": "fable", "worker_concurrency": 2, "max_in_flight": 2,
            "tasks": list(TASKS), **over}


def astra(**over) -> dict:
    return {"provider": "openai", "model": "gpt-6.2-astra", "max_tokens": 25000, "reasoning_effort": "xhigh",
            "spend_cap_usd": 3.5, "spend_cap_scope": "episode", "group": "astra", "worker_concurrency": 2,
            "max_in_flight": 2, "tasks": list(TASKS), **over}


def prepare(tmp_path: Path, scored: Path, models: dict, total_cap, *, root: str = "coord", name: str = "rc.json", **kw):
    rc = tmp_path / name
    rc.write_text(json.dumps({"models": models}), encoding="utf-8")
    coord = tmp_path / root
    if scored is not None and not (coord / "tasks").exists():
        shutil.copytree(scored / "tasks", coord / "tasks")
    kw.setdefault("require_prescored", True)
    plan = dist.prepare_job(run_config_path=rc, manifest_path=MANIFEST, seeds=[0], conditions=None,
                            artifacts_root=coord, run_set_id="r", difficulty_max_static_score=DMAX,
                            total_cap_usd=total_cap, check_agents=True, **kw)
    return dist.CoordinatorStore(coord), plan


def work(store, tmp_path: Path, name: str, group: str, concurrency: int = 1, client=None) -> None:
    dist.run_worker_loop(
        coordinator_url="unused", artifacts_root=tmp_path / name, worker_state_path=tmp_path / name / "state.json",
        capabilities={"model_group": group, "worker_concurrency": concurrency},
        heartbeat_interval_seconds=0.05, poll_interval_seconds=0.01, concurrency=concurrency, drain=True,
        client=client or store, budget_poll_seconds=0.01,
    )


def tok(unit: dict) -> str:
    """The attempt token the coordinator handed out with a unit."""
    return unit["budget"]["attempt"]


def units(store) -> list[dict]:
    return store.budget_report()["units"]


def spend_rows(store) -> list[dict]:
    path = store.artifacts_root / "distributed" / dist.SPEND_LOG_FILENAME
    return [json.loads(line) for line in path.read_text().splitlines()]


# --------------------------------------------------------------------------- #
# (a) per-episode cap at worker concurrency > 1
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("model,group", [(fable, "fable"), (astra, "astra")])
def test_each_episode_has_its_own_cap_at_concurrency_2(tmp_path, scored, transport, model, group):
    store, plan = prepare(tmp_path, scored, {group: model()}, total_cap=100)
    work(store, tmp_path, "w", group, concurrency=2)
    rows = units(store)
    assert len(rows) == 2 and len(transport.calls) == 6
    for row in rows:
        # Each of the two parallel episodes got 3 calls of its own $3.50; one ledger
        # for the process would have stopped both after 3 calls between them.
        assert (row["status"], row["outcome"], row["spend_usd"]) == ("verified", "cap_hit", 3.0), row
        assert "SpendCapReached" in row["end_reason"]
    assert store.status()["budget"]["committed_usd"] == 6.0
    assert claude_mod.CLAUDE_SPEND.usd == 0 and oa.SPEND.usd == 0  # the process-wide ledgers were not used
    # The per-call log travelled with each episode.
    for unit in plan["units"]:
        calls = [json.loads(l) for l in (store.artifacts_root / unit["run_dir"] / "spend.jsonl").read_text().splitlines()]
        assert [c["call"] for c in calls] == [1, 2, 3] and calls[-1]["spend_usd"] == 3.0


def test_process_scope_is_unchanged_one_ledger_for_the_worker(tmp_path, scored, transport):
    """Without spend_cap_scope the cap stays what it was: one total per worker process."""
    rc = tmp_path / "rc.json"
    rc.write_text(json.dumps({"models": {"fable": {k: v for k, v in fable().items() if k != "spend_cap_scope"}}}))
    shutil.copytree(scored / "tasks", tmp_path / "coord" / "tasks")
    dist.prepare_job(run_config_path=rc, manifest_path=MANIFEST, seeds=[0], conditions=None,
                     artifacts_root=tmp_path / "coord", run_set_id="r", difficulty_max_static_score=DMAX)
    work(dist.CoordinatorStore(tmp_path / "coord"), tmp_path, "w", "fable", concurrency=1)
    assert len(transport.calls) == 3 and claude_mod.CLAUDE_SPEND.usd == 3.0


# --------------------------------------------------------------------------- #
# (b) the run total, across workers
# --------------------------------------------------------------------------- #
def test_total_cap_holds_across_two_workers(tmp_path, scored, transport):
    # 4 episodes capped at $3.50 each under a $7 total: two may be in flight (2 x 3.50),
    # each ends at $3.00, and the $1.00 left cannot cover a third episode's cap.
    store, plan = prepare(tmp_path, scored, {"fable": fable(), "astra": astra()}, total_cap=7.0)
    threads = [threading.Thread(target=work, args=(store, tmp_path, f"w{i}", group, 2))
               for i, group in enumerate(["fable", "astra"])]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    rows = units(store)
    assert sorted(r["status"] for r in rows) == ["pending", "pending", "verified", "verified"]
    assert len(transport.calls) == 6
    budget = store.status()["budget"]
    assert budget["reported_spend_usd"] == 6.0 and budget["committed_usd"] == 6.0
    assert all(row["committed_usd"] <= 7.0 for row in spend_rows(store))  # never passed, at any moment
    # Either worker can claim both initial slots. Probe a group with work left.
    pending = {row["unit_id"] for row in rows if row["status"] == "pending"}
    group = next(unit["model_group"] for unit in plan["units"] if unit["unit_id"] in pending)
    caps = {"model_group": group, "worker_concurrency": 1}
    held = store.assign("late", caps)
    assert held["unit"] is None and "total cap" in held["hold"]
    # The operator raises the total: the next episode fits and is handed out.
    store.set_total_cap(10.0)
    assert store.assign("late", caps)["unit"] is not None


def test_budgeted_prepare_needs_a_per_episode_cap_on_every_model(tmp_path, scored, transport):
    for bad, why in [({"spend_cap_scope": "process"}, "spend_cap_scope 'episode'"), ({"spend_cap_usd": None}, "positive spend_cap_usd"),
                     ({"spend_cap_usd": 50}, "above the\n total cap".replace("\n", ""))]:
        with pytest.raises(ValueError, match=why):
            prepare(tmp_path, scored, {"fable": fable(**bad)}, total_cap=10)
    assert not dist.state_path(tmp_path / "coord").exists()


# --------------------------------------------------------------------------- #
# lost coordinator: workers stop spending
# --------------------------------------------------------------------------- #
class FlakyCoordinator:
    """The store behind a link that can be cut (the HTTP client's call shapes)."""

    def __init__(self, store):
        self.store, self.down = store, False

    def upload(self, worker_id, unit_id, archive_path, spend_usd=None, attempt=None):
        if self.down:
            raise ConnectionError("coordinator unreachable")
        return self.store.upload(worker_id, unit_id, Path(archive_path).read_bytes(), spend_usd, attempt)

    def __getattr__(self, name):
        target = getattr(self.store, name)

        def call(*args, **kwargs):
            if self.down:
                raise ConnectionError("coordinator unreachable")
            return target(*args, **kwargs)

        return call


def test_a_lost_coordinator_stops_spending_until_it_is_back(tmp_path, scored, transport):
    store, _ = prepare(tmp_path, scored, {"fable": fable(tasks=TASKS[:1])}, total_cap=100)
    link = FlakyCoordinator(store)
    transport.after_call = lambda n: setattr(link, "down", True) if n == 1 else None
    worker = threading.Thread(target=work, args=(store, tmp_path, "w", "fable", 1, link))
    worker.start()
    time.sleep(0.5)  # dozens of budget polls and heartbeats, all failing
    assert len(transport.calls) == 1 and worker.is_alive()  # holding: not one more paid call
    link.down = False
    worker.join(timeout=30)
    assert len(transport.calls) == 3  # carried on to its own cap once budget was confirmed again
    assert units(store)[0]["status"] == "verified" and units(store)[0]["spend_usd"] == 3.0


def test_a_unit_that_went_stale_during_an_outage_is_taken_back_by_its_worker(tmp_path, scored, transport):
    store, _ = prepare(tmp_path, scored, {"fable": fable()}, total_cap=100)
    store.stale_after_seconds = 0.0
    wid = store.register({"worker_id": "w1", "capabilities": {"model_group": "fable"}})["worker_id"]
    unit = store.assign(wid, {"model_group": "fable"})["unit"]
    time.sleep(0.01)
    other = store.assign("w2", {"model_group": "fable"})  # marks w1's unit stale
    assert other["unit"] is None and other["hold"].startswith("halted")  # and nothing else starts
    state = store.load_state()["units"][unit["unit_id"]]
    assert state["status"] == "stale"
    store.set_paused(False)  # the operator looked and resumed
    second = store.assign("w2", {"model_group": "fable"})["unit"]
    assert second["unit_id"] != unit["unit_id"]  # never the stale one
    assert store.heartbeat("w2", unit["unit_id"], None, spend_usd=0.0, attempt=tok(unit))["stop"] is True  # not w2's to run
    assert store.heartbeat(wid, unit["unit_id"], None, spend_usd=2.0)["stop"] is True  # no attempt token
    answer = store.heartbeat(wid, unit["unit_id"], None, spend_usd=2.0, reserve_usd=1.08, attempt=tok(unit))
    assert "stop" not in answer and store.load_state()["units"][unit["unit_id"]]["status"] == "running"


def test_a_stale_unit_holds_its_full_cap_so_a_reclaim_cannot_pass_the_total(tmp_path, scored, transport):
    """Stale was charged at its last report; after a resume another unit fitted under
    the total, then the first worker took its unit back: 7.0 committed under a 6.0 total."""
    store, _ = prepare(tmp_path, scored, {"fable": fable()}, total_cap=6.0)  # caps 3.5 each: one fits
    caps = {"model_group": "fable", "worker_concurrency": 2}
    for w in ("w1", "w2"):
        store.register({"worker_id": w, "capabilities": caps})
    first = store.assign("w1", caps)["unit"]
    store.heartbeat("w1", first["unit_id"], None, spend_usd=1.0, reserve_usd=1.08, attempt=tok(first))
    store.stale_after_seconds = 0.0
    time.sleep(0.01)
    assert store.assign("w2", caps)["hold"].startswith("halted")  # w1 cut off: its unit goes stale
    store.stale_after_seconds = 300.0
    assert store.budget_report()["budget"]["committed_usd"] == 3.5
    store.set_paused(False)  # the operator resumes
    assert store.assign("w2", caps)["hold"].startswith("total cap")  # the second unit still does not fit
    store.heartbeat("w1", first["unit_id"], None, spend_usd=1.0, reserve_usd=1.08, attempt=tok(first))  # w1 is back
    budget = store.budget_report()["budget"]
    assert budget["committed_usd"] <= budget["total_cap_usd"] == 6.0


# --------------------------------------------------------------------------- #
# (c) PAUSE and the live spend log
# --------------------------------------------------------------------------- #
def test_pause_holds_in_flight_calls_and_assignment(tmp_path, scored, transport):
    store, _ = prepare(tmp_path, scored, {"fable": fable(tasks=TASKS[:1])}, total_cap=100)
    transport.after_call = lambda n: store.set_paused(True) if n == 1 else None
    worker = threading.Thread(target=work, args=(store, tmp_path, "w", "fable", 1))
    worker.start()
    time.sleep(0.5)
    assert len(transport.calls) == 1 and worker.is_alive()
    assert dist.pause_path(store.artifacts_root).exists()
    assert store.assign("other", {"model_group": "fable"})["hold"] == "paused"
    live = spend_rows(store)  # the operator's live view already shows the first call
    assert live[-1]["spend_usd"] == 1.0 and live[-1]["total_cap_usd"] == 100
    store.set_paused(False)
    worker.join(timeout=30)
    assert len(transport.calls) == 3 and units(store)[0]["status"] == "verified"


# --------------------------------------------------------------------------- #
# (d) died / capped units are never handed out again on their own
# --------------------------------------------------------------------------- #
def test_a_died_unit_keeps_its_spend_and_waits_for_a_requeue(tmp_path, scored, transport, monkeypatch):
    store, plan = prepare(tmp_path, scored, {"fable": fable(tasks=TASKS[:1])}, total_cap=100)
    real_package = dist.package_run_archive
    monkeypatch.setattr(dist, "package_run_archive", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    work(store, tmp_path, "w", "fable")
    (row,) = units(store)
    assert (row["status"], row["spend_usd"], row["charged_usd"]) == ("failed", 3.0, 3.0) and "disk full" in row["failure_reason"]
    monkeypatch.setattr(dist, "package_run_archive", real_package)

    # Nothing hands it out again: not the same worker, not another, not after a
    # resume, not after preparing the job again.
    assert store.assign("w2", {"model_group": "fable"})["hold"].startswith("halted")
    store.set_paused(False)
    work(store, tmp_path, "w", "fable")
    prepare(tmp_path, scored, {"fable": fable(tasks=TASKS[:1])}, total_cap=100)
    assert store.assign("w2", {"model_group": "fable"})["unit"] is None
    assert len(transport.calls) == 3 and units(store)[0]["status"] == "failed"

    # The explicit operator action: it runs again from step one, the first attempt stays charged.
    store.requeue(plan["units"][0]["unit_id"])
    work(store, tmp_path, "w", "fable")
    (row,) = units(store)
    assert len(transport.calls) == 6
    assert (row["status"], row["spend_usd"], row["charged_usd"]) == ("verified", 3.0, 6.0)
    assert row["prior_attempts"][0]["status"] == "failed" and row["prior_attempts"][0]["charged_usd"] == 3.0


def test_a_died_unit_is_charged_the_call_it_had_confirmed(tmp_path, scored, transport):
    store, _ = prepare(tmp_path, scored, {"fable": fable()}, total_cap=100)
    unit = store.assign("w1", {"model_group": "fable"})["unit"]
    store.heartbeat("w1", unit["unit_id"], None, spend_usd=1.0, reserve_usd=1.08, attempt=tok(unit))  # about to make call 2
    assert store.fail("w1", unit["unit_id"], "killed")["ok"] is False  # without the attempt token: ignored
    store.fail("w1", unit["unit_id"], "killed", attempt=tok(unit))
    row = next(r for r in units(store) if r["unit_id"] == unit["unit_id"])
    assert row["charged_usd"] == pytest.approx(2.08)  # reported spend plus the call that may have been billed


def test_a_restarted_worker_does_not_get_its_in_flight_unit_back(tmp_path, scored, transport):
    store, _ = prepare(tmp_path, scored, {"fable": fable()}, total_cap=100)
    caps = {"model_group": "fable", "worker_concurrency": 1}
    store.register({"worker_id": "w1", "capabilities": caps})
    unit = store.assign("w1", caps)["unit"]
    assert store.assign("w1", caps)["unit"] is None  # at its concurrency: the active unit is not returned twice
    store.heartbeat("w1", unit["unit_id"], 5, spend_usd=2.0, reserve_usd=1.08, attempt=tok(unit))
    store.register({"worker_id": "w1", "capabilities": caps})  # the worker process came up again
    state = store.load_state()["units"][unit["unit_id"]]
    assert state["status"] == "failed" and "restarted" in state["failure_reason"] and state["spend_usd"] == 2.0
    assert store.assign("w1", caps)["unit"] is None


def test_a_capped_unit_can_only_run_again_by_requeue_and_a_finished_one_never(tmp_path, scored, transport):
    transport.usd = {"claude": 0.01, "openai": 1.0}
    store, plan = prepare(tmp_path, scored, {"fable": fable(tasks=TASKS[:1]), "astra": astra(tasks=TASKS[:1])},
                          total_cap=100)
    work(store, tmp_path, "wf", "fable")
    work(store, tmp_path, "wa", "astra")
    by_model = {r["model_key"]: r for r in units(store)}
    assert by_model["fable"]["outcome"] == "completed" and by_model["astra"]["outcome"] == "cap_hit"
    n = len(transport.calls)
    with pytest.raises(ValueError, match="only a failed, stale, capped or agent-error unit"):
        store.requeue(by_model["fable"]["unit_id"])
    store.requeue(by_model["astra"]["unit_id"])
    kept = store.artifacts_root / "distributed" / "prior_attempts" / f"{by_model['astra']['unit_id']}.1" / "run"
    assert (kept / "episode.json").exists()  # the capped attempt's episode is kept, not overwritten
    work(store, tmp_path, "wa", "astra")
    assert len(transport.calls) == n + 3  # ran again from step one, despite the worker's cached episode


@pytest.mark.parametrize("good_calls,status,outcome", [(1, "verified", "agent_error"), (0, "failed", None)])
def test_a_provider_error_halts_assignment(tmp_path, scored, transport, monkeypatch, good_calls, status, outcome):
    """A dead key or an empty balance must not burn through the queue: the episode it
    hits is recorded (as an agent-error episode, or as failed when it never got a
    reply and so cannot be scored) and no other episode starts until `resume`."""
    def quota(agent, body, on_retry=None):
        if len(transport.calls) >= good_calls:
            raise RuntimeError("OpenAI API quota exhausted")
        return transport.openai(agent, body, on_retry)

    monkeypatch.setattr(oa.OpenAIAgent, "_post", quota)
    store, _ = prepare(tmp_path, scored, {"astra": astra()}, total_cap=100)
    work(store, tmp_path, "w", "astra", concurrency=1)
    assert sorted(((r["status"], r["outcome"]) for r in units(store)), key=str) == sorted(
        [("pending", None), (status, outcome)], key=str)
    assert store.status()["budget"]["halted"] and len(transport.calls) == good_calls
    assert store.assign("w2", {"model_group": "astra"})["hold"].startswith("halted")


# --------------------------------------------------------------------------- #
# (e) finished units never re-run; a job's state is never replaced
# --------------------------------------------------------------------------- #
def test_preparing_again_keeps_every_unit_and_another_job_is_refused(tmp_path, scored, transport):
    transport.usd = {"claude": 0.01, "openai": 0.01}
    store, plan = prepare(tmp_path, scored, {"fable": fable()}, total_cap=100)
    work(store, tmp_path, "w", "fable", concurrency=2)
    n = len(transport.calls)
    assert [r["outcome"] for r in units(store)] == ["completed", "completed"]
    again = prepare(tmp_path, scored, {"fable": fable()}, total_cap=120)[1]
    assert [u["unit_id"] for u in again["units"]] == [u["unit_id"] for u in plan["units"]]
    work(store, tmp_path, "w", "fable", concurrency=2)
    work(store, tmp_path, "fresh-vm", "fable", concurrency=2)
    assert len(transport.calls) == n and store.status()["budget"]["total_cap_usd"] == 120
    with pytest.raises(RuntimeError, match="never replaces a job's state"):
        prepare(tmp_path, scored, {"fable": fable(max_tokens=30000)}, total_cap=100)
    with pytest.raises(RuntimeError, match="belongs to a budgeted job"):
        prepare(tmp_path, scored, {"fable": fable()}, total_cap=None)
    assert [r["status"] for r in units(store)] == ["verified", "verified"]


def test_assign_window_closes(tmp_path, scored, transport):
    store, _ = prepare(tmp_path, scored, {"fable": fable()}, total_cap=100, assign_window_seconds=-1)
    assert store.assign("w", {"model_group": "fable"})["hold"] == "assign window closed"


# --------------------------------------------------------------------------- #
# (f) bad entries and missing static scores fail at prepare
# --------------------------------------------------------------------------- #
def test_prepare_refuses_flex_for_gpt62_astra_and_other_bad_entries(tmp_path, scored, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)  # the check needs no key
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    cases = [
        ({"astra": astra(service_tier="flex")}, "no Flex tier"),
        ({"astra": astra(resoning_effort="xhigh")}, "unknown key"),
        ({"fable": fable(model="claude-not-priced-9")}, "no price"),
        ({"fable": fable(cache_ttl="2h")}, "cannot be built"),
        ({"fable": fable(spend_cap_scope="unit")}, "spend_cap_scope must be one of"),
    ]
    for models, why in cases:
        with pytest.raises(ValueError, match=why):
            prepare(tmp_path, scored, models, total_cap=100)
    assert not dist.plan_path(tmp_path / "coord").exists()
    import os

    assert "OPENAI_API_KEY" not in os.environ and "ANTHROPIC_API_KEY" not in os.environ


def test_require_prescored_fails_instead_of_solving(tmp_path, scored, transport, monkeypatch):
    def no_solve(*a, **k):
        raise AssertionError("static scoring started")

    monkeypatch.setattr(pipeline, "score_task_file", no_solve)
    with pytest.raises(ValueError, match="no bundle"):
        prepare(tmp_path, None, {"fable": fable()}, total_cap=100, root="empty")
    shutil.copytree(scored / "tasks", tmp_path / "stale" / "tasks")
    path = tmp_path / "stale" / "tasks" / TASKS[0] / "scored_static.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "inputs_hash": "other-code"}))
    with pytest.raises(ValueError, match="scored for another maze"):
        prepare(tmp_path, None, {"fable": fable()}, total_cap=100, root="stale")
    _, plan = prepare(tmp_path, scored, {"fable": fable()}, total_cap=100, root="good")
    assert len(plan["units"]) == 2


# --------------------------------------------------------------------------- #
# the coordinator's HTTP surface carries the same fields
# --------------------------------------------------------------------------- #
def test_http_heartbeat_upload_and_budget(tmp_path, scored, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    _, plan = prepare(tmp_path, scored, {"fable": fable(tasks=TASKS[:1])}, total_cap=100)
    server = dist.make_coordinator_server(tmp_path / "coord", host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = dist.CoordinatorClient(f"http://127.0.0.1:{server.server_address[1]}")
        wid = client.register({"capabilities": {"model_group": "fable"}})["worker_id"]
        unit = client.assign(wid, {"model_group": "fable"})["unit"]
        assert unit["budget"]["cap_usd"] == 3.5 and unit["force_rerun"] is False
        answer = client.heartbeat(wid, unit["unit_id"], 1, spend_usd=1.0, reserve_usd=1.08, attempt=tok(unit))
        assert answer["paused"] is False and "stop" not in answer
        assert client.partial(wid, unit["unit_id"], b'{"current":true}', attempt=tok(unit))["ok"]
        with pytest.raises(RuntimeError, match="Checkpoint refused"):
            client.partial(wid, unit["unit_id"], b'{"current":false}', attempt="stale")
        saved = dist.CoordinatorStore(tmp_path / "coord").partial_path(unit["unit_id"])
        assert json.loads(saved.read_text()) == {"current": True}
        report = client.budget()
        assert report["units"][0]["spend_usd"] == 1.0 and report["budget"]["committed_usd"] == 3.5
        assert client.status()["budget"]["total_cap_usd"] == 100
        assert client.heartbeat("someone-else", unit["unit_id"], 1, spend_usd=0.0, attempt=tok(unit))["stop"] is True
        assert client.heartbeat(wid, unit["unit_id"], 1, spend_usd=1.0, attempt="not-this-attempt")["stop"] is True
        assert client.fail(wid, unit["unit_id"], "x", attempt="not-this-attempt")["ok"] is False
    finally:
        server.shutdown()
        server.server_close()


# --------------------------------------------------------------------------- #
# attempts, stale units, coordinator restart
# --------------------------------------------------------------------------- #
CAPS = {"model_group": "fable", "worker_concurrency": 2}


def _go_stale(store) -> None:
    store.stale_after_seconds = 0.0
    time.sleep(0.01)
    store.budget_report()
    store.stale_after_seconds = 300.0


def test_a_requeued_unit_cannot_run_twice_the_old_attempt_is_stopped(tmp_path, scored, transport):
    """A stale unit was requeued while its first attempt was alive on the same worker
    id: the worker was handed it again and the old attempt's next confirm passed."""
    store, _ = prepare(tmp_path, scored, {"fable": fable(tasks=TASKS[:1])}, total_cap=100)
    store.register({"worker_id": "w1", "capabilities": CAPS})
    old = store.assign("w1", CAPS)["unit"]
    store.heartbeat("w1", old["unit_id"], None, spend_usd=1.0, reserve_usd=1.08, attempt=tok(old))
    _go_stale(store)
    store.requeue(old["unit_id"])
    store.set_paused(False)
    new = store.assign("w1", CAPS)["unit"]
    assert new["unit_id"] == old["unit_id"] and tok(new) != tok(old) and new["force_rerun"] is True
    # The old attempt (same worker id, same unit id) is told to stop and can report nothing.
    assert store.heartbeat("w1", old["unit_id"], None, spend_usd=2.0, reserve_usd=1.08, attempt=tok(old))["stop"] is True
    assert store.fail("w1", old["unit_id"], "late", attempt=tok(old))["ok"] is False
    with pytest.raises(ValueError, match="this attempt"):
        store.upload("w1", old["unit_id"], b"", 2.0, tok(old))
    assert "stop" not in store.heartbeat("w1", new["unit_id"], None, spend_usd=0.5, reserve_usd=1.08, attempt=tok(new))
    row = units(store)[0]
    assert row["status"] == "running" and row["spend_usd"] == 0.5 and row["prior_attempts"][0]["charged_usd"] == 3.5

    # In the worker: a stopped attempt ends without flushing an episode or reporting a failure.
    gate = dist.BudgetGate(store, "w1", old["unit_id"], attempt=tok(old), poll_seconds=0.01)
    with pytest.raises(dist.BudgetStopped):
        dist.run_assigned_unit(old, artifacts_root=tmp_path / "w", budget_gate=gate)
    assert not (tmp_path / "w" / old["run_dir"] / "episode.json").exists() and transport.calls == []
    assert dist._process_assigned_unit(store, "w1", old, artifacts_root=tmp_path / "w", agent_factory=None,
                                       heartbeat_interval_seconds=0.05, budget_poll_seconds=0.01) is False
    assert units(store)[0]["status"] == "running"


def test_an_outage_halt_lifts_when_every_stale_unit_is_taken_back_and_close_ends_a_dead_one(tmp_path, scored, transport):
    store, _ = prepare(tmp_path, scored, {"fable": fable()}, total_cap=100)
    store.register({"worker_id": "w1", "capabilities": CAPS})
    a, b = (store.assign("w1", CAPS)["unit"] for _ in range(2))
    for u in (a, b):
        store.heartbeat("w1", u["unit_id"], None, spend_usd=1.0, reserve_usd=1.08, attempt=tok(u))
    _go_stale(store)  # the coordinator was away longer than stale_after
    halted = store.budget_report()["budget"]["halted"]
    assert "went stale" in halted and "close" in halted and "requeue" in halted  # says what to do next
    assert "stop" not in store.heartbeat("w1", a["unit_id"], None, spend_usd=1.0, attempt=tok(a))
    assert store.budget_report()["budget"]["halted"]  # b is still out
    # b's worker is gone: the operator closes it. It keeps its spend, and is stopped if alive after all.
    with pytest.raises(ValueError, match="not stale"):
        store.close(a["unit_id"])
    store.close(b["unit_id"])
    row = next(r for r in units(store) if r["unit_id"] == b["unit_id"])
    assert (row["status"], row["charged_usd"]) == ("failed", pytest.approx(2.08))
    assert store.heartbeat("w1", b["unit_id"], None, spend_usd=1.0, attempt=tok(b))["stop"] is True
    assert store.budget_report()["budget"]["halted"]  # a closed unit is a failure: the operator resumes

    store2, _ = prepare(tmp_path, scored, {"fable": fable()}, total_cap=100, root="coord2")
    store2.register({"worker_id": "w1", "capabilities": CAPS})
    a, b = (store2.assign("w1", CAPS)["unit"] for _ in range(2))
    _go_stale(store2)
    for u in (a, b):
        assert "stop" not in store2.heartbeat("w1", u["unit_id"], None, spend_usd=1.0, attempt=tok(u))
    budget = store2.budget_report()["budget"]
    assert budget["halted"] is None and budget["assign_hold"] is None  # all back: no operator step needed
    # ... but not when something else failed meanwhile.
    _go_stale(store2)
    store2.heartbeat("w1", a["unit_id"], None, spend_usd=1.0, attempt=tok(a))
    store2.fail("w1", a["unit_id"], "boom", attempt=tok(a))
    store2.heartbeat("w1", b["unit_id"], None, spend_usd=1.0, attempt=tok(b))
    assert "died" in store2.budget_report()["budget"]["halted"]


def test_a_coordinator_restart_keeps_the_ledger_and_every_started_unit(tmp_path, scored, transport):
    store, _ = prepare(tmp_path, scored, {"fable": fable()}, total_cap=6.0)  # one 3.5 unit fits
    for w in ("w1", "w2"):
        store.register({"worker_id": w, "capabilities": CAPS})
    unit = store.assign("w1", CAPS)["unit"]
    store.heartbeat("w1", unit["unit_id"], 4, spend_usd=1.0, reserve_usd=1.08, attempt=tok(unit))
    before = store.budget_report()
    state = store.load_state()
    state["units"][unit["unit_id"]]["heartbeat_at"] -= 400  # the coordinator process was down 400 s
    store.save_state(state)

    restarted = dist.CoordinatorStore(tmp_path / "coord")  # a new process over the same files
    after = restarted.budget_report()
    assert after["budget"]["total_cap_usd"] == 6.0 and after["budget"]["committed_usd"] == before["budget"]["committed_usd"] == 3.5
    row = next(r for r in after["units"] if r["unit_id"] == unit["unit_id"])
    assert row["spend_usd"] == 1.0 and row["status"] == "stale"  # in flight: its reservation is restored at the cap
    # No started unit goes to another worker, and nothing new starts until its worker is back.
    assert restarted.assign("w2", CAPS)["unit"] is None
    assert "stop" not in restarted.heartbeat("w1", unit["unit_id"], 5, spend_usd=2.0, reserve_usd=1.08, attempt=tok(unit))
    budget = restarted.budget_report()["budget"]
    assert budget["halted"] is None and budget["committed_usd"] == 3.5
    assert restarted.assign("w2", CAPS)["hold"].startswith("total cap")  # the other unit still does not fit
    work(restarted, tmp_path, "w1dir", "fable")  # (a fresh worker id) nothing pending fits; nothing is re-run
    assert transport.calls == []


def test_an_upload_the_coordinator_refuses_is_not_retried(tmp_path):
    import urllib.error

    calls, slept = [], []

    class Refusing:
        def upload(self, *a, **k):
            calls.append(1)
            raise urllib.error.HTTPError("u", 409, "not held by this worker", {}, None)

    archive = tmp_path / "a.tgz"
    archive.write_bytes(b"x")
    with pytest.raises(urllib.error.HTTPError):
        dist._upload_with_retry(Refusing(), "w", "u", archive, 1.0, sleep=slept.append, attempt="t")
    assert (len(calls), slept) == (1, [])

    class Away(Refusing):
        def upload(self, *a, **k):
            calls.append(1)
            if len(calls) < 4:
                raise ConnectionError("coordinator unreachable")
            return {"ok": True}

    calls.clear()
    assert dist._upload_with_retry(Away(), "w", "u", archive, 1.0, sleep=slept.append, attempt="t") == {"ok": True}
    assert len(slept) == 3


def test_seal_is_refused_while_a_unit_may_still_spend_and_is_for_good(tmp_path, scored, transport):
    """Finalize ran on a job whose stale unit was alive: the ledger closed at its last
    report, the worker took the unit back, and the pending unit could still be assigned."""
    store, _ = prepare(tmp_path, scored, {"fable": fable()}, total_cap=100)
    store.register({"worker_id": "w1", "capabilities": CAPS})
    unit = store.assign("w1", {"model_group": "fable", "worker_concurrency": 1})["unit"]
    with pytest.raises(ValueError, match="in flight or stale"):
        store.seal()
    _go_stale(store)
    with pytest.raises(ValueError, match="in flight or stale"):
        store.seal()
    assert store.budget_report()["budget"]["sealed"] is None
    store.close(unit["unit_id"])
    assert store.seal()["sealed"]
    prepare(tmp_path, scored, {"fable": fable()}, total_cap=100)  # preparing again does not reopen it
    assert store.assign("w2", CAPS)["hold"].startswith("sealed")
    with pytest.raises(ValueError, match="sealed"):
        store.set_paused(False)
    assert [r["status"] for r in units(store)].count("pending") == 1 and transport.calls == []


def test_the_assign_deadline_is_absolute_and_a_second_prepare_does_not_move_it(tmp_path, scored, transport):
    """The window was counted from each prepare while the VMs' floor counted from their
    creation: a late or repeated prepare pushed the last start toward the VM stop."""
    deadline = time.time() + 1000
    models = {"fable": fable(tasks=TASKS[:1])}
    store, _ = prepare(tmp_path, scored, models, total_cap=100, assign_window_seconds=5000,
                       assign_deadline_epoch=deadline)
    assert store.budget_report()["budget"]["assign_deadline"] == deadline  # the absolute instant wins
    prepare(tmp_path, scored, models, total_cap=100, assign_window_seconds=5000, assign_deadline_epoch=deadline + 9000)
    assert store.budget_report()["budget"]["assign_deadline"] == deadline
    prepare(tmp_path, scored, models, total_cap=100, assign_window_seconds=5000)
    assert store.budget_report()["budget"]["assign_deadline"] == deadline

    late, _ = prepare(tmp_path, scored, models, total_cap=100, root="late", assign_deadline_epoch=time.time() - 1)
    assert late.assign("w", {"model_group": "fable"})["hold"] == "assign window closed"


def test_stage_cap_cannot_release_inflight_money(tmp_path, scored):
    store, _ = prepare(tmp_path, scored, {"fable": fable(spend_cap_usd=10)}, total_cap=10)
    store.assign("w", CAPS)
    with pytest.raises(ValueError, match="already committed"):
        store.set_total_cap(2)
    for invalid in (float("inf"), float("nan"), 0, -1):
        with pytest.raises(ValueError, match="positive"):
            store.set_total_cap(invalid)
    report = store.budget_report()["budget"]
    assert report["total_cap_usd"] == report["committed_usd"] == 10
    store.set_total_cap(12)
    store.set_total_cap(10)
    assert store.budget_report()["budget"]["total_cap_usd"] == 10


def test_reprepare_refuses_to_drop_inflight_work(tmp_path, scored):
    job, _ = prepare(tmp_path, scored, {"fable": fable(tasks=TASKS[:1], spend_cap_usd=10)}, total_cap=10)
    unit = job.assign("w", CAPS)["unit"]
    original = job.load_plan()
    summary = job.artifacts_root / "tasks" / "_suite.json"
    original_summary = summary.read_bytes()
    job.heartbeat("w", unit["unit_id"], spend_usd=6, reserve_usd=2, attempt=tok(unit))
    with pytest.raises(RuntimeError, match="cannot replace the unit set"):
        dist.prepare_job(run_config_path=tmp_path / "rc.json", manifest_path=MANIFEST,
                         seeds=[0], conditions=None, artifacts_root=job.artifacts_root,
                         run_set_id="r", difficulty_max_static_score=DMAX * 2,
                         total_cap_usd=10, require_prescored=True, check_agents=True)
    old = job.heartbeat("w", unit["unit_id"], spend_usd=6, reserve_usd=2, attempt=tok(unit))
    assert job.load_plan() == original and not old.get("stop")
    assert summary.read_bytes() == original_summary
    assert job.heartbeat("w", "unknown", attempt=tok(unit))["stop"]
    before = job.budget_report()["budget"]
    new = job.assign("w2", CAPS)["unit"]
    assert (before["reported_spend_usd"], before["committed_usd"], bool(new)) == (6, 10, False), old


def test_missing_budget_state_cannot_restart_paid_work(tmp_path, scored):
    models = {"fable": fable(tasks=TASKS[:1])}
    job, _ = prepare(tmp_path, scored, models, total_cap=10)
    job.assign("w", CAPS)
    dist.state_path(job.artifacts_root).unlink()
    with pytest.raises(RuntimeError, match="Missing budget state"):
        job.load_state()
    with pytest.raises(RuntimeError, match="Missing budget state"):
        prepare(tmp_path, scored, models, total_cap=10)
    assert not dist.state_path(job.artifacts_root).exists()


def test_prepare_keeps_a_heartbeat_that_arrives_while_scoring(tmp_path, scored, monkeypatch):
    models = {"fable": fable(tasks=TASKS[:1])}
    store, _ = prepare(tmp_path, scored, models, total_cap=10)
    unit = store.assign("w", CAPS)["unit"]
    score = pipeline._score_suite

    def score_with_heartbeat(*args, **kwargs):
        result = score(*args, **kwargs)
        store.heartbeat("w", unit["unit_id"], spend_usd=1, attempt=tok(unit))
        return result

    monkeypatch.setattr(pipeline, "_score_suite", score_with_heartbeat)
    prepare(tmp_path, scored, models, total_cap=10)
    assert units(store)[0]["spend_usd"] == 1


def test_stopped_attempt_cannot_replace_checkpoint(tmp_path, scored):
    job, _ = prepare(tmp_path, scored, {"fable": fable(tasks=TASKS[:1], spend_cap_usd=10)}, total_cap=10)
    job.set_total_cap(20)  # Both the stale attempt and its replacement can fit.
    old = job.assign("old", CAPS)["unit"]
    uid = old["unit_id"]
    _go_stale(job)
    job.requeue(uid)
    job.set_paused(False)
    new = job.assign("new", CAPS)["unit"]
    assert new["unit_id"] == uid and tok(new) != tok(old)
    path = job.partial_path(uid)
    job.partial("new", uid, b'{"attempt":"new"}', attempt=tok(new))
    assert job.heartbeat("old", uid, attempt=tok(old))["stop"]
    for worker, token in [("old", tok(old)), ("new", tok(old)), ("new", None)]:
        with pytest.raises(ValueError, match="Checkpoint refused"):
            job.partial(worker, uid, b'{"attempt":"old"}', attempt=token)
    assert json.loads(path.read_text())["attempt"] == "new"
