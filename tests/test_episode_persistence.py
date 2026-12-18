"""A paid episode is on disk before every model call: a killed process, a
failing environment step and a lost worker VM all leave the replies paid for."""

from __future__ import annotations

import json
import subprocess
import sys
import time

import pytest

from interface.episode_step import EpisodeStepper
from scripts import distributed_run_pipeline as dist
from scripts import run_pipeline as pipeline
from tests.test_budgeted_job import REPO, TASKS, fable, prepare, scored, transport, units, work  # noqa: F401


def _one_unit(tmp_path, scored, total_cap=None):
    store, plan = prepare(tmp_path, scored, {"fable": fable(tasks=TASKS[:1], spend_cap_usd=100)}, total_cap=total_cap)
    return store, plan["units"][0]


def test_a_killed_episode_is_recovered_from_its_checkpoint(tmp_path, scored, transport):
    store, unit = _one_unit(tmp_path, scored)
    payload = store.assign(store.register({"capabilities": {"model_group": "fable"}})["worker_id"],
                           {"model_group": "fable"})["unit"]

    def kill(n):
        if n == 3:
            raise KeyboardInterrupt  # as a SIGKILL would: nothing after this line runs
    transport.after_call = kill
    worker = tmp_path / "w"
    with pytest.raises(KeyboardInterrupt):
        dist.run_assigned_unit(payload, artifacts_root=worker)
    run_dir = worker / unit["run_dir"]
    checkpoint = pipeline.episode_checkpoint_path(run_dir)
    assert not (run_dir / "episode.json").exists() and checkpoint.is_file()
    saved = json.loads(checkpoint.read_text())
    assert sum(r["kind"] == "query" for r in saved["transcript"]) == 2  # the two replies paid for

    # The heartbeat ships that file (not its request parts) to the coordinator ...
    shipped = [0]
    dist._ship_checkpoint(store, "w", unit["unit_id"], checkpoint, shipped)
    dist._ship_checkpoint(store, "w", unit["unit_id"], checkpoint, shipped)  # unchanged: not sent again
    assert json.loads(store.partial_path(unit["unit_id"]).read_text()) == saved
    with pytest.raises(ValueError):
        store.partial("w", unit["unit_id"], b'{"torn": ')
    # ... where the episode is written from it with no model call, as an infra stop.
    transport.after_call = lambda n: pytest.fail("recovery called the model")
    got = store.recover(unit["unit_id"])
    episode = json.loads((tmp_path / "coord" / "distributed" / "recovered" / unit["run_dir"] / "episode.json").read_text())
    assert got["query_count"] == episode["query_count"] == 2 and episode["steps_used"] == 2
    assert episode["end_reason"].startswith("agent_error:ProcessKilled") and episode["success"] is False
    assert [r["action"] for r in episode["transcript"] if r["kind"] == "step"] == ["TURN_LEFT", "TURN_LEFT"]

    # Running the unit again keeps the killed attempt's checkpoint, and a finished episode leaves none.
    transport.after_call = None
    dist.run_assigned_unit(payload, artifacts_root=worker, force=True)
    assert (run_dir / "episode.json").is_file() and not checkpoint.exists()
    assert checkpoint.with_name(checkpoint.name + ".killed-1").is_file()


def test_a_failing_environment_step_keeps_the_paid_transcript(tmp_path, scored, transport, monkeypatch):
    store, unit = _one_unit(tmp_path, scored)
    payload = store.assign("w", {"model_group": "fable"})["unit"]
    real, calls = EpisodeStepper.next_query, []

    def next_query(self):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("render failed")
        return real(self)
    monkeypatch.setattr(EpisodeStepper, "next_query", next_query)
    dist.run_assigned_unit(payload, artifacts_root=tmp_path / "w")
    episode = json.loads((tmp_path / "w" / unit["run_dir"] / "episode.json").read_text())
    assert episode["end_reason"] == "harness_error:RuntimeError: render failed" and episode["query_count"] == 2
    assert "resume_at_query_boundary" not in episode
    assert pipeline.episode_checkpoint_path(tmp_path / "w" / unit["run_dir"]).exists()
    assert len(transport.calls) == 2 and episode["success"] is False


def test_a_running_worker_ships_its_checkpoint_with_the_heartbeat(tmp_path, scored, transport):
    store, unit = _one_unit(tmp_path, scored, total_cap=500)
    seen = []

    def slow(n):
        if n == 3:
            time.sleep(0.4)  # several heartbeats
            seen.append(json.loads(store.partial_path(unit["unit_id"]).read_text()))
    transport.after_call = slow
    work(store, tmp_path, "w", "fable")
    assert sum(r["kind"] == "query" for r in seen[0]["transcript"]) == 2
    assert units(store)[0]["status"] == "verified"
    # The shipped copy stays until a requeue files it with the attempt it belongs to.
    assert store.partial_path(unit["unit_id"]).exists()


def test_a_harness_stop_is_flagged_and_left_out_of_success_rates(tmp_path, scored, transport, capsys):
    from pipeline import reports
    from pipeline.episode_metrics import infra_stop_kind

    assert infra_stop_kind("agent_error:ClaudeSpendCapReached: Claude spend cap $85.00 reached") == "spend_cap"
    assert infra_stop_kind("agent_error:RuntimeError: Anthropic API HTTP 400: ... reached your specified "
                           "API usage limits") == "spend_cap"
    assert infra_stop_kind("agent_error:RemoteDisconnected: closed") == "agent_error"
    retrying = "agent_error:ClaudeSpendCapReachedWhileRetrying: Claude spend cap $225.00 reached while retrying"
    assert infra_stop_kind(retrying) == "transport_at_cap"
    # The coordinator: the episode's own cap is the expected stop; a cap reached while
    # retrying lost attempts, or the account's limit, halts like any agent error.
    assert dist._episode_outcome("agent_error:ClaudeSpendCapReached: Claude spend cap $85.00 reached") == "cap_hit"
    assert dist._episode_outcome("agent_error:OpenAISpendCapReached: OpenAI spend cap $10.00 reached") == "cap_hit"
    assert dist._episode_outcome(retrying) == "agent_error"
    assert dist._episode_outcome("agent_error:RuntimeError: Anthropic API HTTP 400: usage limits") == "agent_error"
    assert infra_stop_kind("agent_error:ProcessKilled: recovered from the last checkpoint") == "agent_error"
    assert infra_stop_kind("harness_error:RuntimeError: render failed") == "harness_error"
    assert infra_stop_kind("resume_interrupted:max_new_queries(200)") == "resume_interrupted"
    assert all(infra_stop_kind(r) is None for r in ("success", "stalled", "max_steps", "parse_failed", "stuck", None))

    # A capped episode: its run row says so, and the coordinator records it as cap_hit.
    store, plan = prepare(tmp_path, scored, {"fable": fable(tasks=TASKS[:1])}, total_cap=100)
    work(store, tmp_path, "w", "fable")
    dist.finalize_job(artifacts_root=tmp_path / "coord", allow_partial=True)
    (row,) = [json.loads(l) for l in (tmp_path / "coord" / "episode_runs.jsonl").read_text().splitlines()]
    assert row["infra_stop"] == "spend_cap" and row["success"] is False and units(store)[0]["outcome"] == "cap_hit"

    rows = [dict(row, success=True, infra_stop=None), dict(row, success=False, infra_stop=None), row]
    overall = reports.model_report(rows, {}, row["agent_or_model"], "r")["overall"]
    assert (overall["n"], overall["success_rate"], overall["n_infra_stop"]) == (2, 0.5, 1)
    assert overall["tokens_total"] == 3 * row["tokens"]  # what was paid for, capped row included
    by_model = reports.scoring_calibration_summary(rows, {}, {})["success_rate_by_model"][row["agent_or_model"]]
    # Both ways: over the episodes the model ended (1 of 2), and over all three with the
    # capped one as its own class, so capping long episodes cannot lift the rate unseen.
    assert by_model == {"n": 2, "success_rate": 0.5, "n_all": 3, "success_rate_all": pytest.approx(1 / 3),
                        "n_infra_stop": 1, "n_spend_cap": 1, "infra_stop_by_kind": {"spend_cap": 1}}
    assert (overall["n_all"], overall["success_rate_all"], overall["n_spend_cap"]) == (3, pytest.approx(1 / 3), 1)
    clean = reports.model_report(rows[:2], {}, row["agent_or_model"], "r")["overall"]
    assert (clean["n"], clean["n_all"], clean["success_rate"], clean["success_rate_all"], clean["n_infra_stop"]) == (2, 2, 0.5, 0.5, 0)

    # The serial path keeps a harness-stopped episode instead of paying for it again, and says so.
    payload = dict(plan["units"][0], **store._unit_payload(plan, plan["units"][0]))
    payload.pop("budget", None)
    n = len(transport.calls)
    capsys.readouterr()
    dist.run_assigned_unit(payload, artifacts_root=tmp_path / "w")
    assert len(transport.calls) == n and "NOT re-running" in capsys.readouterr().out


def test_safe_query_boundary_after_prompt_error_can_be_resumed(tmp_path, scored, transport, monkeypatch):
    from interface.runner import ExperimentRunner
    from scripts.resume_from_archive import build_checkpoint_payload

    build = ExperimentRunner._build_message
    job, unit = _one_unit(tmp_path, scored, total_cap=500)

    def prompt(*args, **kwargs):
        if transport.calls:
            raise RuntimeError("prompt construction failed")
        return build(*args, **kwargs)

    monkeypatch.setattr(ExperimentRunner, "_build_message", prompt)
    work(job, tmp_path, "w", "fable")
    archive = job.artifacts_root / unit["run_dir"]
    episode = json.loads((archive / "episode.json").read_text())
    assert episode["end_reason"].startswith("harness_error:") and episode["steps_used"] == 1
    assert build_checkpoint_payload(episode)["query_count"] == 1
    out = tmp_path / "continued"
    command = [sys.executable, "scripts/resume_from_archive.py", "--repo-root", str(REPO),
               "--archive-dir", str(archive), "--mode", "continue", "--agent", "scripted:TURN_LEFT",
               "--max-new-queries", "1", "--stuck-rule", "r3", "--out-dir"]
    subprocess.run([*command, str(out)], cwd=REPO, check=True, timeout=30)
    assert json.loads((out / "episode.json").read_text())["query_count"] == 2

    # A matching final position alone cannot prove that every move replayed.
    episode["steps_used"] += 1
    (archive / "episode.json").write_text(json.dumps(episode))
    bad = subprocess.run([*command, str(tmp_path / "unsafe")], cwd=REPO, capture_output=True, text=True, timeout=30)
    assert bad.returncode == 1 and "refusing to continue" in bad.stdout
