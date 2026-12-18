"""R3 full run: the generated fleet configs, the stage planner and its ledger, the
launcher's command construction (dry run; gcloud is never executed), and one
end-to-end stage per view through the real coordinator and worker with the real
agents over a faked transport."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

from interface.agents import claude as claude_mod
from interface.agents import openai_agent as oa
from interface.agents.reply import Reply
from scorer import load_scorer_config
from scripts import distributed_run_pipeline as dist
from scripts import r3_full_run as full
from scripts import run_pipeline as pipeline

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "gridworld" / "fixtures"
SMALL = "validation_10_v01_empty_room"
SMALL2 = "validation_10_v02_winding_corridor"
DMAX = 100000.0


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wc = _load(FIXTURES / "r3_full" / "write_configs.py", "r3_full_write_configs_test")
smoke = _load(FIXTURES / "r3_frontier_smoke" / "write_configs.py", "r3_smoke_write_configs_test")
# Keys the fleet adds to a model entry; everything else must equal the smoke's entry.
FLEET_KEYS = {"group", "worker_count", "worker_role", "worker_concurrency", "max_in_flight", "tasks",
              "spend_cap_usd", "spend_cap_scope"}


# --------------------------------------------------------------------------- #
# 1. Generated configs
# --------------------------------------------------------------------------- #
def test_full_run_is_108_capped_episodes_and_10260_worst_case():
    total, n = 0.0, 0
    for view in ("nl", "2d", "3d"):
        config = wc.build_run_config(view)
        assert set(config["models"]) == {"fable52", "astra63"}
        for model, task, cap in wc.episode_caps(config):
            assert cap == smoke.CAPS[{"astra63": "astra62"}.get(model, model)][view]  # the smoke's approved per-episode cap
            total, n = total + cap, n + 1
        for entry in config["models"].values():
            assert len(entry["tasks"]) == 18 and entry["spend_cap_scope"] == "episode"
        pipeline.check_agent_construction(config)
    assert (n, total) == (108, 10260.0)


@pytest.mark.parametrize("path", sorted((FIXTURES / "r3_frontier_smoke").glob("run_config.*.json")), ids=lambda p: p.stem)
def test_each_smoke_episode_has_the_same_settings_in_the_full_run(path):
    """Same prompt cell, stuck rule, stall K, render and request settings as the
    2026-11-29 smoke config of the same view, model and maze."""
    _, view, model, maze = path.stem.split(".", 3)
    ran = json.loads(path.read_text())
    config = wc.build_run_config(view, models=[model], mazes=[maze])
    assert config["experiment_config"] == ran["experiment_config"]
    assert config["experiment_config"]["death_portal_recovers"] is False
    assert config["experiment_config"]["progress_stall_k"] == 30
    assert config.get("render") == ran.get("render") and config["manifest"] == ran["manifest"]
    entry, ran_entry = config["models"][model], ran["models"][model]
    assert entry["tasks"] == ran_entry["tasks"] and entry["spend_cap_usd"] == ran_entry["spend_cap_usd"]
    assert {k: v for k, v in entry.items() if k not in FLEET_KEYS} == {
        k: v for k, v in ran_entry.items() if k not in FLEET_KEYS}
    assert entry["max_tokens"] == 64000 and "service_tier" not in entry
    # The same episode recipe: neither the model-facing settings nor the cap differ.
    drop = FLEET_KEYS - {"spend_cap_usd"}
    assert pipeline._runtime_model_config({k: v for k, v in entry.items() if k not in drop}) == \
        pipeline._runtime_model_config({k: v for k, v in ran_entry.items() if k not in drop})


def test_gpt63_astra_is_the_default_with_gpt62s_settings_and_gpt62_runs_only_when_named():
    registry = wc.load_models()
    new, old = registry["models"]["astra63"], registry["models"]["astra62"]
    assert {**new, "entry": {**new["entry"], "model": "gpt-6.2-astra"}} == old
    assert new["entry"]["model"] == "gpt-6.3-astra"
    assert wc.pick_models(registry) == registry["default_models"] == ["fable52", "astra63"]
    assert set(wc.build_run_config("nl", models=["astra62"])["models"]) == {"astra62"}


def test_november_configs_are_left_as_they_were():
    for view in ("nl", "2d", "3d"):
        old = json.loads((FIXTURES / f"run_config.r3_{view}.json").read_text())
        assert set(old["models"]) == {"claude_opus55", "gpt6_astra"}
        assert old["models"]["gpt6_astra"]["service_tier"] == "flex"


def test_a_new_model_is_a_registry_entry_and_a_bad_one_is_refused():
    registry = wc.load_models()
    registry["models"]["neon4"] = {"entry": {"provider": "openai", "model": "gpt-6.2-astra", "max_tokens": 64000},
                                   "caps_usd": {"nl": 5, "2d": 5, "3d": 5}, "worker_concurrency": 2}
    config = wc.build_run_config("nl", models=["neon4"], mazes=["mix_all"], registry=registry)
    assert config["models"]["neon4"]["spend_cap_usd"] == 5 and config["models"]["neon4"]["group"] == "neon4-r3"
    registry["models"]["astra63"]["entry"]["service_tier"] = "flex"
    with pytest.raises(ValueError, match="no Flex tier"):
        pipeline.check_agent_construction(wc.build_run_config("nl", models=["astra63"], registry=registry))
    with pytest.raises(ValueError, match="unknown maze"):
        wc.build_run_config("nl", mazes=["no_such_maze"])


def test_subsets_and_concurrency_knob():
    config = wc.build_run_config("2d", models=["fable52"], mazes=["mix_all", "base"], concurrency={"fable52": 2})
    entry = config["models"]["fable52"]
    assert entry["tasks"] == ["25x25_dense_kr_sg_kb_0", "25x25_dense_kr_sg_kb_mix_all_0"]
    assert entry["worker_concurrency"] == entry["max_in_flight"] == 2
    assert wc.build_run_config("2d")["models"]["fable52"]["worker_concurrency"] == 4  # the conservative default


# --------------------------------------------------------------------------- #
# Shared: a small-maze registry and its static scores
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def scored(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("prescored")
    rows = [r for r in pipeline.load_manifest(FIXTURES / "manifest.json") if r["task_id"] in (SMALL, SMALL2)]
    pipeline.score_tasks(rows, FIXTURES / "manifest.json", root, load_scorer_config())
    return root


@pytest.fixture
def registry() -> dict:
    """The real model entries over a manifest of small mazes; Astra's cap cut to $6."""
    reg = copy.deepcopy(wc.load_models())
    reg["manifest"] = "gridworld/fixtures/manifest.json"
    reg["models"]["astra63"]["caps_usd"] = {"nl": 6, "2d": 6, "3d": 6}
    return reg


def plan(registry, scored, **kw):
    kw.setdefault("total_cap_usd", 1000.0)
    kw.setdefault("mazes", [SMALL])
    kw.setdefault("prescored_sha", "HEAD")
    return full.plan_stage(prescored=scored, difficulty_max=DMAX, registry=registry, **kw)


# --------------------------------------------------------------------------- #
# 3/4. The planner: static scores, subsets, the cross-stage ledger
# --------------------------------------------------------------------------- #
def test_plan_lists_units_caps_topology_and_runs_the_coordinators_prepare(registry, scored, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "score_task_file", lambda *a, **k: pytest.fail("the plan started a solve"))
    p = plan(registry, scored, stage="t1", view="3d", out_dir=tmp_path / "out")
    assert p["problems"] == [] and p["run_id"] == "r3full-t1-3d"
    assert [(e["key"], e["cap_usd"]) for e in p["episodes"]] == [
        (f"3d:fable52:{SMALL}", 225.0), (f"3d:astra63:{SMALL}", 6.0)]
    assert p["worst_case_usd"] == 231.0 and p["stage_cap_usd"] == 231.0
    assert set(p["unit_ids"]) == {e["key"] for e in p["episodes"]}  # prepare planned exactly these
    workers = {w["name"]: w["worker_concurrency"] for w in p["topology"]["workers"]}
    assert workers == {"r3full-t1-3d-fable52-r3-0": 4, "r3full-t1-3d-astra63-r3-0": 6}
    assert p["topology"]["required_credentials"] == ["ANTHROPIC_API_KEY", "OPENAI_API_KEY"]
    shipped = json.loads((tmp_path / "out" / "run_config.json").read_text())
    assert shipped["render"]["backend"] == "mujoco3d" and shipped == p["config"]
    text = full.render_plan(p)
    assert "worst case (sum of episode caps): $231" in text and "launchable: no problem found" in text
    # 3D Fable at the smoke's $0.52-0.64 a step: $225 buys 351-432 steps, the whole 33-step budget here.
    fable = p["episodes"][0]
    assert fable["max_steps"] == 33 and fable["cap_buys_steps"] == [351, 432] and "351-432" in text
    assert p["episodes"][1]["cap_buys_steps"] is None and "no $/step on record" in text


def test_plan_refuses_missing_stale_or_too_hard_static_scores(registry, scored, tmp_path):
    p = plan(registry, tmp_path / "nothing", stage="t", view="nl", mazes=[SMALL, SMALL2])
    assert sum("MISSING" in x for x in p["problems"]) == 2
    stale = tmp_path / "stale"
    shutil.copytree(scored / "tasks", stale / "tasks")
    path = stale / "tasks" / SMALL / "scored_static.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "inputs_hash": "scored-by-other-code"}))
    assert any("STALE" in x for x in plan(registry, stale, stage="t", view="nl")["problems"])
    over = full.plan_stage(stage="t", view="nl", mazes=[SMALL], total_cap_usd=1000, prescored=scored,
                           difficulty_max=0.001, prescored_sha="HEAD", registry=registry)
    assert any("OVER DIFFICULTY_MAX" in x for x in over["problems"])


def test_static_scores_are_checked_against_the_commit_they_were_scored_at(registry, scored, monkeypatch):
    assert full.check_prescored_sha("HEAD").startswith("ok")
    assert full.check_prescored_sha(None).startswith("UNVERIFIED")
    assert full.check_prescored_sha("not-a-commit").startswith("UNVERIFIED")
    assert any("UNVERIFIED" in x for x in plan(registry, scored, stage="t", view="nl", prescored_sha=None)["problems"])
    # An older commit, faked: CI checks out one commit, so there is no real one to use.
    real = full._git
    monkeypatch.setattr(full, "_git", lambda *a: "scorer/static.py" if a[0] == "diff" else real(*a))
    assert full.check_prescored_sha("HEAD").startswith("MISMATCH: scoring code changed")
    monkeypatch.setattr(full, "_git", lambda *a: "0" * 40 if a[-1] == "HEAD:ogbench" else real(*a))
    assert full.check_prescored_sha("HEAD").startswith("MISMATCH: the maze submodule differs")


def _report(stage_entry: dict, results: dict) -> dict:
    rows = []
    for key, (model, task_id) in stage_entry["episode_tasks"].items():
        status, outcome, charged = results[key]
        rows.append({"unit_id": f"u-{key}", "model_key": model, "task_id": task_id, "status": status,
                     "outcome": outcome, "spend_usd": charged, "charged_usd": charged})
    committed = sum(r["charged_usd"] for r in rows)
    return {"units": rows, "budget": {"committed_usd": committed, "reported_spend_usd": committed, "sealed": "t"}}


def test_ledger_holds_stage_caps_and_never_starts_an_episode_twice(registry, scored, tmp_path):
    ledger = {"stages": {}}
    one = plan(registry, scored, stage="s1", view="nl", mazes=[SMALL, SMALL2], total_cap_usd=200, ledger=ledger,
               out_dir=tmp_path / "s1")
    assert one["problems"] == [] and one["stage_cap_usd"] == 182.0  # 2 x (85 + 6)
    ledger["stages"][one["run_id"]] = full.ledger_entry(one, "launching")

    # While s1 runs it holds its whole cap: another stage sees $18 left, under one episode's cap.
    two = plan(registry, scored, stage="s2", view="2d", models=["fable52"], total_cap_usd=200, ledger=ledger)
    assert two["remaining_before_usd"] == 18.0 and any("below one episode's cap" in x for x in two["problems"])
    # The same episodes in a later stage are left out, whatever their state.
    again = plan(registry, scored, stage="s3", view="nl", mazes=[SMALL, SMALL2], total_cap_usd=200, ledger=ledger)
    assert again["episodes"] == [] and len(again["skipped"]) == 4
    assert any("nothing to run" in x for x in again["problems"])
    # A stage name cannot be reused.
    assert any("already in the ledger" in x for x in
               plan(registry, scored, stage="s1", view="nl", total_cap_usd=200, ledger=ledger)["problems"])

    keys = one["episodes"]
    k = {(e["model"], e["maze"]): e["key"] for e in keys}
    results = {k[("fable52", SMALL)]: ("verified", "completed", 60.0), k[("astra63", SMALL)]: ("verified", "cap_hit", 4.0),
               k[("fable52", SMALL2)]: ("failed", None, 30.0), k[("astra63", SMALL2)]: ("pending", None, 0.0)}
    flying = _report(ledger["stages"][one["run_id"]], {**results, k[("fable52", SMALL2)]: ("running", None, 85.0)})
    with pytest.raises(ValueError, match="still in flight"):
        full.ledger_finalize(ledger, one["run_id"], flying)
    # A stale unit's worker may be alive; a pending unit of an unsealed coordinator may still start.
    stale = _report(ledger["stages"][one["run_id"]], {**results, k[("fable52", SMALL2)]: ("stale", None, 85.0)})
    with pytest.raises(ValueError, match="stale"):
        full.ledger_finalize(ledger, one["run_id"], stale)
    unsealed = _report(ledger["stages"][one["run_id"]], results)
    unsealed["budget"]["sealed"] = None
    with pytest.raises(ValueError, match="not sealed"):
        full.ledger_finalize(ledger, one["run_id"], unsealed)
    assert ledger["stages"][one["run_id"]]["status"] == "launching"
    full.ledger_finalize(ledger, one["run_id"], _report(ledger["stages"][one["run_id"]], results))
    assert full.stage_held_usd(ledger["stages"][one["run_id"]]) == 94.0  # what it was charged, not its cap

    # Finished, capped and died episodes stay out; the one never started may run; a
    # died one runs again only when named.
    later = plan(registry, scored, stage="s4", view="nl", mazes=[SMALL, SMALL2], total_cap_usd=200, ledger=ledger)
    assert [e["key"] for e in later["episodes"]] == [k[("astra63", SMALL2)]]
    assert later["remaining_before_usd"] == 106.0 and len(later["skipped"]) == 3
    named = plan(registry, scored, stage="s5", view="nl", mazes=[SMALL, SMALL2], total_cap_usd=200, ledger=ledger,
                 relaunch=[k[("fable52", SMALL2)]])
    assert sorted(e["key"] for e in named["episodes"]) == sorted([k[("astra63", SMALL2)], k[("fable52", SMALL2)]])
    assert any("no earlier stage started it" in x for x in
               plan(registry, scored, stage="s6", view="2d", ledger=ledger, relaunch=["2d:fable52:nope"])["problems"])


def test_ledger_cli_round_trip(registry, scored, tmp_path, capsys):
    p = plan(registry, scored, stage="c1", view="nl", out_dir=tmp_path / "out")
    stage_json = tmp_path / "out" / "stage.json"
    stage_json.write_text(json.dumps({k: v for k, v in p.items() if k != "config"}))
    ledger = tmp_path / "ledger.json"
    assert full.main(["ledger", "launching", "--stage-json", str(stage_json), "--ledger", str(ledger)]) == 0
    with pytest.raises(SystemExit, match="already in the ledger"):
        full.main(["ledger", "launching", "--stage-json", str(stage_json), "--ledger", str(ledger)])
    assert full.main(["ledger", "launched", "--stage-json", str(stage_json), "--ledger", str(ledger)]) == 0
    with pytest.raises(SystemExit, match="above the run total cap"):
        full.main(["ledger", "stage-cap", p["run_id"], "500", "--total-cap-usd", "100", "--ledger", str(ledger)])
    assert full.main(["ledger", "stage-cap", p["run_id"], "95", "--total-cap-usd", "100", "--ledger", str(ledger)]) == 0
    assert full.main(["ledger", "show", "--ledger", str(ledger)]) == 0
    out = capsys.readouterr().out
    assert "r3full-c1-nl" in out and "held against the run total: $95.00" in out


# --------------------------------------------------------------------------- #
# 6. End to end, one stage per view
# --------------------------------------------------------------------------- #
@pytest.fixture
def transport(monkeypatch):
    calls: list[str] = []
    price = {"claude": 0.01, "openai": 1.0}

    def out_tokens(provider: str) -> int:
        calls.append(provider)
        return int(price[provider] / 40 * 1_000_000)

    def claude(*a, on_retry=None, **k):
        return Reply(text="FINAL_OUTPUT: TURN_LEFT", usage={"input_tokens": 0, "output_tokens": out_tokens("claude")},
                     stop_reason="end_turn")

    def openai(agent, body, on_retry=None):
        return {"model": "gpt-6.2-astra", "choices": [{"message": {"content": "FINAL_OUTPUT: TURN_LEFT"},
                                                        "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": out_tokens("openai")}}, {}

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("network call"))
    monkeypatch.setattr(claude_mod, "_post_messages", claude)
    monkeypatch.setattr(oa.OpenAIAgent, "_post", openai)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    return calls


def _work(store, root: Path, group: str, concurrency: int) -> None:
    dist.run_worker_loop(
        coordinator_url="unused", artifacts_root=root, worker_state_path=root / "state.json",
        capabilities={"model_group": group, "worker_concurrency": concurrency}, heartbeat_interval_seconds=0.05,
        poll_interval_seconds=0.01, concurrency=concurrency, drain=True, client=store, budget_poll_seconds=0.01)


@pytest.mark.parametrize("view,backend", [("nl", "minigrid"), ("2d", "minigrid"), ("3d", "mujoco3d_first_person_grid_map")])
def test_a_stage_end_to_end(view, backend, registry, scored, transport, tmp_path, monkeypatch):
    """Plan -> ship config + static scores -> coordinator prepare -> workers -> finalize -> ledger,
    as launch_r3_full.sh strings them together, with the stage's real run config."""
    monkeypatch.chdir(REPO)
    ledger = {"stages": {}}
    p = plan(registry, scored, stage="e2e", view=view, total_cap_usd=500, ledger=ledger, out_dir=tmp_path / "plan")
    assert p["problems"] == []
    ledger["stages"][p["run_id"]] = full.ledger_entry(p, "launched")

    coord = tmp_path / "coord"
    shutil.copytree(scored / "tasks", coord / "tasks")  # PRESCORED_TASKS
    monkeypatch.setattr(pipeline, "score_task_file", lambda *a, **k: pytest.fail("the coordinator started a solve"))
    job = dist.prepare_job(run_config_path=p["run_config_path"], manifest_path=registry["manifest"], seeds=[0],
                           conditions=None, artifacts_root=coord, run_set_id=p["run_id"],
                           difficulty_max_static_score=DMAX, total_cap_usd=p["stage_cap_usd"],
                           assign_window_seconds=3600, require_prescored=True, check_agents=True)
    assert {u["unit_id"] for u in job["units"]} == set(p["unit_ids"].values())  # what the dry run listed
    assert all(u["backend"].startswith(backend) for u in job["units"])
    store = dist.CoordinatorStore(coord)

    # PAUSE: nothing starts.
    store.set_paused(True)
    _work(store, tmp_path / "wf", "fable52-r3", 4)
    assert transport == [] and store.status()["units"] == {"pending": 2}
    store.set_paused(False)

    _work(store, tmp_path / "wf", "fable52-r3", 4)
    _work(store, tmp_path / "wa", "astra63-r3", 6)
    rows = {r["model_key"]: r for r in store.budget_report()["units"]}
    assert (rows["fable52"]["status"], rows["fable52"]["outcome"]) == ("verified", "completed")
    # Astra: $1 a call, each reserving $2.64 (8k prompt + 64k output), under a $6 cap: 4 calls.
    assert (rows["astra63"]["outcome"], rows["astra63"]["spend_usd"]) == ("cap_hit", 4.0)
    assert transport.count("openai") == 4
    n = len(transport)

    for unit in job["units"]:  # each episode: the view's frames or text, and its per-call spend log
        run_dir = coord / unit["run_dir"]
        episode = json.loads((run_dir / "episode.json").read_text())
        assert episode["config"]["observation"] == ("text_only" if view == "nl" else "image_only")
        assert episode["config"]["death_portal_recovers"] is False
        assert len((run_dir / "spend.jsonl").read_text().splitlines()) == transport.count(
            "claude" if unit["model_key"] == "fable52" else "openai")
    live = [json.loads(l) for l in (coord / "distributed" / "spend_log.jsonl").read_text().splitlines()]
    assert live[-1]["committed_usd"] <= p["stage_cap_usd"] and {r["event"] for r in live} >= {"heartbeat", "verified"}

    # Restart everything: prepare again, fresh workers. Nothing finished or capped runs again.
    dist.prepare_job(run_config_path=p["run_config_path"], manifest_path=registry["manifest"], seeds=[0],
                     conditions=None, artifacts_root=coord, run_set_id=p["run_id"], difficulty_max_static_score=DMAX,
                     total_cap_usd=p["stage_cap_usd"], require_prescored=True, check_agents=True)
    _work(store, tmp_path / "wf2", "fable52-r3", 4)
    _work(store, tmp_path / "wa2", "astra63-r3", 6)
    assert len(transport) == n

    store.seal()  # what `finalize` does first: this coordinator never assigns again
    with pytest.raises(ValueError, match="sealed"):
        store.set_paused(False)
    result = dist.finalize_job(artifacts_root=coord, allow_partial=True)
    assert result["run_count"] == 2
    report = json.loads((coord / "distributed" / "budget_report.json").read_text())
    stage = full.ledger_finalize(ledger, p["run_id"], report)
    spent = rows["fable52"]["spend_usd"] + 4.0
    assert stage["charged_usd"] == pytest.approx(spent) and stage["status"] == "finalized"
    # The next stage sees both episodes as started: neither is planned again.
    assert plan(registry, scored, stage="next", view=view, total_cap_usd=500, ledger=ledger)["episodes"] == []


# --------------------------------------------------------------------------- #
# 4/5. launch_r3_full.sh: command construction only
# --------------------------------------------------------------------------- #
SECRET = "sk-test-SECRET-never-printed"


def launcher(tmp_path: Path, *args: str, **env_over) -> subprocess.CompletedProcess:
    fake = tmp_path / "bin" / "gcloud"
    fake.parent.mkdir(exist_ok=True)
    fake.write_text(f'#!/usr/bin/env bash\necho "$*" >> "{tmp_path}/REAL_GCLOUD_CALLED"\n')
    fake.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("MAX_RUN_DURATION", "DIFFICULTY_MAX", "PRESCORED_TASKS")}
    env.update({"PATH": f"{fake.parent}:{os.environ['PATH']}", "PY": sys.executable, "RUNS_DIR": str(tmp_path / "runs"),
                "R3_LEDGER": str(tmp_path / "ledger.json"), "R3_TOTAL_CAP_USD": "5500", "MAX_RUN_DURATION": "40h",
                "R3_ASSIGN_WINDOW": "28h", "DIFFICULTY_MAX": "500000", "PRESCORED_TASKS": str(tmp_path / "prescored"),
                "R3_PRESCORED_SHA": "HEAD", "OPENAI_API_KEY": SECRET, "ANTHROPIC_API_KEY": SECRET,
                "PYTHONPATH": str(REPO)})
    env.update(env_over)
    env = {k: v for k, v in env.items() if v is not None}
    return subprocess.run(["bash", str(REPO / "launch_r3_full.sh"), *args], capture_output=True, text=True, env=env,
                          cwd=REPO, stdin=subprocess.DEVNULL, timeout=300)


def test_launcher_syntax():
    assert subprocess.run(["bash", "-n", str(REPO / "launch_r3_full.sh")]).returncode == 0


@pytest.mark.parametrize("unset,why", [("R3_TOTAL_CAP_USD", "R3_TOTAL_CAP_USD is required"),
                                       ("MAX_RUN_DURATION", "MAX_RUN_DURATION is required"),
                                       ("R3_ASSIGN_WINDOW", "R3_ASSIGN_WINDOW is required"),
                                       ("DIFFICULTY_MAX", "DIFFICULTY_MAX is required"),
                                       ("PRESCORED_TASKS", "PRESCORED_TASKS is required")])
def test_launch_requires_every_safety_knob(tmp_path, unset, why):
    r = launcher(tmp_path, "launch", "--stage", "a", "--view", "nl", **{unset: None})
    assert r.returncode != 0 and why in r.stderr
    assert not (tmp_path / "REAL_GCLOUD_CALLED").exists() and not (tmp_path / "ledger.json").exists()


def test_launch_refuses_an_assign_window_that_reaches_the_floor(tmp_path):
    r = launcher(tmp_path, "launch", "--stage", "a", "--view", "nl", R3_ASSIGN_WINDOW="40h")
    assert r.returncode != 0 and "must be shorter than MAX_RUN_DURATION" in r.stderr


def test_a_real_launch_without_static_scores_stops_before_any_vm(tmp_path):
    r = launcher(tmp_path, "launch", "--stage", "a", "--view", "nl", "--models", "astra63", "--mazes", "mix_all")
    assert r.returncode != 0 and "MISSING" in r.stdout and "nothing was created" in r.stderr
    assert not (tmp_path / "REAL_GCLOUD_CALLED").exists() and not (tmp_path / "ledger.json").exists()


def test_dry_run_of_the_whole_run_prints_108_episodes_and_every_command(tmp_path):
    (tmp_path / "prescored" / "tasks").mkdir(parents=True)  # no bundle: the dry run says so and goes on
    r = launcher(tmp_path, "launch", "--stage", "full", "--view", "all", "--dry-run")
    assert r.returncode == 0, r.stderr[-2000:]
    out = r.stdout
    assert out.count("NOT LAUNCHABLE") == 3 and "a real launch would stop before creating any VM" in out
    assert "== 108 episode(s) in 3 stage(s); worst case $10,260; run total cap $5,500.00" in out
    assert out.count(":fable52:") == 54 and out.count(":astra63:") == 54
    assert "fable52: 18 episodes x $225 = $4,050 worst case" in out
    creates = [l for l in out.splitlines() if "instances create" in l]
    assert len(creates) == 9  # per view: a coordinator and one API VM per model
    assert all("--max-run-duration=40h" in l and "--instance-termination-action=STOP" in l for l in creates)
    assert "instances delete" not in out and "instances stop" not in out
    prepares = [l for l in out.splitlines() if "REQUIRE_PRESCORED" in l]
    assert len(prepares) == 3 and all("TOTAL_CAP_USD" in l and "ASSIGN_WINDOW_SECONDS=\\'100800\\'" in l for l in prepares)
    assert "run_config.launch.json" in out and ".deployed_sha" in out  # config shipped, code sync verified
    assert "API_CONC=\\'4\\'" in out and "API_CONC=\\'6\\'" in out
    assert "last episode start: start + 28h" in out and "has 12h 0m to finish" in out
    assert out.count("ASSIGN_DEADLINE_EPOCH=\\'1") == 3  # an absolute instant reaches each coordinator
    # A dry run executes nothing, reserves nothing, and never shows a key.
    assert not (tmp_path / "REAL_GCLOUD_CALLED").exists() and not (tmp_path / "ledger.json").exists()
    assert SECRET not in out and SECRET not in r.stderr


def test_operator_commands_are_printed_not_run_in_a_dry_run(tmp_path):
    for args, expect in [(("status", "r3full-a-nl"), "--budget-action show"),
                         (("pause", "r3full-a-nl"), "--budget-action pause"),
                         (("resume", "r3full-a-nl"), "--budget-action resume"),
                         (("requeue", "r3full-a-nl", "unit_1"), "--budget-action requeue --unit-id unit_1"),
                         (("recover", "r3full-a-nl", "unit_1"), "--budget-action recover --unit-id unit_1"),
                         (("set-total-cap", "r3full-a-nl", "90"), "--budget-action set-total-cap --total-cap-usd 90"),
                         (("spend", "r3full-a-nl"), "spend_log.jsonl"),
                         (("stop", "r3full-a-nl"), "instances stop r3full-a-nl-coord")]:
        r = launcher(tmp_path, *args, "--dry-run")
        assert r.returncode == 0, (args, r.stderr)
        assert expect.replace(" ", "\\ ") in r.stdout or expect in r.stdout, (args, r.stdout)
        assert "instances delete" not in r.stdout
    r = launcher(tmp_path, "finalize", "r3full-a-nl", "--dry-run", DEST=str(tmp_path / "dest"))
    assert r.returncode == 0 and "coordinator-finalize" in r.stdout and "compute scp" in r.stdout
    assert r.stdout.index("--budget-action\\ seal") < r.stdout.index("coordinator-finalize")  # sealed first
    assert not (tmp_path / "REAL_GCLOUD_CALLED").exists()


def test_stop_is_refused_before_the_artifacts_were_pulled(tmp_path):
    run = tmp_path / "runs" / "r3full-a-nl"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"zone": "z1", "coordinator": {"name": "c"}, "workers": [{"name": "w"}]}))
    r = launcher(tmp_path, "stop", "r3full-a-nl")
    assert r.returncode != 0 and "was not finalized" in r.stderr and not (tmp_path / "REAL_GCLOUD_CALLED").exists()
    (run / "egress_ok").write_text("dest")
    r = launcher(tmp_path, "stop", "r3full-a-nl")
    assert r.returncode == 0
    called = (tmp_path / "REAL_GCLOUD_CALLED").read_text()  # the fake binary: STOP, never delete
    assert "instances stop c" in called and "instances stop w" in called and "delete" not in called


def test_two_launches_at_once_cannot_both_take_the_headroom_or_an_episode(registry, scored, tmp_path):
    """Both were planned against the same ledger; `launching` checked only the name."""
    ledger = tmp_path / "ledger.json"
    files = {}
    for stage, view in (("x", "nl"), ("y", "2d"), ("z", "nl")):
        p = plan(registry, scored, stage=stage, view=view, total_cap_usd=200, ledger={"stages": {}},
                 models=["fable52"], out_dir=tmp_path / stage)
        assert p["problems"] == []  # each fits alone under $200 ($85, $170, $85)
        files[stage] = tmp_path / stage / "stage.json"
        files[stage].write_text(json.dumps({k: v for k, v in p.items() if k != "config"}))
    assert full.main(["ledger", "launching", "--stage-json", str(files["x"]), "--ledger", str(ledger)]) == 0
    with pytest.raises(SystemExit, match="above the run total cap"):
        full.main(["ledger", "launching", "--stage-json", str(files["y"]), "--ledger", str(ledger)])
    with pytest.raises(SystemExit, match="started by another stage since the plan"):
        full.main(["ledger", "launching", "--stage-json", str(files["z"]), "--ledger", str(ledger)])
    assert list(json.loads(ledger.read_text())["stages"]) == ["r3full-x-nl"]

    # A launch that failed before its coordinator started is cleared by name, and only then.
    with pytest.raises(SystemExit, match="only a failed launch"):
        full.main(["ledger", "abandon", "r3full-y-2d", "--ledger", str(ledger)])
    assert full.main(["ledger", "abandon", "r3full-x-nl", "--ledger", str(ledger)]) == 0
    after = json.loads(ledger.read_text())
    assert after["stages"] == {} and after["abandoned"][0]["run_id"] == "r3full-x-nl"
    assert full.main(["ledger", "launching", "--stage-json", str(files["z"]), "--ledger", str(ledger)]) == 0
    assert full.main(["ledger", "launched", "--stage-json", str(files["z"]), "--ledger", str(ledger)]) == 0
    with pytest.raises(SystemExit, match="only a failed launch"):
        full.main(["ledger", "abandon", "r3full-z-nl", "--ledger", str(ledger)])


# --------------------------------------------------------------------------- #
# REAL mode against a fake gcloud: the gates must stop the launch before any VM
# --------------------------------------------------------------------------- #
def _real_launch(tmp_path: Path, scored: Path, registry: dict, **env_over) -> tuple[subprocess.CompletedProcess, list[str]]:
    """launch_r3_full.sh launch, NOT a dry run. gcloud (and sleep) are fakes on PATH;
    the fake gcloud logs every call and answers the reads a launch makes."""
    box = tmp_path / env_over.pop("box", "box")
    (box / "bin").mkdir(parents=True)
    log = box / "gcloud.log"
    (box / "bin" / "gcloud").write_text(f"""#!/usr/bin/env bash
echo "$*" | tr "\\n" " " >> "{log}"; echo >> "{log}"
[[ -t 0 ]] || cat >/dev/null
case "$*" in
  *"cat ~/MultiNet-v2.0/.deployed_sha"*) git -C "{REPO}" rev-parse HEAD ;;
  *"sha256sum ~/MultiNet-v2.0/scripts/distributed_run_pipeline.py"*) git -C "{REPO}" show HEAD:scripts/distributed_run_pipeline.py | sha256sum ;;
  *"setup_mujoco3d.sh"*) echo "mujoco3d-ok fake" ;;
  *"networkInterfaces[0].networkIP"*) echo 10.0.0.2 ;;
  *"value(disks[].source)"*) echo zones/x/disks/d ;;
esac
exit 0
""")
    (box / "bin" / "sleep").write_text("#!/usr/bin/env bash\nexit 0\n")
    for f in ("gcloud", "sleep"):
        (box / "bin" / f).chmod(0o755)
    reg = box / "models.json"
    reg.write_text(json.dumps(registry))
    env = {k: v for k, v in os.environ.items() if k not in ("MAX_RUN_DURATION", "DIFFICULTY_MAX", "PRESCORED_TASKS",
                                                           "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "ALLOW_DIRTY")}
    env.update({"PATH": f"{box / 'bin'}:{Path(sys.executable).parent}:{os.environ['PATH']}", "PY": sys.executable,
                "RUNS_DIR": str(box / "runs"), "R3_LEDGER": str(box / "ledger.json"), "R3_TOTAL_CAP_USD": "100",
                "MAX_RUN_DURATION": "40h", "R3_ASSIGN_WINDOW": "28h", "DIFFICULTY_MAX": str(DMAX),
                "PRESCORED_TASKS": str(scored), "R3_PRESCORED_SHA": "HEAD", "R3_REGISTRY": str(reg),
                "OPENAI_API_KEY": SECRET, "PYTHONPATH": str(REPO), "ALLOW_DIRTY": "1"})
    env.update(env_over)
    env = {k: v for k, v in env.items() if v is not None}
    r = subprocess.run(["bash", str(REPO / "launch_r3_full.sh"), "launch", "--stage", "g", "--view", "nl",
                        "--models", "astra63", "--mazes", SMALL], capture_output=True, text=True, env=env, cwd=REPO,
                       stdin=subprocess.DEVNULL, timeout=300)
    return r, (log.read_text().splitlines() if log.exists() else [])


def test_real_mode_gates_stop_the_launch_before_any_vm(tmp_path, scored, registry):
    """`( main ) || die` ran launch_distributed's main with errexit off: the credential
    and clean-tree refusals printed and the launch went on to create VMs."""
    # Control: with every gate satisfied this harness does see VM creation.
    ok, calls = _real_launch(tmp_path, scored, registry, box="ok")
    assert ok.returncode == 0, ok.stdout[-1500:] + ok.stderr[-1500:]
    creates = [c for c in calls if "instances create" in c]
    assert len(creates) == 2 and all("--max-run-duration=40h" in c for c in creates)
    prepare = next(c for c in calls if "REQUIRE_BUDGET=" in c)
    assert "TOTAL_CAP_USD='6.0'" in prepare and "REQUIRE_BUDGET='1'" in prepare
    assert json.loads((tmp_path / "ok" / "ledger.json").read_text())["stages"]["r3full-g-nl"]["status"] == "launched"
    published = tmp_path / "ok" / "runs" / "r3full-g-nl"
    saved_config = Path(json.loads((published / "stage.json").read_text())["run_config_path"])
    assert saved_config == published / "run_config.json"
    assert json.loads(saved_config.read_text())["models"]["astra63"]["tasks"] == [SMALL]
    assert SECRET not in ok.stdout + ok.stderr + "\n".join(calls)

    empty_index = tmp_path / "empty.index"  # git sees every tracked file as a staged deletion: a dirty tree
    cases = {"dirty": ({"ALLOW_DIRTY": None, "GIT_INDEX_FILE": str(empty_index)}, "committed sha"),
             "nokey": ({"OPENAI_API_KEY": None}, "API key"),
             "nocap": ({"R3_TOTAL_CAP_USD": ""}, "R3_TOTAL_CAP_USD is required")}
    for name, (over, why) in cases.items():
        r, calls = _real_launch(tmp_path, scored, registry, box=name, **over)
        assert r.returncode != 0 and why in r.stderr, (name, r.stderr[-800:])
        assert not [c for c in calls if "instances create" in c], (name, calls)
        assert not (tmp_path / name / "ledger.json").exists(), name  # nothing reserved either


@pytest.mark.parametrize("gate", ["dirty", "nokey", "nobudget"])
def test_launch_distributed_gates_exit_even_where_errexit_is_off(tmp_path, gate):
    """The same gates inside launch_distributed.sh's own main, called the way that
    used to walk past them: in a subshell on the left of ||."""
    log = tmp_path / "gcloud.log"
    fake = tmp_path / "bin" / "gcloud"
    fake.parent.mkdir()
    fake.write_text(f'#!/usr/bin/env bash\necho "$*" >> "{log}"\n[[ -t 0 ]] || cat >/dev/null\nexit 0\n')
    fake.chmod(0o755)
    (tmp_path / "bin" / "sleep").write_text("#!/usr/bin/env bash\nexit 0\n")
    (tmp_path / "bin" / "sleep").chmod(0o755)
    rc = tmp_path / "rc.json"
    rc.write_text(json.dumps(wc.build_run_config("nl", models=["astra63"], mazes=["mix_all"])))
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "ALLOW_DIRTY",
                                                           "TOTAL_CAP_USD", "REQUIRE_BUDGET")}
    env.update({"PATH": f"{fake.parent}:{Path(sys.executable).parent}:{os.environ['PATH']}", "RUN_ID": "gate-test",
                "RUN_CONFIG": str(rc), "MANIFEST": "gridworld/fixtures/manifest.r3.json", "MAX_RUN_DURATION": "1h",
                "DIFFICULTY_MAX": "500000", "RUNS_DIR": str(tmp_path / "runs"), "PYTHONPATH": str(REPO),
                "OPENAI_API_KEY": "k", "ALLOW_DIRTY": "1", "TOTAL_CAP_USD": "5", "REQUIRE_BUDGET": "1"})
    if gate == "dirty":
        env.pop("ALLOW_DIRTY")
        env["GIT_INDEX_FILE"] = str(tmp_path / "empty.index")
    elif gate == "nokey":
        env.pop("OPENAI_API_KEY")
    else:
        env.pop("TOTAL_CAP_USD")
    script = f'set -euo pipefail; cd "{REPO}"; source ./launch_distributed.sh; ( main ) || echo "main refused"'
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=120)
    assert "main refused" in r.stdout, r.stdout[-500:] + r.stderr[-500:]
    assert not log.exists() or "instances create" not in log.read_text()


def test_static_scoring_never_loads_the_live_env():
    """Why SCORING_PATHS may leave out gridworld/custom_env.py: a drawing fix there moves no score."""
    code = ("import json, sys\n"
            "from gridworld.task_spec import TaskSpecification\n"
            "from scorer.scoring import compute_canonical_paths, compute_static_score_artifact\n"
            "spec = TaskSpecification.from_dict({'task_id': 't', 'seed': 0, 'maze': {'dimensions': [5, 5], 'walls': [],"
            " 'start': [1, 1], 'goal': [3, 3]}, 'mechanisms': {}, 'goal': {'type': 'reach_position', 'target': [3, 3]},"
            " 'max_steps': 50})\n"
            "compute_static_score_artifact(spec)\n"
            "sys.exit('gridworld.custom_env' in sys.modules)")
    done = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_failed_cap_change_keeps_the_old_reservation(tmp_path):
    rid = "r3full-demo-nl"
    ledger = tmp_path / "ledger.json"
    stage = {"status": "launched", "episodes": ["nl:astra63:mix_all"], "stage_cap_usd": 10}
    full.save_ledger(ledger, {"stages": {rid: stage}})
    (tmp_path / rid).mkdir()
    (tmp_path / rid / "manifest.json").write_text(json.dumps(
        {"coordinator": {"name": "fake"}, "zone": "fake", "workers": []}))
    fake = tmp_path / "gcloud"
    fake.write_text("#!/bin/sh\nexit 1\n")
    fake.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", PY=sys.executable,
               RUNS_DIR=str(tmp_path), R3_LEDGER=str(ledger), R3_TOTAL_CAP_USD="10")
    result = subprocess.run(["bash", "launch_r3_full.sh", "set-total-cap", rid, "2"],
                            cwd=REPO, env=env, stdin=subprocess.DEVNULL, timeout=20)
    assert result.returncode != 0
    assert full.stage_held_usd(full.load_ledger(ledger)["stages"][rid]) == 10


@pytest.mark.parametrize(("target", "fails", "expected"), [(2, False, 2), (2, True, 10), (16, True, 16)])
def test_cap_update_holds_the_larger_amount_during_ssh(tmp_path, monkeypatch, target, fails, expected):
    ledger = tmp_path / "ledger.json"
    stage = {"status": "launched", "stage_cap_usd": 10}
    full.save_ledger(ledger, {"stages": {"demo": stage}})
    seen = []

    def fake_ssh(cmd, *, check):
        assert cmd[:4] == ["gcloud", "compute", "ssh", "fake"] and check
        assert "--budget-action set-total-cap" in cmd[-1]
        seen.append(full.stage_held_usd(full.load_ledger(ledger)["stages"]["demo"]))
        if fails:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", fake_ssh)
    args = ["ledger", "stage-cap", "demo", str(target), "--ledger", str(ledger), "--total-cap-usd", "20",
            "--coordinator", "fake", "--zone", "test"]
    if fails:
        with pytest.raises(subprocess.CalledProcessError):
            full.main(args)
    else:
        assert full.main(args) == 0
    assert seen == [max(10, target)]
    assert full.stage_held_usd(full.load_ledger(ledger)["stages"]["demo"]) == expected


def test_rejected_launch_cannot_replace_reserved_inputs(tmp_path, scored, registry):
    reg_path = tmp_path / "models.json"
    reg_path.write_text(json.dumps(registry))
    ledger = tmp_path / "ledger.json"
    run = tmp_path / "r3full-demo-nl"
    args = ["plan", "--stage", "demo", "--view", "nl", "--total-cap-usd", "100",
            "--prescored", str(scored), "--prescored-sha", "HEAD", "--difficulty-max", str(DMAX),
            "--registry", str(reg_path), "--out", str(tmp_path), "--ledger", str(ledger),
            "--strict", "--models", "astra63", "--mazes"]
    assert full.main(args + [SMALL]) == 0
    original = (run / "run_config.json").read_bytes()
    stage = (run / "stage.json").read_bytes()
    (run / "run_config.json").write_text("{}")
    with pytest.raises(SystemExit, match="config changed"):
        full.main(["ledger", "launching", "--stage-json", str(run / "stage.json"), "--ledger", str(ledger)])
    (run / "run_config.json").write_bytes(original)
    assert full.main(["ledger", "launching", "--stage-json", str(run / "stage.json"),
                      "--ledger", str(ledger)]) == 0
    assert full.main(args + [SMALL2]) != 0
    assert (run / "run_config.json").read_bytes() == original
    assert (run / "stage.json").read_bytes() == stage
