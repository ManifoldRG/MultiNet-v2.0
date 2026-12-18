"""Central-coordinator distributed execution for ``scripts.run_pipeline``.

The coordinator owns Stage 2 artifacts, the durable work plan, worker state,
uploaded run archives, and final report aggregation. Workers run one Stage 3/4
unit at a time against the same helpers used by the single-process pipeline.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import math
import os
import re
import shutil
import socket
import tarfile
import tempfile
import threading
import time
import traceback

try:  # POSIX-only; used for cross-process locking of the shared state file.
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Optional

from gridworld.render_settings import RenderSettings
from pipeline import episode_metrics
from scorer import compute_runtime_score, load_scorer_config
from scorer.config import ScorerConfig
from scorer.io import stable_hash

from scripts import run_pipeline as pipeline
from scripts.gcs_storage import StorageConfig, gcs_destination, mirror_to_bucket

logger = logging.getLogger(__name__)


DISTRIBUTED_DIR = "distributed"
PLAN_FILENAME = "job_plan.json"
STATE_FILENAME = "job_state.json"
EXPECTED_RUN_FILES = ("episode.json", "run_inputs.json", "run_score.json")
ACTIVE_STATUSES = {"assigned", "running"}

AgentFactory = Callable[[str, dict[str, Any]], tuple[pipeline.Agent, str]]

# --------------------------------------------------------------------------- #
# Budgeted jobs
# --------------------------------------------------------------------------- #
# ``prepare_job(total_cap_usd=...)`` turns a job into a budgeted one (plan and
# state carry a ``budget`` block). The rules, all enforced by the coordinator
# store so they hold across workers and coordinator restarts:
#
# * Every unit has its own hard cap (the model entry's ``spend_cap_usd`` with
#   ``spend_cap_scope: "episode"``): the agent keeps a per-unit ledger and
#   reserves the worst case of its next call, at any worker concurrency.
# * The run total is enforced by reservation. A unit is handed out only while
#   (what every other unit is charged) + (its cap) fits under the total cap. An
#   in-flight unit is charged its full cap, a finished one what it reported, a
#   died one its last report plus the one call it had confirmed. So the total
#   cannot be passed, and no unit is ever cut off half-way by the total cap.
# * A worker confirms with the coordinator before every paid call (a heartbeat
#   carrying its spend and the reserve of the call). No answer: it waits and
#   spends nothing. ``paused``: it waits. ``stop``: the unit ends.
# * Only ``pending`` units are handed out. A unit that failed, went stale, hit
#   its cap or ended in an agent error stays as recorded, with its spend, until
#   an operator requeues it. A worker process that restarts does not get its
#   in-flight units back. A failure also halts assignment until ``resume``.
# * Re-preparing the same job keeps every unit's state; preparing a different
#   job over a budgeted artifacts root is refused.
PAUSE_FILENAME = "PAUSE"
SPEND_LOG_FILENAME = "spend_log.jsonl"
BUDGET_REPORT_FILENAME = "budget_report.json"
PRIOR_ATTEMPTS_DIR = "prior_attempts"
# A running unit's latest per-query checkpoint, shipped by its worker with the
# heartbeat (without the request files): what survives a worker VM that is gone.
PARTIAL_DIR = "partial"
RECOVERED_DIR = "recovered"
WORKER_SPEND_DIR = "spend"
UNIT_SPEND_LOG = "spend.jsonl"
_BUDGET_PROVIDERS = ("claude", "openai")


class BudgetStopped(BaseException):
    """The coordinator no longer holds this unit (or this attempt of it) for this
    worker: stop spending. Not an ``Exception``: the episode runner must not catch
    it and flush an episode into a run directory another attempt may now own."""


def pause_path(artifacts_root: str | Path) -> Path:
    return _distributed_root(artifacts_root) / PAUSE_FILENAME


def _episode_outcome(end_reason: Any) -> str:
    kind = episode_metrics.infra_stop_kind(end_reason)
    if kind is None:
        return "completed"
    # The episode's own cap is an expected stop; anything else (the account's
    # limit, a transport or harness failure) halts assignment for the operator.
    # A cap reached while retrying lost attempts is a transport failure near the
    # cap, not the expected stop: it halts like any other agent error.
    return "cap_hit" if kind == "spend_cap" and "SpendCapReached:" in str(end_reason) else "agent_error"


def _attempt_charge_usd(unit_state: dict[str, Any]) -> float:
    """What the current attempt of a unit holds against the total cap."""
    cap = float(unit_state.get("cap_usd") or 0.0)
    status = unit_state.get("status")
    spend = unit_state.get("spend_usd")
    if status == "pending":
        return 0.0
    if status in ACTIVE_STATUSES or status == "stale":
        # A stale unit's worker may only be cut off and still spending: it can take
        # the unit back, so it holds its full cap until it is requeued or closed.
        return cap
    if status in _TERMINAL_OK_STATUSES:
        return cap if spend is None else float(spend)
    # failed: the last report plus the call that was confirmed but never reported.
    return min(cap, float(spend or 0.0) + float(unit_state.get("inflight_reserve_usd") or 0.0))


def unit_charge_usd(unit_state: dict[str, Any]) -> float:
    prior = sum(float(a.get("charged_usd") or 0.0) for a in unit_state.get("prior_attempts") or [])
    return prior + _attempt_charge_usd(unit_state)


def committed_usd(state: dict[str, Any]) -> float:
    return sum(unit_charge_usd(u) for u in state["units"].values())


def _check_budget_models(run_config: dict[str, Any], total_cap_usd: float) -> None:
    if not math.isfinite(total_cap_usd) or total_cap_usd <= 0:
        raise ValueError(f"total_cap_usd must be positive and finite; got {total_cap_usd!r}")
    for name, cfg in run_config["models"].items():
        provider = str(cfg.get("provider") or "").lower()
        if provider not in _BUDGET_PROVIDERS:
            raise ValueError(f"Budgeted job: model {name!r} provider {provider!r} has no per-episode "
                             f"spend ledger (supported: {_BUDGET_PROVIDERS}).")
        cap = cfg.get("spend_cap_usd")
        if cap is None or not float(cap) > 0:
            raise ValueError(f"Budgeted job: model {name!r} needs a positive spend_cap_usd (the per-episode cap).")
        if cfg.get("spend_cap_scope") != "episode":
            raise ValueError(f"Budgeted job: model {name!r} needs spend_cap_scope 'episode'; without it "
                             "spend_cap_usd is one ledger for the whole worker process.")
        if float(cap) > total_cap_usd:
            raise ValueError(f"Budgeted job: model {name!r} per-episode cap ${float(cap):.2f} is above the "
                             f"total cap ${total_cap_usd:.2f}; no unit of it could ever start.")


def _require_prescored(
    rows: list[dict[str, Any]], manifest_path: Path, artifacts_root: Path, config: ScorerConfig
) -> None:
    """Fail unless every task has a Stage 2 bundle scored for the current maze and
    scorer config, so prepare never starts a solve (minutes to hours per maze)."""
    missing = []
    for row in rows:
        task_dir = artifacts_root / "tasks" / row["task_id"]
        scored, canonical = task_dir / "scored_static.json", task_dir / "canonical_paths.json"
        if not (scored.exists() and canonical.exists()):
            missing.append(f"{row['task_id']}: no bundle")
            continue
        source = pipeline._resolve_source(row, manifest_path)
        spec = pipeline.task_spec_from_payload(json.loads(Path(source).read_text(encoding="utf-8")))
        if _read_json(scored).get("inputs_hash") != pipeline._expected_static_hash(spec, config):
            missing.append(f"{row['task_id']}: bundle was scored for another maze, scorer config or scorer version")
    if missing:
        raise ValueError("require_prescored: static scores missing or stale under "
                         f"{artifacts_root / 'tasks'}: " + "; ".join(missing))

def render_settings_for(
    run_config: dict[str, Any], conditions: Optional[str], prompt_variant: Optional[str] = None
) -> RenderSettings:
    """The run-config's render block, checked against every experiment cell
    before any work (a 3D frame needs an observation that carries images)."""
    render = RenderSettings.from_run_config(run_config)
    if render.backend != "minigrid":
        overlay = run_config.get("experiment_config") or {}
        for _variant, cell in pipeline._condition_configs(
            conditions, prompt_variant=prompt_variant, base_overrides=overlay
        ):
            render.check_observation(cell.observation)
    return render


def _unit_render(unit: dict[str, Any]) -> RenderSettings:
    """The render settings a worker draws ``unit`` with. A 2D unit carries no
    ``render`` block. A 3D unit's label pins the render version it was planned
    under; a worker on other render code would write another run_dir and hash,
    so it refuses before any work."""
    block = unit.get("render")
    render = RenderSettings() if block is None else RenderSettings.from_run_config({"render": block})
    planned = unit.get("backend", "minigrid")
    if render.label != planned:
        raise ValueError(
            f"unit {unit.get('unit_id')} was planned as {planned!r} but this worker renders "
            f"{render.label!r}: render version or settings differ between the plan and this worker's code"
        )
    return render


def _now() -> float:
    return time.time()


def _iso(ts: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(_now() if ts is None else ts))


def _distributed_root(artifacts_root: str | Path) -> Path:
    return Path(artifacts_root) / DISTRIBUTED_DIR


def plan_path(artifacts_root: str | Path) -> Path:
    return _distributed_root(artifacts_root) / PLAN_FILENAME


def state_path(artifacts_root: str | Path) -> Path:
    return _distributed_root(artifacts_root) / STATE_FILENAME


def _uploads_root(artifacts_root: str | Path) -> Path:
    return _distributed_root(artifacts_root) / "uploads"


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        tmp_path.replace(path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _model_label(model_key: str, model_cfg: dict[str, Any]) -> str:
    return pipeline._sanitize(str(model_cfg.get("model") or model_key))


def _model_group(model_key: str, model_cfg: dict[str, Any]) -> str:
    return str(model_cfg.get("group") or _model_label(model_key, model_cfg))


def _unit_id(job_id: str, payload: dict[str, Any]) -> str:
    """Stable identity for one fully resolved distributed unit.

    ``job_id`` supplies the durable job namespace; ``inputs_hash`` carries the
    complete output-affecting identity (episode production plus scoring inputs),
    while ``model_key`` keeps two explicitly declared plan slots distinct even
    if they resolve to the same runtime model recipe. A caller may therefore
    reuse an explicit durable job ID without causing completed work from an
    older resolved config to be mistaken for current work.
    """
    digest = stable_hash(
        {
            "job_id": job_id,
            "model_key": payload["model_key"],
            "inputs_hash": payload["inputs_hash"],
        }
    )
    return f"unit_{digest[:16]}"


def _unit_inputs_hash(
    *,
    episode_inputs_hash: str,
    task_row: dict[str, Any],
    canonical_paths: dict[str, Any],
    scored_static: dict[str, Any],
    scorer_config: ScorerConfig,
    difficulty_max_static_score: float,
) -> str:
    """Hash every output-affecting input of a distributed Stage-3/4 unit.

    ``episode_inputs_hash`` is the canonical local-pipeline recipe used by
    ``run_inputs.json``. The remaining fields cover Stage 4 and aggregate-row
    production, which are also part of a verified unit archive and must not be
    silently reused after their inputs change.
    """
    return stable_hash(
        {
            "schema_version": 1,
            "episode_inputs_hash": episode_inputs_hash,
            "task_row": task_row,
            "canonical_paths_hash": stable_hash(canonical_paths),
            "scored_static_hash": stable_hash(scored_static),
            "scorer_config": scorer_config.to_dict(),
            "difficulty_max_static_score": difficulty_max_static_score,
        }
    )


# Unit statuses that represent completed, paid-for work: preserved across a
# same-job re-prepare so we never re-run them. Everything else is reset.
_TERMINAL_OK_STATUSES = frozenset({"verified", "uploaded"})


def _reset_state_for_rerun(
    existing_state: dict[str, Any], fresh_state: dict[str, Any]
) -> dict[str, Any]:
    """Merge an all-pending ``fresh_state`` onto an existing SAME-job state.

    Keep only terminal-OK units (verified/uploaded) so completed work isn't
    re-run, and reset every other unit (failed/stale/assigned/running/pending)
    to its fresh pending/attempts=0 entry so a re-prepared batch can retry units
    a prior run failed at the attempt cap. New units absent from the old state
    stay pending.
    """
    existing_units = (existing_state or {}).get("units") or {}
    merged_units: dict[str, Any] = {}
    for uid, fresh_unit in fresh_state["units"].items():
        prev = existing_units.get(uid)
        if prev is not None and prev.get("status") in _TERMINAL_OK_STATUSES:
            merged_units[uid] = prev
        else:
            merged_units[uid] = fresh_unit
    merged = dict(existing_state)
    merged["job_id"] = fresh_state["job_id"]
    merged["units"] = merged_units
    merged["updated_at"] = _iso()
    return merged


def _check_cap_change(state: dict[str, Any], cap: float) -> None:
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError(f"total cap must be positive and finite; got {cap!r}")
    committed = committed_usd(state)
    if committed > cap + 1e-9:  # same tolerance as assignment
        raise ValueError(f"Cannot lower the cap to ${cap:.2f} with ${committed:.2f} already committed.")


def _keep_state_for_budget(existing_state: dict[str, Any], fresh_state: dict[str, Any]) -> dict[str, Any]:
    """Same budgeted job prepared again: every known unit keeps its state (a died
    or in-flight unit is paid work and is never handed out again by a prepare);
    a changed set of units needs a new artifacts root. The total cap comes from this
    prepare; the assign deadline stays the first one (the VMs' run-duration floor
    did not move, so a later prepare must not push the last start out)."""
    if existing_state.get("budget") is None or existing_state["units"].keys() != fresh_state["units"].keys():
        raise RuntimeError("Budgeted prepare cannot replace the unit set. Use a new artifacts root.")
    _check_cap_change(existing_state, fresh_state["budget"]["total_cap_usd"])
    merged = dict(existing_state)
    budget = dict(existing_state["budget"])
    budget["total_cap_usd"] = fresh_state["budget"]["total_cap_usd"]
    if budget.get("assign_deadline") is None:
        budget["assign_deadline"] = fresh_state["budget"]["assign_deadline"]
    budget["events"] = list(budget.get("events") or []) + [
        {"at": _iso(), "event": "re-prepared", "total_cap_usd": budget["total_cap_usd"]}
    ]
    merged["budget"] = budget
    merged["updated_at"] = _iso()
    return merged


def _order_units_lpt(units: list[dict[str, Any]],
                     static_by_task: dict[str, Any]) -> list[dict[str, Any]]:
    """Longest-processing-time-first ordering of units. Keyed on the maze's ``max_steps``
    (the 3x-BFS step cap = worst-case episode length) with a static ``optimal_steps``
    fallback; descending, stable. The coordinator assigns in plan order, so the longest
    mazes claim concurrency slots first and the fast mazes fill the tail — minimizing
    batch makespan when episodes are long sequential chains."""
    def _length(unit: dict[str, Any]) -> int:
        payload = unit.get("task_payload") or {}
        ms = payload.get("max_steps")
        if ms is not None:
            return int(ms)
        return int((static_by_task.get(unit["task_id"]) or {}).get("optimal_steps", 0) or 0)

    return sorted(units, key=_length, reverse=True)


def prepare_job(
    *,
    run_config_path: str | Path,
    manifest_path: str | Path,
    seeds: list[int],
    conditions: Optional[str],
    artifacts_root: str | Path,
    run_set_id: str,
    prompt_variant: Optional[str] = None,
    difficulty_max_static_score: Optional[float] = None,
    force: bool = False,
    job_id: Optional[str] = None,
    scorer_config: Optional[ScorerConfig] = None,
    total_cap_usd: Optional[float] = None,
    assign_window_seconds: Optional[float] = None,
    assign_deadline_epoch: Optional[float] = None,
    require_prescored: bool = False,
    check_agents: bool = False,
) -> dict[str, Any]:
    """Resolve a run-config, run/reuse Stage 2, and write plan/state files.

    ``total_cap_usd`` makes the job a budgeted one (see "Budgeted jobs" above).
    ``require_prescored`` fails instead of static-scoring a task. ``check_agents``
    builds each API model's agent (no network) so a bad entry fails here."""
    run_config_path = Path(run_config_path)
    manifest_path = Path(manifest_path)
    artifacts_root = Path(artifacts_root)
    config = scorer_config or load_scorer_config()
    run_config = pipeline.load_run_config(run_config_path)
    if check_agents:
        pipeline.check_agent_construction(run_config)
    budgeted = total_cap_usd is not None
    if budgeted:
        _check_budget_models(run_config, float(total_cap_usd))
    render = render_settings_for(run_config, conditions, prompt_variant)
    pipeline.check_run_config_expectations(run_config, manifest_path, conditions)
    catalog = pipeline.load_manifest(manifest_path)
    prompt_variants = pipeline.condition_variant_names(conditions)
    if prompt_variant is not None:
        if prompt_variant not in prompt_variants:
            raise ValueError(
                f"Unknown prompt variant {prompt_variant!r} for --conditions {conditions!r}; "
                f"available: {prompt_variants}."
            )
        prompt_variants = [prompt_variant]

    # Resolve the fully-composed ExperimentConfig once per (conditions, variant)
    # so every unit for that variant embeds the exact same resolved config,
    # including any top-level experiment_config overlay from the run-config.
    exp_overlay = run_config.get("experiment_config") or {}
    variant_configs: dict[str, Any] = {
        name: cfg.to_dict()
        for name, cfg in pipeline._condition_configs(conditions, base_overrides=exp_overlay)
    }

    model_plans: list[tuple[str, str, str, dict[str, Any], list[dict[str, Any]]]] = []
    models: dict[str, dict[str, Any]] = {}
    union: dict[str, dict[str, Any]] = {}
    for model_key, model_cfg in run_config["models"].items():
        entries = model_cfg.get("tasks") or model_cfg.get("runs") or []
        if not entries:
            raise ValueError(f"Model {model_key!r} lists no tasks/runs.")
        rows = pipeline.resolve_task_rows(entries, catalog, manifest_path)
        model_id = _model_label(model_key, model_cfg)
        group = _model_group(model_key, model_cfg)
        model_plans.append((model_key, model_id, group, model_cfg, rows))
        models[model_key] = {
            "model_key": model_key,
            "model_id": model_id,
            "model_group": group,
            "provider": model_cfg.get("provider"),
            "model": model_cfg.get("model"),
            "worker_count": model_cfg.get("worker_count"),
            "hardware_profile": model_cfg.get("hardware_profile"),
            "worker_tags": _as_list(model_cfg.get("worker_tags")),
            "max_in_flight": model_cfg.get("max_in_flight"),
            "task_ids": [r["task_id"] for r in rows],
        }
        for row in rows:
            union.setdefault(row["task_id"], row)

    union_rows = list(union.values())
    if require_prescored:
        if force:
            raise ValueError("require_prescored and force cannot be combined (force re-scores every task).")
        _require_prescored(union_rows, manifest_path, artifacts_root, config)
    static_by_task, difficulty_max = pipeline._score_suite(
        union_rows,
        manifest_path,
        artifacts_root,
        config,
        force,
        difficulty_max_static_score=difficulty_max_static_score,
        write_summary=False,
    )

    if job_id is None:
        job_digest = stable_hash(
            {
                # Strip the top-level ``phase`` provenance block (Task B3) before
                # hashing: it labels the two-tier pass but is NOT a generation
                # input, so a re-labeled phase must not churn job_id/unit_id and
                # orphan already-paid units. The cap change (max_tokens) already
                # differentiates the phases via each unit's episode_inputs_hash.
                "run_config": {k: v for k, v in run_config.items() if k != "phase"},
                "manifest_path": Path(manifest_path).as_posix(),
                "seeds": [int(s) for s in seeds],
                "conditions": conditions,
                "run_set_id": run_set_id,
                "pipeline_version": pipeline.PIPELINE_VERSION,
            }
        )
        job_id = f"job_{job_digest[:12]}"

    units: list[dict[str, Any]] = []
    for model_key, model_id, group, model_cfg, rows in model_plans:
        for row in rows:
            task_id = row["task_id"]
            if not static_by_task[task_id].get("is_beatable", True):
                continue
            source = pipeline._resolve_source(row, manifest_path)
            source_payload = json.loads(source.read_text(encoding="utf-8"))
            canonical_paths = _read_json(
                artifacts_root / "tasks" / task_id / "canonical_paths.json"
            )
            runtime_spec = pipeline._runtime_capped_spec(
                pipeline.task_spec_from_payload(source_payload), canonical_paths
            )
            for seed in seeds:
                for variant in prompt_variants:
                    run_rel = (
                        Path("runs")
                        / task_id
                        / render.label
                        / model_id
                        / f"seed_{int(seed)}"
                        / variant
                    )
                    unit = {
                        "job_id": job_id,
                        "model_key": model_key,
                        "model_id": model_id,
                        "model_group": group,
                        "provider": model_cfg.get("provider"),
                        "model_config": dict(model_cfg),
                        "task_id": task_id,
                        "task_row": dict(row),
                        "task_source_metadata": {
                            "source": row.get("source"),
                            "resolved_source": str(source),
                        },
                        "task_payload": source_payload,
                        "seed": int(seed),
                        "prompt_variant": variant,
                        "condition_set": conditions,
                        "experiment_config": variant_configs[variant],
                        "backend": render.label,
                        "run_dir": run_rel.as_posix(),
                        "expected_files": list(EXPECTED_RUN_FILES),
                        "hardware_profile": model_cfg.get("hardware_profile"),
                        "worker_tags": _as_list(model_cfg.get("worker_tags")),
                        "max_in_flight": model_cfg.get("max_in_flight"),
                    }
                    if render.backend != "minigrid":
                        unit["render"] = dataclasses.asdict(render)
                    if budgeted:
                        unit["spend_cap_usd"] = float(model_cfg["spend_cap_usd"])
                    episode_inputs_hash = pipeline._expected_run_hash(
                        runtime_spec,
                        model_id,
                        int(seed),
                        render.label,
                        condition_set=conditions,
                        prompt_variant=variant,
                        experiment_config=variant_configs[variant],
                        model_config=model_cfg,
                        render=render.provenance(runtime_spec),  # None for 2D
                    )
                    unit["episode_inputs_hash"] = episode_inputs_hash
                    unit["inputs_hash"] = _unit_inputs_hash(
                        episode_inputs_hash=episode_inputs_hash,
                        task_row=dict(row),
                        canonical_paths=canonical_paths,
                        scored_static=static_by_task[task_id],
                        scorer_config=config,
                        difficulty_max_static_score=difficulty_max,
                    )
                    unit["unit_id"] = _unit_id(job_id, unit)
                    units.append(unit)

    # Longest-processing-time-first: the coordinator assigns in plan order, so ordering
    # the long mazes first makes them claim concurrency slots immediately and the fast
    # mazes (empty_room) fill the tail — minimizing batch makespan when episodes are long
    # sequential chains (a hard corridor can grind hundreds of steps).
    units = _order_units_lpt(units, static_by_task)

    plan = {
        "schema_version": "0.1.0",
        "job_id": job_id,
        "created_at": _iso(),
        "pipeline_version": pipeline.PIPELINE_VERSION,
        "run_config_path": str(run_config_path),
        "manifest_path": str(manifest_path),
        "artifacts_root": str(artifacts_root),
        "run_set_id": run_set_id,
        "seeds": [int(s) for s in seeds],
        "conditions": conditions,
        "prompt_variants": prompt_variants,
        "difficulty_max_static_score": difficulty_max,
        "scorer_config": config.to_dict(),
        "models": models,
        "tasks": union_rows,
        "static_by_task": static_by_task,
        "units": units,
    }
    state = {
        "schema_version": "0.1.0",
        "job_id": job_id,
        "created_at": _iso(),
        "updated_at": _iso(),
        "workers": {},
        "units": {
            unit["unit_id"]: {
                "status": "pending",
                "attempts": 0,
                "worker_id": None,
                "updated_at": _iso(),
            }
            for unit in units
        },
    }
    if budgeted:
        plan["budget"] = {"enforced": True}
        for unit in units:
            state["units"][unit["unit_id"]]["cap_usd"] = unit["spend_cap_usd"]
        state["budget"] = {
            "total_cap_usd": float(total_cap_usd),
            # An absolute deadline (the launcher counts it from the instant it starts
            # creating VMs, the same instant their run-duration floor counts from)
            # wins over a window counted from this prepare.
            "assign_deadline": (
                float(assign_deadline_epoch) if assign_deadline_epoch is not None
                else None if assign_window_seconds is None else _now() + float(assign_window_seconds)
            ),
            "halted": None,
            "events": [{"at": _iso(), "event": "prepared", "total_cap_usd": float(total_cap_usd)}],
        }

    # Scoring can be slow. Read the latest state only once the plan is ready,
    # under the same lock that protects assignment, heartbeats and uploads.
    store = CoordinatorStore(artifacts_root)
    with store._guard():
        path = state_path(artifacts_root)
        existing = None
        if path.exists():
            try:
                existing = _read_json(path)
            except (json.JSONDecodeError, OSError) as exc:
                if budgeted or (plan_path(artifacts_root).exists() and store.load_plan().get("budget")):
                    raise RuntimeError(f"{path} is unreadable. Refusing to reset paid work.") from exc
        elif plan_path(artifacts_root).exists() and store.load_plan().get("budget"):
            raise RuntimeError(f"Missing budget state at {path}. Restore it before preparing again.")
        if existing is not None:
            if budgeted:
                if existing.get("job_id") != job_id:
                    raise RuntimeError("A budgeted prepare never replaces a job's state. Use a new artifacts root.")
                state = _keep_state_for_budget(existing, state)
            elif existing.get("budget") is not None:
                raise RuntimeError(f"{path} belongs to a budgeted job. Prepare it with --total-cap-usd.")
            elif existing.get("job_id") == job_id:
                state = _reset_state_for_rerun(existing, state)
        _uploads_root(artifacts_root).mkdir(parents=True, exist_ok=True)
        pipeline._write_suite_summary(artifacts_root, static_by_task, difficulty_max)
        _write_json_atomic(plan_path(artifacts_root), plan)
        _write_json_atomic(path, state)
    return plan


class CoordinatorStore:
    """Durable coordinator state backed by JSON files under artifacts_root."""

    # Statuses a unit can be (re)handed out from. "failed"/"stale" units are
    # retried so a transient worker/upload failure does not strand a paid unit;
    # the attempt cap stops a poison unit from re-spending tokens forever.
    REASSIGNABLE_STATUSES = frozenset({"pending", "stale", "failed"})

    def __init__(
        self,
        artifacts_root: str | Path,
        stale_after_seconds: float = 300.0,
        storage: Optional[StorageConfig] = None,
        max_unit_attempts: int = 3,
    ):
        self.artifacts_root = Path(artifacts_root)
        self.stale_after_seconds = float(stale_after_seconds)
        self.storage = storage
        self.max_unit_attempts = int(max_unit_attempts)
        self._lock = threading.RLock()
        self._lock_path = state_path(self.artifacts_root).with_name(STATE_FILENAME + ".lock")

    @contextlib.contextmanager
    def _guard(self):
        """Serialise a load-modify-save against both other threads (RLock) and
        other processes (an exclusive ``flock`` on a sidecar lock file).

        ``coordinator-serve`` and ``coordinator-run-api-client`` are separate
        processes that both read-modify-write ``job_state.json``; the in-process
        RLock alone cannot stop one from clobbering the other's just-written
        assignment (a lost update that re-runs a paid unit). The methods never
        nest ``_guard``, so a single exclusive lock is deadlock-free.
        """
        with self._lock:
            if fcntl is None:
                yield
                return
            self._lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock_file = open(self._lock_path, "w")
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX)
                yield
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)
                lock_file.close()

    def load_plan(self) -> dict[str, Any]:
        path = plan_path(self.artifacts_root)
        if not path.exists():
            raise FileNotFoundError(f"Distributed job plan not found: {path}")
        return _read_json(path)

    def load_state(self) -> dict[str, Any]:
        path = state_path(self.artifacts_root)
        if path.exists():
            return _read_json(path)
        plan = self.load_plan()
        if plan.get("budget"):
            raise RuntimeError(f"Missing budget state at {path}. Refusing to reset paid work.")
        state = {
            "schema_version": "0.1.0",
            "job_id": plan["job_id"],
            "created_at": _iso(),
            "updated_at": _iso(),
            "workers": {},
            "units": {
                unit["unit_id"]: {
                    "status": "pending",
                    "attempts": 0,
                    "worker_id": None,
                    "updated_at": _iso(),
                }
                for unit in plan["units"]
            },
        }
        self.save_state(state)
        return state

    def save_state(self, state: dict[str, Any]) -> None:
        state["updated_at"] = _iso()
        _write_json_atomic(state_path(self.artifacts_root), state)

    def register(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._guard():
            state = self.load_state()
            worker_id = payload.get("worker_id") or f"worker_{uuid.uuid4().hex[:12]}"
            worker = state["workers"].get(worker_id, {})
            worker.update(
                {
                    "worker_id": worker_id,
                    "capabilities": dict(payload.get("capabilities") or {}),
                    "hostname": payload.get("hostname") or socket.gethostname(),
                    "registered_at": worker.get("registered_at") or _iso(),
                    "heartbeat_at": _now(),
                    "status": "idle",
                }
            )
            state["workers"][worker_id] = worker
            if state.get("budget") is not None:
                # A registering worker is a new process: whatever this worker id still
                # held died with the old one. Record it; never hand it back.
                for unit_id, unit_state in state["units"].items():
                    held = unit_state.get("worker_id") == worker_id and unit_state.get("status") in ACTIVE_STATUSES
                    lost = unit_state.get("status") == "stale" and unit_state.get("previous_worker_id") == worker_id
                    if held or lost:
                        self._mark_died(state, unit_id, worker_id, "worker process restarted while the unit was in flight")
            self.save_state(state)
            return {"worker_id": worker_id, "job_id": state["job_id"]}

    def assign(self, worker_id: str, capabilities: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        with self._guard():
            plan = self.load_plan()
            state = self.load_state()
            if worker_id not in state["workers"]:
                state["workers"][worker_id] = {
                    "worker_id": worker_id,
                    "registered_at": _iso(),
                    "hostname": socket.gethostname(),
                    "capabilities": {},
                }
            worker = state["workers"][worker_id]
            if capabilities:
                worker["capabilities"] = dict(capabilities)
            worker["heartbeat_at"] = _now()
            worker["status"] = "polling"
            self._mark_stale(plan, state)

            # A worker may hold up to its declared concurrency in active units at once
            # (served-vLLM workers run many episodes in parallel so the server batches
            # their prefills). Re-return an already-active unit ONLY when the worker is
            # at its limit — a fresh assign call below its limit falls through and hands
            # out a new *distinct* unit. worker_concurrency defaults to 1, preserving the
            # original serial one-unit-per-worker behaviour exactly.
            active_units = [
                unit for unit in plan["units"]
                if state["units"][unit["unit_id"]].get("worker_id") == worker_id
                and state["units"][unit["unit_id"]].get("status") in ACTIVE_STATUSES
            ]
            worker_concurrency = max(
                int((worker.get("capabilities") or {}).get("worker_concurrency") or 1), 1
            )
            budget = state.get("budget")
            if budget is not None:
                # Budgeted: an active unit is never returned a second time (that would
                # start a paid episode again), and nothing new starts while the job is
                # paused, halted or past its assign window.
                hold = self._assign_hold(state)
                if len(active_units) >= worker_concurrency:
                    hold = "worker at its concurrency"
                if hold:
                    worker["status"] = "idle" if not active_units else "running"
                    self.save_state(state)
                    return {"unit": None, "job_id": plan["job_id"], "hold": hold}
                committed = committed_usd(state)
            elif active_units and len(active_units) >= worker_concurrency:
                self.save_state(state)
                return {"unit": self._unit_payload(plan, active_units[0]), "job_id": plan["job_id"]}

            over_budget = 0
            for unit in plan["units"]:
                unit_state = state["units"][unit["unit_id"]]
                if budget is not None:
                    if unit_state.get("status") != "pending":
                        continue  # failed/stale/capped units wait for an operator requeue
                elif unit_state.get("status") not in self.REASSIGNABLE_STATUSES:
                    continue
                elif int(unit_state.get("attempts", 0)) >= self.max_unit_attempts:
                    continue  # attempt cap reached -> leave terminal, report at finalize
                if not self._unit_matches_worker(unit, worker):
                    continue
                if not self._below_max_in_flight(unit, state, plan):
                    continue
                if budget is not None:
                    if committed + float(unit_state.get("cap_usd") or 0.0) > float(budget["total_cap_usd"]) + 1e-9:
                        over_budget += 1
                        continue  # its cap does not fit under the total; a cheaper unit may
                    # Names this attempt: every confirm, heartbeat, upload and fail of the
                    # unit must carry it, so an earlier attempt that is still alive
                    # somewhere is told to stop instead of passing for this one.
                    unit_state.update({"spend_usd": None, "inflight_reserve_usd": 0.0,
                                       "attempt_token": uuid.uuid4().hex[:16]})
                    for key in ("outcome", "end_reason", "failure_reason"):
                        unit_state.pop(key, None)
                unit_state.update(
                    {
                        "status": "assigned",
                        "worker_id": worker_id,
                        "assigned_at": _iso(),
                        "heartbeat_at": _now(),
                        "attempts": int(unit_state.get("attempts", 0)) + 1,
                        "updated_at": _iso(),
                    }
                )
                worker["status"] = "assigned"
                worker["current_unit_id"] = unit["unit_id"]
                self.save_state(state)
                payload = self._unit_payload(plan, unit)
                if budget is not None:
                    payload["budget"] = {"cap_usd": unit_state.get("cap_usd"), "attempt": unit_state["attempt_token"]}
                    # A requeued unit runs again from its first step, whatever the worker kept.
                    payload["force_rerun"] = bool(unit_state.get("prior_attempts"))
                return {"unit": payload, "job_id": plan["job_id"]}

            worker["status"] = "idle"
            worker.pop("current_unit_id", None)
            self.save_state(state)
            if over_budget:
                return {"unit": None, "job_id": plan["job_id"],
                        "hold": f"total cap: {over_budget} pending unit(s) do not fit under it"}
            return {"unit": None, "job_id": plan["job_id"]}

    def heartbeat(
        self,
        worker_id: str,
        unit_id: Optional[str] = None,
        progress: Optional[int] = None,
        spend_usd: Optional[float] = None,
        reserve_usd: Optional[float] = None,
        attempt: Optional[str] = None,
    ) -> dict[str, Any]:
        """Liveness, progress and (budgeted jobs) the unit's spend so far plus the
        reserve of the call it is about to make. The answer tells a budgeted worker
        whether it may spend: ``paused`` (wait) or ``stop`` (the unit, or this
        attempt of it, is not its)."""
        with self._guard():
            state = self.load_state()
            budget = state.get("budget")
            response: dict[str, Any] = {"ok": True}
            if budget is not None and unit_id is not None and unit_id not in state["units"]:
                return {"ok": False, "stop": True, "reason": f"Unknown unit {unit_id}"}
            worker = state["workers"].setdefault(worker_id, {"worker_id": worker_id})
            worker["heartbeat_at"] = _now()
            worker["status"] = "running" if unit_id else "idle"
            if unit_id and unit_id in state["units"]:
                unit_state = state["units"][unit_id]
                owned = unit_state.get("worker_id") == worker_id and unit_state.get("status") in ACTIVE_STATUSES
                this_attempt = budget is None or attempt == unit_state.get("attempt_token")
                owned = owned and this_attempt
                if (
                    budget is not None
                    and not owned
                    and this_attempt
                    and unit_state.get("status") == "stale"
                    and unit_state.get("previous_worker_id") == worker_id
                ):
                    # The worker was only out of contact (a coordinator outage, a
                    # network cut): it held its calls meanwhile and takes the unit back.
                    unit_state.update({"worker_id": worker_id, "reclaimed_at": _iso()})
                    owned = True
                    waiting = [u for u in budget.get("stale_halt_units") or [] if u != unit_id]
                    budget["stale_halt_units"] = waiting
                    if budget.get("halted_by") == "stale" and not waiting:
                        budget["halted"], budget["halted_by"] = None, None
                        budget.setdefault("events", []).append(
                            {"at": _iso(), "event": "halt_lifted", "reason": "every stale unit was taken back by its worker"}
                        )
                if owned:
                    unit_state["status"] = "running"
                    unit_state["heartbeat_at"] = _now()
                    unit_state["updated_at"] = _iso()
                    if progress is not None:
                        # Monotonic: a re-attempt that resets to 0 must not move it backwards.
                        unit_state["progress"] = max(int(unit_state.get("progress", 0)), int(progress))
                    worker["current_unit_id"] = unit_id
                    if budget is not None and spend_usd is not None:
                        before = (unit_state.get("spend_usd"), unit_state.get("inflight_reserve_usd"))
                        unit_state["spend_usd"] = max(float(unit_state.get("spend_usd") or 0.0), float(spend_usd))
                        if reserve_usd is not None:
                            unit_state["inflight_reserve_usd"] = float(reserve_usd)
                        if before != (unit_state["spend_usd"], unit_state.get("inflight_reserve_usd")):
                            self._log_spend(state, unit_id, "heartbeat")
                elif budget is not None:
                    response["stop"] = True
                    response["reason"] = (
                        f"unit {unit_id} is {unit_state.get('status')} and this attempt of it is not held by {worker_id}"
                    )
            if budget is not None:
                response["paused"] = pause_path(self.artifacts_root).exists()
            self.save_state(state)
            return response

    def fail(self, worker_id: str, unit_id: str, reason: str, attempt: Optional[str] = None) -> dict[str, Any]:
        with self._guard():
            state = self.load_state()
            unit_state = state["units"].get(unit_id)
            if unit_state is None:
                raise KeyError(f"Unknown unit_id: {unit_id}")
            if state.get("budget") is not None:
                if not self._holds(unit_state, worker_id, attempt):
                    # e.g. requeued by the operator while this worker was cut off.
                    return {"ok": False, "ignored": f"unit {unit_id} is not held by {worker_id}"}
                self._mark_died(state, unit_id, worker_id, reason)
                self.save_state(state)
                return {"ok": True}
            unit_state.update(
                {
                    "status": "failed",
                    "worker_id": worker_id,
                    "failed_at": _iso(),
                    "failure_reason": reason,
                    "updated_at": _iso(),
                }
            )
            worker = state["workers"].setdefault(worker_id, {"worker_id": worker_id})
            worker["status"] = "failed"
            worker.pop("current_unit_id", None)
            self.save_state(state)
            return {"ok": True}

    def upload(
        self, worker_id: str, unit_id: str, archive_bytes: bytes, spend_usd: Optional[float] = None,
        attempt: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._guard():
            plan = self.load_plan()
            state = self.load_state()
            budget = state.get("budget")
            unit = self._find_unit(plan, unit_id)
            unit_state = state["units"].get(unit_id)
            if unit_state is None:
                raise KeyError(f"Unknown unit_id: {unit_id}")
            if budget is not None and not self._holds(unit_state, worker_id, attempt):
                raise ValueError(
                    f"Unit {unit_id} is {unit_state.get('status')} and this attempt of it is not held by "
                    f"{worker_id}; upload refused."
                )
            if unit_state.get("worker_id") not in (None, worker_id):
                raise ValueError(f"Unit {unit_id} is assigned to {unit_state.get('worker_id')}, not {worker_id}.")
            if budget is not None and spend_usd is not None:
                unit_state["spend_usd"] = max(float(unit_state.get("spend_usd") or 0.0), float(spend_usd))

            archive_path = _uploads_root(self.artifacts_root) / f"{unit_id}.tar.gz"
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            archive_path.write_bytes(archive_bytes)
            unit_state.update(
                {
                    "status": "uploaded",
                    "worker_id": worker_id,
                    "uploaded_at": _iso(),
                    "archive_path": str(archive_path),
                    "updated_at": _iso(),
                }
            )
            try:
                self._verify_and_extract(unit, archive_path)
            except Exception as exc:
                unit_state.update(
                    {
                        "status": "failed",
                        "failure_reason": str(exc),
                        "updated_at": _iso(),
                    }
                )
                if budget is not None:
                    self._halt(state, f"unit {unit_id} upload failed verification: {exc}")
                    self._log_spend(state, unit_id, "upload_rejected")
                self.save_state(state)
                raise

            unit_state.update(
                {
                    "status": "verified",
                    "verified_at": _iso(),
                    "updated_at": _iso(),
                }
            )
            if budget is not None:
                # Record how the episode ended: one that hit its cap or stopped on an
                # agent error is complete as an artifact but is not a finished episode.
                episode = _read_json(self.artifacts_root / unit["run_dir"] / "episode.json")
                outcome = _episode_outcome(episode.get("end_reason"))
                unit_state.update({"outcome": outcome, "end_reason": episode.get("end_reason"),
                                   "inflight_reserve_usd": 0.0})
                if outcome == "agent_error":
                    self._halt(state, f"unit {unit_id} ended with {str(episode.get('end_reason'))[:160]}")
                self._log_spend(state, unit_id, "verified")
            worker = state["workers"].setdefault(worker_id, {"worker_id": worker_id})
            worker["status"] = "idle"
            worker.pop("current_unit_id", None)
            self.save_state(state)
            run_dir = unit["run_dir"]
            run_set_id = plan.get("run_set_id", "")

        # Durable off-box copy happens outside the lock so a slow gsutil call does
        # not block other workers' heartbeats/uploads.
        self._mirror_unit(unit_id, run_dir, run_set_id)
        return {"ok": True, "status": "verified"}

    def _mirror_unit(self, unit_id: str, run_dir: str, run_set_id: str) -> None:
        """Best-effort mirror of a verified run dir to the configured bucket.

        A mirror failure must never lose the (paid) run: the local copy stays and
        the unit is flagged ``gcs_pending`` for a re-push at finalize."""
        if not (self.storage and self.storage.active):
            return
        src = self.artifacts_root / run_dir
        dest = gcs_destination(self.storage.bucket, run_set_id, run_dir)
        try:
            mirror_to_bucket(src, dest, gsutil=self.storage.gsutil)
            result = {"gcs_uri": dest, "gcs_pending": False}
        except Exception as exc:
            logger.error("GCS mirror failed for unit %s -> %s: %s", unit_id, dest, exc)
            result = {"gcs_pending": True, "gcs_error": str(exc)}
        with self._guard():
            state = self.load_state()
            unit_state = state["units"].get(unit_id)
            if unit_state is not None:
                unit_state.update(result)
                unit_state["updated_at"] = _iso()
                self.save_state(state)

    def status(self) -> dict[str, Any]:
        with self._guard():
            plan = self.load_plan()
            state = self.load_state()
            self._mark_stale(plan, state)
            counts: dict[str, int] = {}
            progress_total = 0
            for unit_state in state["units"].values():
                status = str(unit_state.get("status"))
                counts[status] = counts.get(status, 0) + 1
                progress_total += int(unit_state.get("progress", 0))
            self.save_state(state)
            summary = {
                "job_id": plan["job_id"],
                "unit_count": len(plan["units"]),
                "units": counts,
                "worker_count": len(state["workers"]),
                "progress_total": progress_total,
            }
            if state.get("budget") is not None:
                summary["budget"] = self._budget_summary(state)
            return summary

    # ------------------------------------------------------------------ #
    # Budgeted jobs
    # ------------------------------------------------------------------ #
    @staticmethod
    def _holds(unit_state: dict[str, Any], worker_id: str, attempt: Optional[str]) -> bool:
        if attempt != unit_state.get("attempt_token"):
            return False
        if unit_state.get("status") in ACTIVE_STATUSES:
            return unit_state.get("worker_id") == worker_id
        return unit_state.get("status") == "stale" and unit_state.get("previous_worker_id") == worker_id

    def _assign_hold(self, state: dict[str, Any]) -> Optional[str]:
        budget = state["budget"]
        if budget.get("sealed"):
            return f"sealed: the job was closed for good at {budget['sealed']} (finalize)"
        if pause_path(self.artifacts_root).exists():
            return "paused"
        if budget.get("halted"):
            return f"halted: {budget['halted']}"
        deadline = budget.get("assign_deadline")
        if deadline is not None and _now() > float(deadline):
            return "assign window closed"
        return None

    @staticmethod
    def _halt(state: dict[str, Any], reason: str, stale_unit: Optional[str] = None) -> None:
        """Stop assignment until the operator resumes. A halt caused only by units
        going stale is lifted when every one of them is taken back by its worker
        (a coordinator outage, not a failure); any other cause needs ``resume``."""
        budget = state["budget"]
        if stale_unit is not None:
            budget.setdefault("stale_halt_units", []).append(stale_unit)
        only_stale = budget.get("halted_by") == "stale"
        if not budget.get("halted") or (only_stale and stale_unit is None):
            budget["halted"] = reason
            budget["halted_by"] = "stale" if stale_unit is not None else "failure"
            budget.setdefault("events", []).append({"at": _iso(), "event": "halted", "reason": reason})

    def _mark_died(self, state: dict[str, Any], unit_id: str, worker_id: str, reason: str) -> None:
        unit_state = state["units"][unit_id]
        unit_state.update(
            {
                "status": "failed",
                "worker_id": worker_id,
                "failed_at": _iso(),
                "failure_reason": reason,
                "updated_at": _iso(),
            }
        )
        worker = state["workers"].setdefault(worker_id, {"worker_id": worker_id})
        worker.pop("current_unit_id", None)
        self._halt(state, f"unit {unit_id} died: {reason[:160]}")
        self._log_spend(state, unit_id, "died")

    def _budget_summary(self, state: dict[str, Any]) -> dict[str, Any]:
        budget = state["budget"]
        units = state["units"].values()
        spent = sum(
            float(u.get("spend_usd") or 0.0)
            + sum(float(a.get("spend_usd") or 0.0) for a in u.get("prior_attempts") or [])
            for u in units
        )
        committed = committed_usd(state)
        return {
            "total_cap_usd": budget["total_cap_usd"],
            "committed_usd": round(committed, 4),
            "reported_spend_usd": round(spent, 4),
            "headroom_usd": round(float(budget["total_cap_usd"]) - committed, 4),
            "paused": pause_path(self.artifacts_root).exists(),
            "sealed": budget.get("sealed"),
            "halted": budget.get("halted"),
            "assign_deadline": budget.get("assign_deadline"),
            "assign_hold": self._assign_hold(state),
        }

    def _log_spend(self, state: dict[str, Any], unit_id: str, event: str) -> None:
        """Append one line to the coordinator's live spend log."""
        unit_state = state["units"][unit_id]
        row = {
            "t": round(_now(), 1),
            "event": event,
            "unit_id": unit_id,
            "worker_id": unit_state.get("worker_id"),
            "status": unit_state.get("status"),
            "spend_usd": unit_state.get("spend_usd"),
            "inflight_reserve_usd": unit_state.get("inflight_reserve_usd"),
            "cap_usd": unit_state.get("cap_usd"),
            "committed_usd": round(committed_usd(state), 4),
            "total_cap_usd": state["budget"]["total_cap_usd"],
        }
        path = _distributed_root(self.artifacts_root) / SPEND_LOG_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")

    def budget_report(self) -> dict[str, Any]:
        """Every unit with its status, outcome, spend and charge, plus the totals."""
        with self._guard():
            plan = self.load_plan()
            state = self.load_state()
            if state.get("budget") is None:
                raise ValueError("This job has no budget (prepare it with --total-cap-usd).")
            self._mark_stale(plan, state)
            self.save_state(state)
            rows = []
            for unit in plan["units"]:
                unit_state = state["units"][unit["unit_id"]]
                rows.append(
                    {
                        "unit_id": unit["unit_id"],
                        "model_key": unit["model_key"],
                        "task_id": unit["task_id"],
                        "backend": unit.get("backend"),
                        "status": unit_state.get("status"),
                        "outcome": unit_state.get("outcome"),
                        "end_reason": unit_state.get("end_reason"),
                        "failure_reason": unit_state.get("failure_reason"),
                        "worker_id": unit_state.get("worker_id") or unit_state.get("previous_worker_id"),
                        "attempts": unit_state.get("attempts"),
                        "progress": unit_state.get("progress"),
                        "cap_usd": unit_state.get("cap_usd"),
                        "spend_usd": unit_state.get("spend_usd"),
                        "charged_usd": round(unit_charge_usd(unit_state), 4),
                        "prior_attempts": unit_state.get("prior_attempts") or [],
                    }
                )
            return {"job_id": plan["job_id"], "budget": self._budget_summary(state),
                    "events": state["budget"].get("events") or [], "units": rows}

    def set_paused(self, paused: bool) -> dict[str, Any]:
        """Pause: nothing is handed out and every in-flight unit waits before its next
        call. Resume also clears a halt (a failure that stopped assignment)."""
        with self._guard():
            state = self.load_state()
            budget = state.get("budget")
            if budget is None:
                raise ValueError("This job has no budget (prepare it with --total-cap-usd).")
            path = pause_path(self.artifacts_root)
            if budget.get("sealed") and not paused:
                raise ValueError(f"This job was sealed at {budget['sealed']} (finalize): it can never assign again.")
            if paused:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            else:
                path.unlink(missing_ok=True)
                budget.update({"halted": None, "halted_by": None, "stale_halt_units": []})
            budget.setdefault("events", []).append({"at": _iso(), "event": "paused" if paused else "resumed"})
            self.save_state(state)
            return self._budget_summary(state)

    def set_total_cap(self, total_cap_usd: float) -> dict[str, Any]:
        with self._guard():
            state = self.load_state()
            budget = state.get("budget")
            if budget is None:
                raise ValueError("This job has no budget (prepare it with --total-cap-usd).")
            _check_cap_change(state, float(total_cap_usd))
            budget.setdefault("events", []).append(
                {"at": _iso(), "event": "total_cap", "from": budget["total_cap_usd"], "to": float(total_cap_usd)}
            )
            budget["total_cap_usd"] = float(total_cap_usd)
            self.save_state(state)
            return self._budget_summary(state)

    # Verified units an operator may still requeue: the episode did not finish.
    _REQUEUE_OUTCOMES = frozenset({"cap_hit", "agent_error"})

    def requeue(self, unit_id: str) -> dict[str, Any]:
        """The explicit operator action that lets a died, stale, capped or errored
        unit run again, from its first step. What the earlier attempt cost stays
        charged to the total; its files move to distributed/prior_attempts/."""
        with self._guard():
            plan = self.load_plan()
            state = self.load_state()
            if state.get("budget") is None:
                raise ValueError("This job has no budget (prepare it with --total-cap-usd).")
            unit = self._find_unit(plan, unit_id)
            unit_state = state["units"][unit_id]
            status = unit_state.get("status")
            ok = status in {"failed", "stale"} or (
                status in _TERMINAL_OK_STATUSES and unit_state.get("outcome") in self._REQUEUE_OUTCOMES
            )
            if not ok:
                raise ValueError(
                    f"Unit {unit_id} is {status} (outcome {unit_state.get('outcome')}); only a failed, stale, "
                    "capped or agent-error unit can be requeued."
                )
            prior = list(unit_state.get("prior_attempts") or [])
            n = len(prior) + 1
            keep = _distributed_root(self.artifacts_root) / PRIOR_ATTEMPTS_DIR / f"{unit_id}.{n}"
            run_dir = self.artifacts_root / unit["run_dir"]
            archive = _uploads_root(self.artifacts_root) / f"{unit_id}.tar.gz"
            partial = self.partial_path(unit_id)
            if run_dir.exists() or archive.exists() or partial.exists():
                keep.mkdir(parents=True, exist_ok=True)
                if partial.exists():
                    partial.replace(keep / partial.name)
                if run_dir.exists():
                    run_dir.replace(keep / "run")
                if archive.exists():
                    archive.replace(keep / archive.name)
            prior.append(
                {
                    "attempt": n,
                    "status": status,
                    "outcome": unit_state.get("outcome"),
                    "end_reason": unit_state.get("end_reason"),
                    "failure_reason": unit_state.get("failure_reason"),
                    "worker_id": unit_state.get("worker_id") or unit_state.get("previous_worker_id"),
                    "spend_usd": unit_state.get("spend_usd"),
                    "charged_usd": round(_attempt_charge_usd(unit_state), 4),
                    "requeued_at": _iso(),
                }
            )
            state["units"][unit_id] = {
                "status": "pending",
                "attempts": int(unit_state.get("attempts", 0)),
                "worker_id": None,
                "cap_usd": unit_state.get("cap_usd"),
                "prior_attempts": prior,
                "updated_at": _iso(),
            }
            state["budget"].setdefault("events", []).append({"at": _iso(), "event": "requeued", "unit_id": unit_id})
            self.save_state(state)
            return {"unit_id": unit_id, "prior_attempts": prior, "budget": self._budget_summary(state)}

    def seal(self) -> dict[str, Any]:
        """Close the job for good, for finalize: nothing is ever assigned again, so a
        unit still pending is truly not started and a later job may run it. Refused
        while a unit is in flight or stale (a stale unit's worker may be alive and
        take it back): let it end, or ``close`` / ``requeue`` it first."""
        with self._guard():
            plan = self.load_plan()
            state = self.load_state()
            budget = state.get("budget")
            if budget is None:
                raise ValueError("This job has no budget (prepare it with --total-cap-usd).")
            self._mark_stale(plan, state)
            live = {uid: u.get("status") for uid, u in state["units"].items()
                    if u.get("status") in ACTIVE_STATUSES or u.get("status") == "stale"}
            if live:
                self.save_state(state)
                raise ValueError(f"{len(live)} unit(s) are in flight or stale and may still spend: {live}. Not sealed.")
            if not budget.get("sealed"):
                budget["sealed"] = _iso()
                budget.setdefault("events", []).append({"at": budget["sealed"], "event": "sealed"})
            path = pause_path(self.artifacts_root)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            self.save_state(state)
            return self._budget_summary(state)

    def close(self, unit_id: str) -> dict[str, Any]:
        """The operator's statement that a stale unit's worker is gone: the unit
        becomes failed, charged what it reported plus the call it had confirmed.
        If that attempt is alive after all, its next confirm is answered ``stop``."""
        with self._guard():
            state = self.load_state()
            if state.get("budget") is None:
                raise ValueError("This job has no budget (prepare it with --total-cap-usd).")
            unit_state = state["units"].get(unit_id)
            if unit_state is None or unit_state.get("status") != "stale":
                raise ValueError(f"Unit {unit_id} is not stale; only a stale unit can be closed.")
            unit_state.update({"status": "failed", "worker_id": unit_state.get("previous_worker_id"),
                               "failed_at": _iso(), "failure_reason": "closed by the operator while stale",
                               "attempt_token": None, "updated_at": _iso()})
            state["budget"].setdefault("events", []).append({"at": _iso(), "event": "closed", "unit_id": unit_id})
            self._log_spend(state, unit_id, "closed")
            self.save_state(state)
            return {"unit_id": unit_id, "budget": self._budget_summary(state)}

    def _mark_stale(self, plan: dict[str, Any], state: dict[str, Any]) -> None:
        now = _now()
        for unit in plan["units"]:
            unit_state = state["units"][unit["unit_id"]]
            if unit_state.get("status") not in ACTIVE_STATUSES:
                continue
            heartbeat_at = float(unit_state.get("heartbeat_at") or 0)
            if now - heartbeat_at <= self.stale_after_seconds:
                continue
            unit_state.update(
                {
                    "status": "stale",
                    "previous_worker_id": unit_state.get("worker_id"),
                    "worker_id": None,
                    "stale_at": _iso(),
                    "updated_at": _iso(),
                }
            )
            if state.get("budget") is not None:
                self._halt(
                    state,
                    f"unit {unit['unit_id']} went stale (no heartbeat from its worker for {self.stale_after_seconds:.0f}s). "
                    "If its worker is alive it takes the unit back and this halt lifts by itself; if the worker is "
                    "gone, `close` (keep what it spent) or `requeue` the unit, then `resume`.",
                    stale_unit=unit["unit_id"],
                )
                self._log_spend(state, unit["unit_id"], "stale")

    def _active_unit_for_worker(
        self,
        plan: dict[str, Any],
        state: dict[str, Any],
        worker_id: str,
    ) -> Optional[dict[str, Any]]:
        for unit in plan["units"]:
            unit_state = state["units"][unit["unit_id"]]
            if unit_state.get("worker_id") == worker_id and unit_state.get("status") in ACTIVE_STATUSES:
                return unit
        return None

    def _unit_matches_worker(self, unit: dict[str, Any], worker: dict[str, Any]) -> bool:
        caps = worker.get("capabilities") or {}
        worker_groups = _as_list(caps.get("model_groups") or caps.get("model_group") or caps.get("groups"))
        if unit.get("model_group") and unit.get("model_group") not in worker_groups:
            return False
        required_profile = unit.get("hardware_profile")
        if required_profile and caps.get("hardware_profile") != required_profile:
            return False
        required_tags = set(_as_list(unit.get("worker_tags")))
        worker_tags = set(_as_list(caps.get("worker_tags") or caps.get("tags")))
        if required_tags and not required_tags.issubset(worker_tags):
            return False
        return True

    def _below_max_in_flight(
        self,
        unit: dict[str, Any],
        state: dict[str, Any],
        plan: dict[str, Any],
    ) -> bool:
        raw_limit = unit.get("max_in_flight")
        if raw_limit in (None, ""):
            return True
        limit = int(raw_limit)
        if limit <= 0:
            return False
        unit_by_id = {u["unit_id"]: u for u in plan["units"]}
        active = 0
        for unit_id, unit_state in state["units"].items():
            if unit_state.get("status") not in ACTIVE_STATUSES:
                continue
            other = unit_by_id.get(unit_id)
            if other and other.get("model_group") == unit.get("model_group"):
                active += 1
        return active < limit

    def partial_path(self, unit_id: str) -> Path:
        return _distributed_root(self.artifacts_root) / PARTIAL_DIR / f"{unit_id}.checkpoint.json"

    def partial(self, worker_id: str, unit_id: str, body: bytes, attempt: Optional[str] = None) -> dict[str, Any]:
        """Keep the latest checkpoint a worker shipped for a unit it is running."""
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", unit_id):
            raise ValueError(f"bad unit id {unit_id!r}")
        json.loads(body)  # a torn or foreign payload never replaces a good checkpoint
        with self._guard():
            state = self.load_state()
            unit = state["units"].get(unit_id)
            if unit is None or (state.get("budget") is not None and not self._holds(unit, worker_id, attempt)):
                raise ValueError(f"Checkpoint refused for {unit_id}: this attempt is no longer active.")
            path = self.partial_path(unit_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(body)
            os.replace(tmp, path)
        return {"ok": True, "bytes": len(body)}

    def recover(self, unit_id: str, checkpoint: Optional[Path] = None) -> dict[str, Any]:
        """Write the episode directory of a killed unit from its checkpoint (the
        one its worker shipped, unless another is named) under
        distributed/recovered/. Calls no model and changes no unit state."""
        plan = _read_json(plan_path(self.artifacts_root))
        unit = next((u for u in plan["units"] if u["unit_id"] == unit_id), None)
        if unit is None:
            raise ValueError(f"Unknown unit {unit_id}.")
        checkpoint = Path(checkpoint) if checkpoint else self.partial_path(unit_id)
        if not checkpoint.is_file():
            raise ValueError(f"No checkpoint for unit {unit_id} at {checkpoint}.")
        payload = self._unit_payload(plan, unit)
        payload.pop("budget", None)
        out_root = _distributed_root(self.artifacts_root) / RECOVERED_DIR

        def no_model(*_a: Any, **_k: Any) -> tuple[Any, None]:
            def refuse(_messages: Any) -> str:
                raise RuntimeError("recovery never calls the model")
            return refuse, None

        run_assigned_unit(payload, artifacts_root=out_root, agent_factory=no_model, force=True, recover_from=checkpoint)
        run_dir = out_root / unit["run_dir"]
        episode = _read_json(run_dir / "episode.json")
        return {"unit_id": unit_id, "run_dir": str(run_dir), "steps_used": episode.get("steps_used"),
                "query_count": episode.get("query_count"), "end_reason": episode.get("end_reason")}

    def _unit_payload(self, plan: dict[str, Any], unit: dict[str, Any]) -> dict[str, Any]:
        task_id = unit["task_id"]
        task_dir = self.artifacts_root / "tasks" / task_id
        payload = dict(unit)
        payload["scorer_config"] = plan["scorer_config"]
        payload["difficulty_max_static_score"] = plan["difficulty_max_static_score"]
        payload["task_artifacts"] = {
            "canonical_paths": _read_json(task_dir / "canonical_paths.json"),
            "scored_static": _read_json(task_dir / "scored_static.json"),
            "task_payload": unit["task_payload"],
        }
        return payload

    def _find_unit(self, plan: dict[str, Any], unit_id: str) -> dict[str, Any]:
        for unit in plan["units"]:
            if unit["unit_id"] == unit_id:
                return unit
        raise KeyError(f"Unknown unit_id: {unit_id}")

    def _verify_and_extract(self, unit: dict[str, Any], archive_path: Path) -> None:
        expected = set(unit.get("expected_files") or EXPECTED_RUN_FILES)
        with tarfile.open(archive_path, "r:gz") as tar:
            members = tar.getmembers()
            names = {PurePosixPath(member.name) for member in members if member.isfile()}
            root_names = {path.name for path in names if len(path.parts) == 1}
            missing = expected - root_names
            if missing:
                raise ValueError(f"Archive for {unit['unit_id']} is missing files: {sorted(missing)}")
            for member in members:
                path = PurePosixPath(member.name)
                if member.issym() or member.islnk():
                    raise ValueError(f"Archive contains link member: {member.name}")
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Unsafe archive path: {member.name}")

            dest = self.artifacts_root / unit["run_dir"]
            tmp = dest.parent / f".{dest.name}.{unit['unit_id']}.tmp"
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir(parents=True, exist_ok=True)
            try:
                tar.extractall(tmp)
                json_payloads: dict[str, Any] = {}
                for name in expected:
                    fpath = tmp / name
                    if not fpath.exists():
                        raise ValueError(f"Extracted archive missing {name}")
                    # A present-but-truncated JSON file would otherwise pass
                    # verification and crash finalize; reject it here so the unit
                    # is retried instead.
                    if name.endswith(".json"):
                        try:
                            json_payloads[name] = json.loads(
                                fpath.read_text(encoding="utf-8")
                            )
                        except (ValueError, OSError) as exc:
                            raise ValueError(f"Extracted {name} is not valid JSON: {exc}") from exc
                expected_episode_hash = unit.get("episode_inputs_hash")
                if expected_episode_hash is not None:
                    sidecar = json_payloads.get("run_inputs.json")
                    actual_episode_hash = (
                        sidecar.get("inputs_hash")
                        if isinstance(sidecar, dict)
                        else None
                    )
                    if actual_episode_hash != expected_episode_hash:
                        raise ValueError(
                            f"Archive for {unit['unit_id']} has run_inputs.json "
                            "inputs_hash mismatch: "
                            f"expected {expected_episode_hash}, got {actual_episode_hash}"
                        )
                if dest.exists():
                    shutil.rmtree(dest)
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp.replace(dest)
            finally:
                if tmp.exists():
                    shutil.rmtree(tmp)


class CoordinatorClient:
    def __init__(self, base_url: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)

    def register(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._json("POST", "/register", payload)

    def assign(self, worker_id: str, capabilities: dict[str, Any]) -> dict[str, Any]:
        return self._json("POST", "/assign", {"worker_id": worker_id, "capabilities": capabilities})

    def heartbeat(
        self,
        worker_id: str,
        unit_id: Optional[str] = None,
        progress: Optional[int] = None,
        spend_usd: Optional[float] = None,
        reserve_usd: Optional[float] = None,
        attempt: Optional[str] = None,
    ) -> dict[str, Any]:
        payload = {"worker_id": worker_id, "unit_id": unit_id, "progress": progress}
        if attempt is not None:
            payload["attempt"] = attempt
        if spend_usd is not None:
            payload["spend_usd"] = spend_usd
        if reserve_usd is not None:
            payload["reserve_usd"] = reserve_usd
        return self._json("POST", "/heartbeat", payload)

    def fail(self, worker_id: str, unit_id: str, reason: str, attempt: Optional[str] = None) -> dict[str, Any]:
        payload = {"worker_id": worker_id, "unit_id": unit_id, "reason": reason}
        if attempt is not None:
            payload["attempt"] = attempt
        return self._json("POST", "/fail", payload)

    def upload(
        self, worker_id: str, unit_id: str, archive_path: Path, spend_usd: Optional[float] = None,
        attempt: Optional[str] = None,
    ) -> dict[str, Any]:
        params = {"worker_id": worker_id, "unit_id": unit_id}
        if attempt is not None:
            params["attempt"] = attempt
        if spend_usd is not None:
            params["spend_usd"] = repr(float(spend_usd))
        query = urllib.parse.urlencode(params)
        req = urllib.request.Request(
            f"{self.base_url}/upload?{query}",
            data=archive_path.read_bytes(),
            headers={"Content-Type": "application/gzip"},
            method="POST",
        )
        return self._open_json(req)

    def partial(self, worker_id: str, unit_id: str, body: bytes, attempt: Optional[str] = None) -> dict[str, Any]:
        params = {"worker_id": worker_id, "unit_id": unit_id}
        if attempt is not None:
            params["attempt"] = attempt
        query = urllib.parse.urlencode(params)
        req = urllib.request.Request(
            f"{self.base_url}/partial?{query}", data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        return self._open_json(req)

    def status(self) -> dict[str, Any]:
        return self._json("GET", "/status", None)

    def budget(self) -> dict[str, Any]:
        return self._json("GET", "/budget", None)

    def _json(self, method: str, path: str, payload: Optional[dict[str, Any]]) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        return self._open_json(req)

    def _open_json(self, req: urllib.request.Request) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Coordinator request failed ({exc.code}): {detail}") from exc
        return json.loads(raw.decode("utf-8"))


def make_coordinator_server(
    artifacts_root: str | Path,
    *,
    host: str = "0.0.0.0",
    port: int = 8765,
    stale_after_seconds: float = 300.0,
    storage: Optional[StorageConfig] = None,
) -> ThreadingHTTPServer:
    store = CoordinatorStore(artifacts_root, stale_after_seconds=stale_after_seconds, storage=storage)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:  # noqa: N802
            try:
                if urllib.parse.urlparse(self.path).path == "/status":
                    self._send_json(200, store.status())
                    return
                if urllib.parse.urlparse(self.path).path == "/budget":
                    self._send_json(200, store.budget_report())
                    return
                self._send_json(404, {"error": "not found"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802
            try:
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/upload":
                    params = urllib.parse.parse_qs(parsed.query)
                    worker_id = (params.get("worker_id") or [""])[0]
                    unit_id = (params.get("unit_id") or [""])[0]
                    length = int(self.headers.get("Content-Length") or 0)
                    body = self.rfile.read(length)  # always drain so HTTP/1.1 keep-alive stays in sync
                    if not worker_id or not unit_id:
                        self._send_json(400, {"error": "worker_id and unit_id are required"})
                        return
                    spend = (params.get("spend_usd") or [None])[0]
                    self._send_json(
                        200,
                        store.upload(worker_id, unit_id, body, None if spend is None else float(spend),
                                     (params.get("attempt") or [None])[0]),
                    )
                    return

                if parsed.path == "/partial":
                    params = urllib.parse.parse_qs(parsed.query)
                    body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                    self._send_json(200, store.partial((params.get("worker_id") or [""])[0],
                                                       (params.get("unit_id") or [""])[0], body,
                                                       (params.get("attempt") or [None])[0]))
                    return

                payload = self._read_json_body()
                if parsed.path == "/register":
                    self._send_json(200, store.register(payload))
                elif parsed.path == "/assign":
                    self._send_json(
                        200,
                        store.assign(str(payload["worker_id"]), payload.get("capabilities")),
                    )
                elif parsed.path == "/heartbeat":
                    self._send_json(
                        200,
                        store.heartbeat(
                            str(payload["worker_id"]),
                            payload.get("unit_id"),
                            payload.get("progress"),
                            payload.get("spend_usd"),
                            payload.get("reserve_usd"),
                            payload.get("attempt"),
                        ),
                    )
                elif parsed.path == "/fail":
                    self._send_json(
                        200,
                        store.fail(str(payload["worker_id"]), str(payload["unit_id"]), str(payload.get("reason", "")),
                                   payload.get("attempt")),
                    )
                else:
                    self._send_json(404, {"error": "not found"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc), "traceback": traceback.format_exc()})

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length == 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return ThreadingHTTPServer((host, int(port)), Handler)


def serve_coordinator(
    artifacts_root: str | Path,
    *,
    host: str = "0.0.0.0",
    port: int = 8765,
    stale_after_seconds: float = 300.0,
    storage: Optional[StorageConfig] = None,
) -> None:
    server = make_coordinator_server(
        artifacts_root,
        host=host,
        port=port,
        stale_after_seconds=stale_after_seconds,
        storage=storage,
    )
    print(f"Coordinator serving {artifacts_root} on http://{host}:{port}")
    try:
        server.serve_forever()
    finally:
        server.server_close()


def materialize_worker_inputs(unit: dict[str, Any], artifacts_root: str | Path) -> dict[str, Any]:
    artifacts_root = Path(artifacts_root)
    task_id = unit["task_id"]
    task_dir = artifacts_root / "tasks" / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    artifacts = unit["task_artifacts"]
    _write_json_atomic(task_dir / "canonical_paths.json", artifacts["canonical_paths"])
    _write_json_atomic(task_dir / "scored_static.json", artifacts["scored_static"])

    source_dir = artifacts_root / DISTRIBUTED_DIR / "task_sources"
    source_dir.mkdir(parents=True, exist_ok=True)
    source_path = source_dir / f"{task_id}.json"
    _write_json_atomic(source_path, artifacts["task_payload"])
    row = dict(unit["task_row"])
    row["source"] = str(source_path)
    return row


class ProgressCounter:
    """Mutable, shared between the worker's main thread (writer, via _CountingAgent)
    and its heartbeat thread (reader). A single int; a missed/stale read only delays
    a stall-clock reset by one heartbeat and cannot cause a false stall."""

    __slots__ = ("count",)

    def __init__(self) -> None:
        self.count = 0


class _CountingAgent:
    """Wraps a live agent to count completed generation calls (one per model
    generation, including parse-retries) for progress heartbeats. Increments
    AFTER the call returns so a hung generation does not advance progress.

    Delegates attribute reads *and writes* to the inner agent so the runner sees
    the original API. The write delegation matters: the runner resets
    ``last_usage`` on the agent before each call and reads it back after, so a
    write that stayed on the wrapper would shadow the inner's real value and
    silently drop usage telemetry for agents without a ``reset_usage()`` method
    (e.g. the Kimi/Claude agents)."""

    def __init__(self, inner: Any, counter: ProgressCounter) -> None:
        # Bypass our own __setattr__ for the two private fields; everything else
        # must reach the inner agent.
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_counter", counter)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        result = self._inner(*args, **kwargs)
        self._counter.count += 1
        return result

    def __getattr__(self, name: str) -> Any:
        # Only fires for names not found normally; guard the private fields so a
        # lookup before __init__ finishes cannot recurse forever.
        if name in ("_inner", "_counter"):
            raise AttributeError(name)
        attr = getattr(self._inner, name)
        if name == "generate" and callable(attr):
            # ExperimentRunner.run now prefers ``agent.generate(messages)`` over
            # ``__call__`` (interface/runner.py). Delegating generate straight to
            # the inner agent would bypass the counter, freezing per-unit progress
            # heartbeats at 0 and tripping supervise_run.sh's stall detector on a
            # healthy long run. Count generate the same as __call__. Returning the
            # wrapper only when the inner actually HAS generate preserves the
            # runner's ``hasattr(agent, "generate")`` legacy-double check.
            def _counting_generate(*args: Any, **kwargs: Any) -> Any:
                result = attr(*args, **kwargs)
                self._counter.count += 1
                return result

            return _counting_generate
        return attr

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_inner", "_counter"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)


class BudgetGate:
    """One budgeted unit's link to the coordinator's budget.

    ``confirm`` runs before every paid call and returns only once the coordinator
    has answered that this worker still holds the unit and the job is not paused.
    While the coordinator cannot be reached it waits, so a lost coordinator means
    no spending. ``record`` runs after the call and appends the unit's spend log.
    The heartbeat thread reads ``snapshot`` so the coordinator sees spend between
    calls too."""

    def __init__(
        self,
        client: Any,
        worker_id: str,
        unit_id: str,
        *,
        spend_log: Optional[Path] = None,
        poll_seconds: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
        attempt: Optional[str] = None,
    ) -> None:
        self.client, self.worker_id, self.unit_id = client, worker_id, unit_id
        self.attempt = attempt
        self.spend_log = spend_log
        self.poll_seconds = float(poll_seconds)
        self._sleep = sleep
        self._lock = threading.Lock()
        self.spend_usd = 0.0
        self.inflight_usd = 0.0
        self.calls = 0

    def snapshot(self) -> tuple[float, float]:
        with self._lock:
            return self.spend_usd, self.inflight_usd

    def confirm(self, spend_usd: float, reserve_usd: float) -> None:
        with self._lock:
            self.spend_usd = max(self.spend_usd, float(spend_usd))
        waiting = None
        while True:
            try:
                answer = self.client.heartbeat(
                    self.worker_id, self.unit_id, None, spend_usd=self.spend_usd, reserve_usd=float(reserve_usd),
                    attempt=self.attempt,
                )
            except Exception as exc:  # noqa: BLE001 - any transport failure means "not confirmed"
                answer, reason = None, f"coordinator unreachable ({exc})"
            else:
                if answer.get("stop"):
                    raise BudgetStopped(str(answer.get("reason") or "coordinator stopped this unit"))
                reason = "paused" if answer.get("paused") else None
            if answer is not None and reason is None:
                if waiting:
                    logger.warning("unit %s: budget confirmed again, resuming", self.unit_id)
                with self._lock:
                    self.inflight_usd = float(reserve_usd)
                return
            if waiting != reason:
                logger.warning("unit %s: holding before the next call: %s", self.unit_id, reason)
                waiting = reason
            self._sleep(self.poll_seconds)

    def release(self) -> None:
        """The confirmed call was refused before any request left (the unit's own cap)."""
        with self._lock:
            self.inflight_usd = 0.0

    def record(self, spend_usd: float, reply: Any, latency_s: float) -> None:
        with self._lock:
            delta = float(spend_usd) - self.spend_usd
            self.spend_usd = max(self.spend_usd, float(spend_usd))
            self.inflight_usd = 0.0
            self.calls += 1
            calls = self.calls
        if self.spend_log is None:
            return
        row = {
            "t": round(_now(), 1), "unit_id": self.unit_id, "call": calls, "usd": round(delta, 5),
            "spend_usd": round(float(spend_usd), 4), "latency_s": round(latency_s, 1),
            "usage": getattr(reply, "usage", None), "stop_reason": getattr(reply, "stop_reason", None),
            "http_retries": (getattr(reply, "meta", None) or {}).get("http_retries", []),
            # Part of usd that is an estimate for attempts whose reply was lost (not measured).
            "lost_attempts": (getattr(reply, "meta", None) or {}).get("lost_attempts", 0),
            "estimated_lost_usd": (getattr(reply, "meta", None) or {}).get("estimated_lost_usd", 0.0),
        }
        self.spend_log.parent.mkdir(parents=True, exist_ok=True)
        with self.spend_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, default=str) + "\n")


class _BudgetedAgent:
    """Puts a ``BudgetGate`` around every generation of a unit's agent. The unit's
    own cap (and the reserve of the next call) stays inside the agent."""

    def __init__(self, inner: Any, gate: BudgetGate) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_gate", gate)

    def _spend(self) -> float:
        return float(getattr(self._inner, "spend_usd", 0.0) or 0.0)

    def generate(self, messages: Any) -> Any:
        from interface.agents.reply import Reply

        inner, gate = self._inner, self._gate
        worst = getattr(inner, "worst_next_call_usd", None)
        settled = self._spend()
        reserve = float(worst()) if callable(worst) else 0.0
        gate.confirm(settled, reserve)

        def confirm_retry() -> None:
            # Keep temporary retry reservations separate from settled spend.
            held = self._spend() - settled
            gate.confirm(settled, held + reserve)

        supports_retries = hasattr(inner, "before_retry")
        if supports_retries:
            previous = inner.before_retry
            inner.before_retry = confirm_retry
        started = _now()
        try:
            if hasattr(inner, "generate"):
                reply = inner.generate(messages)
            else:  # legacy test doubles: __call__ plus the last_usage side channel
                reply = Reply(text=inner(messages), usage=getattr(inner, "last_usage", None),
                              thinking=getattr(inner, "last_thinking", None))
        except Exception as exc:
            # The agent's own cap refuses before sending anything: nothing is in flight.
            # Any other failure may have been billed, so its reserve stays reported.
            if type(exc).__name__.endswith("SpendCapReached"):
                gate.release()
            raise
        finally:
            if supports_retries:
                inner.before_retry = previous
        gate.record(self._spend(), reply, _now() - started)
        return reply

    def __call__(self, messages: Any) -> Any:
        reply = self.generate(messages)
        self._inner.last_usage = reply.usage
        self._inner.last_thinking = reply.thinking
        return reply.text

    def __getattr__(self, name: str) -> Any:
        if name in ("_inner", "_gate"):
            raise AttributeError(name)
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._inner, name, value)


def run_assigned_unit(
    unit: dict[str, Any],
    *,
    artifacts_root: str | Path,
    agent_factory: Optional[AgentFactory] = None,
    force: bool = False,
    progress: Optional[ProgressCounter] = None,
    budget_gate: Optional[BudgetGate] = None,
    recover_from: Optional[Path] = None,
) -> tuple[dict[str, Any], Optional[float]]:
    artifacts_root = Path(artifacts_root)
    render = _unit_render(unit)
    row = materialize_worker_inputs(unit, artifacts_root)
    factory = agent_factory or pipeline._build_agent_from_spec
    if unit.get("budget") is not None:
        if budget_gate is None:
            raise RuntimeError(f"Unit {unit.get('unit_id')} is budgeted; it cannot run without a budget gate.")
        if unit["model_config"].get("spend_cap_scope") != "episode":
            raise RuntimeError(f"Unit {unit.get('unit_id')} is budgeted but its model entry has no per-episode cap.")
    agent, _ = factory(
        unit["model_key"],
        pipeline._agent_model_config(unit["model_config"], unit.get("experiment_config")),
    )
    if budget_gate is not None:
        agent = _BudgetedAgent(agent, budget_gate)
    if progress is not None:
        agent = _CountingAgent(agent, progress)
    from interface.config import ExperimentConfig

    if "experiment_config" not in unit:
        raise RuntimeError(
            f"Unit {unit.get('unit_id')} has no 'experiment_config' — this job_plan.json "
            "predates the resolved-config change; regenerate it with the coordinator-prepare role."
        )

    result = pipeline._run_one_unit(
        row,
        agent,
        unit["model_id"],
        model_config=unit.get("model_config"),
        manifest_path=artifacts_root / DISTRIBUTED_DIR / "worker_manifest.json",
        artifacts_root=artifacts_root,
        static_by_task={unit["task_id"]: unit["task_artifacts"]["scored_static"]},
        difficulty_max=float(unit["difficulty_max_static_score"]),
        config=ScorerConfig.from_dict(unit["scorer_config"]),
        seed=int(unit["seed"]),
        prompt_variant=str(unit["prompt_variant"]),
        experiment_config=ExperimentConfig.from_dict(unit["experiment_config"]),
        conditions=unit.get("condition_set"),
        render=render,
        force=force,
        recover_from=recover_from,
    )
    if result is None:
        raise RuntimeError(f"Assigned unit {unit['unit_id']} is not runnable.")
    return result


def package_run_archive(
    unit: dict[str, Any],
    *,
    artifacts_root: str | Path,
    archive_path: Optional[str | Path] = None,
) -> Path:
    artifacts_root = Path(artifacts_root)
    run_dir = artifacts_root / unit["run_dir"]
    if archive_path is None:
        archive_path = artifacts_root / DISTRIBUTED_DIR / f"{unit['unit_id']}.tar.gz"
    archive_path = Path(archive_path)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    for name in unit.get("expected_files") or EXPECTED_RUN_FILES:
        if not (run_dir / name).exists():
            raise FileNotFoundError(f"Run directory is missing expected file: {run_dir / name}")
    with tarfile.open(archive_path, "w:gz") as tar:
        for path in sorted(run_dir.rglob("*")):
            if path.is_file():
                tar.add(path, arcname=str(path.relative_to(run_dir)))
    return archive_path


def _load_worker_state(path: Path) -> dict[str, Any]:
    if path.exists():
        return _read_json(path)
    return {}


def _safe_heartbeat(
    client: Any, worker_id: str, unit_id: str, progress: Optional[int] = None, gate: Optional[BudgetGate] = None
) -> bool:
    """Send a heartbeat, swallowing transient errors so a brief coordinator
    outage cannot kill the heartbeat thread (which would let the unit go stale
    and be double-assigned while this worker is still running it)."""
    try:
        if gate is None:
            client.heartbeat(worker_id, unit_id, progress)
        else:
            spend, inflight = gate.snapshot()
            answer = client.heartbeat(worker_id, unit_id, progress, spend_usd=spend,
                                      reserve_usd=inflight, attempt=gate.attempt)
            return not answer.get("stop")
        return True
    except Exception as exc:
        logger.warning("Heartbeat failed for unit %s (will retry next interval): %s", unit_id, exc)
        return False


def _ship_checkpoint(client: Any, worker_id: str, unit_id: str, checkpoint: Path, shipped: list[int],
                     attempt: Optional[str] = None) -> None:
    """Send the unit's checkpoint to the coordinator when it changed since the
    last send. Best effort: the copy on this worker's disk stays the full one."""
    send = getattr(client, "partial", None)
    try:
        stamp = checkpoint.stat().st_mtime_ns
        if send is None or stamp == shipped[0]:
            return
        if attempt is None:
            send(worker_id, unit_id, checkpoint.read_bytes())
        else:
            send(worker_id, unit_id, checkpoint.read_bytes(), attempt=attempt)
        shipped[0] = stamp
    except FileNotFoundError:
        return
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not ship the checkpoint of unit %s (will retry): %s", unit_id, exc)


def _process_assigned_unit(
    client: Any,
    worker_id: str,
    unit: dict[str, Any],
    *,
    artifacts_root: str | Path,
    agent_factory: Optional[AgentFactory],
    heartbeat_interval_seconds: float,
    budget_poll_seconds: Optional[float] = None,
) -> bool:
    """Run one assigned unit end-to-end (heartbeat thread + episode + upload) or report
    it failed. Returns True on success, False on a *reported* failure. A unit failure
    never raises, so a long-running worker keeps going; the coordinator's attempt cap
    stops poison units. Safe to call from many threads at once: all per-unit state
    (heartbeat event, progress counter) is local to the call."""
    unit_id = unit["unit_id"]
    stop_heartbeat = threading.Event()
    progress = ProgressCounter()
    gate: Optional[BudgetGate] = None
    if unit.get("budget") is not None:
        gate = BudgetGate(
            client, worker_id, unit_id,
            spend_log=Path(artifacts_root) / DISTRIBUTED_DIR / WORKER_SPEND_DIR / f"{unit_id}.{UNIT_SPEND_LOG}",
            poll_seconds=budget_poll_seconds if budget_poll_seconds is not None else heartbeat_interval_seconds,
            attempt=unit["budget"].get("attempt"),
        )
        if gate.spend_log.exists():  # a requeued unit starts a fresh per-call log
            gate.spend_log.unlink()

    checkpoint = pipeline.episode_checkpoint_path(Path(artifacts_root) / unit["run_dir"])
    shipped = [0]

    def heartbeat_loop() -> None:
        while not stop_heartbeat.wait(heartbeat_interval_seconds):
            if _safe_heartbeat(client, worker_id, unit_id, progress.count, gate):
                _ship_checkpoint(client, worker_id, unit_id, checkpoint, shipped,
                                 attempt=gate.attempt if gate else None)

    hb = threading.Thread(target=heartbeat_loop, daemon=True)
    try:
        if gate is None:
            client.heartbeat(worker_id, unit_id)
        else:
            _safe_heartbeat(client, worker_id, unit_id, progress.count, gate)
        hb.start()
        if gate is None:
            run_assigned_unit(
                unit, artifacts_root=artifacts_root, agent_factory=agent_factory, progress=progress
            )
            archive_path = package_run_archive(unit, artifacts_root=artifacts_root)
            client.upload(worker_id, unit_id, archive_path)
            return True
        run_assigned_unit(
            unit, artifacts_root=artifacts_root, agent_factory=agent_factory, progress=progress,
            budget_gate=gate, force=bool(unit.get("force_rerun")),
        )
        if gate.spend_log.exists():  # the per-call log travels with the episode
            shutil.copyfile(gate.spend_log, Path(artifacts_root) / unit["run_dir"] / UNIT_SPEND_LOG)
        archive_path = package_run_archive(unit, artifacts_root=artifacts_root)
        _upload_with_retry(client, worker_id, unit_id, archive_path, gate.snapshot()[0], attempt=gate.attempt)
        return True
    except BudgetStopped as exc:
        # The coordinator no longer holds this attempt for this worker (requeued,
        # closed, or the worker was replaced): write nothing, report nothing.
        logger.warning("worker %s: unit %s stopped by the coordinator: %s", worker_id, unit_id, exc)
        return False
    except Exception as exc:
        reason = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        if gate is not None:  # the coordinator records a died unit with its latest spend
            _safe_heartbeat(client, worker_id, unit_id, progress.count, gate)
            client.fail(worker_id, unit_id, reason, attempt=gate.attempt)
        else:
            client.fail(worker_id, unit_id, reason)
        logger.warning("worker %s: unit %s failed, continuing: %s", worker_id, unit_id, exc)
        return False
    finally:
        stop_heartbeat.set()
        hb.join(timeout=1.0)


def run_worker_loop(
    *,
    coordinator_url: str,
    artifacts_root: str | Path,
    capabilities: dict[str, Any],
    worker_state_path: str | Path,
    poll_interval_seconds: float = 10.0,
    heartbeat_interval_seconds: float = 30.0,
    once: bool = False,
    agent_factory: Optional[AgentFactory] = None,
    concurrency: int = 1,
    drain: bool = False,
    client: Optional[Any] = None,
    process_fn: Optional[Callable[[Any, str, dict[str, Any]], bool]] = None,
    budget_poll_seconds: Optional[float] = None,
) -> bool:
    """Poll the coordinator and run assigned units.

    With ``concurrency > 1`` up to that many units run in parallel, each in its own
    thread. For a *served*-vLLM worker (each unit's agent hits one shared vLLM server)
    this lets the server continuously batch the concurrent prefills — the whole point,
    since the multimodal prompts are prefill-bound at batch size 1. The in-process
    offline ``LLM`` is NOT safe to drive from multiple threads, so concurrency>1 is
    only correct with the served (``qwen_vllm_api``) agent.

    ``client`` and ``process_fn`` are injection points for tests.
    """
    client = client or CoordinatorClient(coordinator_url)
    state_file = Path(worker_state_path)
    local_state = _load_worker_state(state_file)
    registration = client.register(
        {
            "worker_id": local_state.get("worker_id"),
            "hostname": socket.gethostname(),
            "capabilities": capabilities,
        }
    )
    worker_id = registration["worker_id"]
    local_state["worker_id"] = worker_id
    _write_json_atomic(state_file, local_state)

    def _process(unit: dict[str, Any]) -> bool:
        if process_fn is not None:
            return process_fn(client, worker_id, unit)
        return _process_assigned_unit(
            client, worker_id, unit, artifacts_root=artifacts_root,
            agent_factory=agent_factory, heartbeat_interval_seconds=heartbeat_interval_seconds,
            budget_poll_seconds=budget_poll_seconds,
        )

    def _next_unit() -> Optional[dict[str, Any]]:
        try:
            return client.assign(worker_id, capabilities).get("unit")
        except Exception as exc:
            # A transient coordinator outage must not kill a long-running worker.
            logger.warning(
                "worker %s: assign failed, retrying in %ss: %s",
                worker_id, poll_interval_seconds, exc,
            )
            return None

    if concurrency <= 1:
        while True:
            unit = _next_unit()
            if not unit:
                if once or drain:
                    return False
                time.sleep(poll_interval_seconds)
                continue
            ok = _process(unit)
            if once:
                return ok

    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    executor = ThreadPoolExecutor(max_workers=concurrency)
    in_flight: set = set()
    any_done = False
    try:
        while True:
            while len(in_flight) < concurrency:
                unit = _next_unit()
                if not unit:
                    break
                in_flight.add(executor.submit(_process, unit))
            if not in_flight:
                if once or drain:
                    return any_done
                time.sleep(poll_interval_seconds)
                continue
            done, pending = wait(in_flight, timeout=poll_interval_seconds, return_when=FIRST_COMPLETED)
            in_flight = set(pending)
            if done:
                any_done = True
                if once:
                    return True
    finally:
        executor.shutdown(wait=True)


def _api_client_groups(
    plan: dict[str, Any],
    state: dict[str, Any],
    model_group: Optional[str] = None,
) -> list[str]:
    groups = []
    for unit in plan["units"]:
        if str(unit.get("provider") or "").lower() not in {"claude", "kimi"}:
            continue
        if model_group is not None and unit.get("model_group") != model_group:
            continue
        unit_state = state["units"].get(unit["unit_id"], {})
        if unit_state.get("status") not in {"pending", "stale", "assigned", "running"}:
            continue
        groups.append(str(unit["model_group"]))
    return sorted(set(groups))


def run_coordinator_api_client(
    *,
    artifacts_root: str | Path,
    model_group: Optional[str] = None,
    max_units: int = 1,
    client_artifacts_root: Optional[str | Path] = None,
    agent_factory: Optional[AgentFactory] = None,
) -> dict[str, Any]:
    """Run pending Claude/Kimi units locally from the coordinator VM.

    This is for API-backed models that do not need a GPU worker. It still uses
    the same assignment, local-run, archive, upload, and verification lifecycle
    as an external worker client.
    """
    artifacts_root = Path(artifacts_root)
    store = CoordinatorStore(artifacts_root)
    plan = store.load_plan()
    state = store.load_state()
    groups = _api_client_groups(plan, state, model_group=model_group)
    if not groups:
        return {"completed": 0, "worker_id": None, "groups": []}

    worker_id = f"coordinator_api_{uuid.uuid4().hex[:12]}"
    capabilities = {
        "model_groups": groups,
        "hardware_profile": "coordinator-api",
        "worker_tags": ["api-client", "coordinator-local"],
    }
    store.register(
        {
            "worker_id": worker_id,
            "hostname": socket.gethostname(),
            "capabilities": capabilities,
        }
    )

    completed = 0
    failures: list[dict[str, Any]] = []
    # max_units <= 0 means "drain all pending units" (the value the launch-command
    # printer emits); a positive value caps how many this invocation runs.
    unlimited = int(max_units) <= 0
    limit = int(max_units)
    worker_root = Path(client_artifacts_root) if client_artifacts_root else (
        artifacts_root / DISTRIBUTED_DIR / "local_api_clients" / worker_id
    )

    while unlimited or completed < limit:
        assignment = store.assign(worker_id, capabilities)
        unit = assignment.get("unit")
        if not unit:
            break
        unit_id = unit["unit_id"]
        try:
            store.heartbeat(worker_id, unit_id)
            run_assigned_unit(unit, artifacts_root=worker_root, agent_factory=agent_factory)
            archive_path = package_run_archive(unit, artifacts_root=worker_root)
            store.upload(worker_id, unit_id, archive_path.read_bytes())
            completed += 1
        except Exception as exc:
            # Record the failure and move on: one transient API error must not abort
            # the remaining units. The coordinator's attempt cap stops poison units
            # from being re-handed out forever.
            reason = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            store.fail(worker_id, unit_id, reason)
            failures.append({"unit_id": unit_id, "reason": reason})

    return {
        "completed": completed,
        "worker_id": worker_id,
        "groups": groups,
        "failures": failures,
    }


# A budgeted unit's episode is paid for: a coordinator that is briefly away must
# not turn it into a failed unit. Wait and try again (about ten minutes in all).
_UPLOAD_RETRY_DELAYS = (10.0, 30.0, 60.0, 120.0, 300.0)


def _upload_with_retry(
    client: Any, worker_id: str, unit_id: str, archive_path: Path, spend_usd: float,
    sleep: Callable[[float], None] = time.sleep, attempt: Optional[str] = None,
) -> dict[str, Any]:
    if isinstance(client, CoordinatorStore):  # in process: there is no transport to wait for
        return client.upload(worker_id, unit_id, Path(archive_path).read_bytes(), spend_usd, attempt)
    for delay in (*_UPLOAD_RETRY_DELAYS, None):
        try:
            return client.upload(worker_id, unit_id, archive_path, spend_usd=spend_usd, attempt=attempt)
        except urllib.error.HTTPError as exc:
            if exc.code < 500:  # the coordinator answered and refused: final, never retried
                raise
            if delay is None:
                raise
            logger.warning("unit %s: upload failed (HTTP %s); retrying in %.0fs", unit_id, exc.code, delay)
            sleep(delay)
        except (OSError, urllib.error.URLError) as exc:  # transport only; a refusal is final
            if delay is None:
                raise
            logger.warning("unit %s: upload failed (%s); retrying in %.0fs", unit_id, exc, delay)
            sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def _upload_archive(client: Any, worker_id: str, unit_id: str, archive_path: Path) -> dict[str, Any]:
    """Upload a run archive, bridging the two transports.

    ``CoordinatorStore.upload`` (in-process / on the coordinator VM) takes archive
    *bytes*; ``CoordinatorClient.upload`` (HTTP) takes the archive *path* and reads
    the bytes itself. Mirror ``run_coordinator_api_client`` vs ``_process_assigned_unit``,
    which already split this way, so one worker function serves both."""
    if isinstance(client, CoordinatorStore):
        return client.upload(worker_id, unit_id, Path(archive_path).read_bytes())
    return client.upload(worker_id, unit_id, archive_path)


def run_lockstep_worker(
    *,
    artifacts_root: str | Path,
    capabilities: dict[str, Any],
    max_batches: int,
    coordinator_url: Optional[str] = None,
    worker_state_path: Optional[str | Path] = None,
    agent_factory: Optional[AgentFactory] = None,
    client: Optional[Any] = None,
    round_deadline_s: float = 7200.0,
) -> dict[str, Any]:
    """Drive the batch-API lockstep runner as a distributed worker role.

    One lockstep worker serves exactly ONE model group (its ``model_key`` is
    pinned to the first assigned unit's; a mismatching assignment is failed back).
    It builds a single ``LockstepBatchRunner`` over that group's agent and keeps
    the working set (<= ``max_batches``) topped up by ``client.assign`` refills.

    Per round the ``on_round`` hook heartbeats every still-active unit
    (progress = the unit's stepper ``query_count``) AND finalizes any unit that
    completed that round: a normal result is written (episode.json /
    run_inputs.json /run_score.json) through the same scoring path as
    ``run_assigned_unit`` and uploaded; an ``{"error": ...}`` result is
    ``client.fail``ed. Finalizing mid-run (not after ``run()``) frees the
    coordinator's per-worker concurrency slot so refill hands out fresh work,
    keeping the batch saturated.

    ``worker_concurrency`` in ``capabilities`` MUST equal ``max_batches`` so the
    coordinator's assign never re-hands an already-held unit as new work.
    """
    from interface.batch_runner import LockstepBatchRunner, LockstepUnit
    from interface.config import ExperimentConfig
    from interface.episode_checkpoint import resume_stepper
    from interface.episode_log import flush_episode_log
    from interface.episode_step import EpisodeStepper
    from pipeline.run_stage3 import build_episode_runner

    artifacts_root = Path(artifacts_root)
    client = client or CoordinatorClient(coordinator_url)
    max_batches = max(int(max_batches), 1)
    capabilities = {**capabilities, "worker_concurrency": max_batches}
    factory = agent_factory or pipeline._build_agent_from_spec

    # Restore/register a stable worker id (so re-assigned units stay ours).
    state_file = Path(worker_state_path) if worker_state_path else None
    local_state = _load_worker_state(state_file) if state_file else {}
    registration = client.register(
        {
            "worker_id": local_state.get("worker_id"),
            "hostname": socket.gethostname(),
            "capabilities": capabilities,
        }
    )
    worker_id = registration["worker_id"]
    if state_file is not None:
        local_state["worker_id"] = worker_id
        _write_json_atomic(state_file, local_state)

    handed_out: dict[str, dict[str, Any]] = {}   # unit_id -> assign payload
    lockstep_units: dict[str, Any] = {}          # unit_id -> LockstepUnit
    preps: dict[str, Any] = {}                    # unit_id -> _PreparedUnitRun
    finalized: set[str] = set()
    completed: list[str] = []
    failed: list[str] = []
    group_model_key: dict[str, Optional[str]] = {"key": None}
    agent_box: dict[str, Any] = {}
    runner_box: dict[str, Any] = {}

    def _build_unit(unit: dict[str, Any]):
        unit_id = unit["unit_id"]
        model_key = unit["model_key"]
        try:
            render = _unit_render(unit)
        except ValueError as exc:
            # Fail it back rather than raise: a refill must not kill the batch.
            _safe_fail(client, worker_id, unit_id, str(exc))
            failed.append(unit_id)
            return None
        if group_model_key["key"] is None:
            group_model_key["key"] = model_key
            agent_box["agent"], _ = factory(
                model_key,
                pipeline._agent_model_config(unit["model_config"], unit.get("experiment_config")),
            )
        elif model_key != group_model_key["key"]:
            # One lockstep worker serves exactly one model group/key. A unit of a
            # different key would need a different agent, so fail it back to the
            # coordinator (a group filter should make this unreachable).
            _safe_fail(
                client, worker_id, unit_id,
                f"lockstep worker pinned to model_key {group_model_key['key']!r}; "
                f"refused {model_key!r}",
            )
            return None

        row = materialize_worker_inputs(unit, artifacts_root)
        prep = pipeline._prepare_unit_run(
            row,
            unit["model_id"],
            model_config=unit["model_config"],
            manifest_path=artifacts_root / DISTRIBUTED_DIR / "worker_manifest.json",
            artifacts_root=artifacts_root,
            scored_static=unit["task_artifacts"]["scored_static"],
            difficulty_max=float(unit["difficulty_max_static_score"]),
            config=ScorerConfig.from_dict(unit["scorer_config"]),
            seed=int(unit["seed"]),
            prompt_variant=str(unit["prompt_variant"]),
            experiment_config=ExperimentConfig.from_dict(unit["experiment_config"]),
            conditions=unit.get("condition_set"),
            render=render,
        )
        # The run dir must exist before the runner writes its per-round checkpoint.
        prep.run_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = prep.run_dir / "checkpoint.json"
        runner = build_episode_runner(
            prep.source, prep.experiment_config, int(unit["seed"]),
            max_steps=prep.runtime_spec.max_steps, render=render,
        )
        if checkpoint_path.exists():
            # Crash resume: rebuild the stepper at the query boundary the previous
            # attempt checkpointed instead of re-running from scratch.
            stepper = resume_stepper(checkpoint_path, runner=runner)
            stepper.maze_path = str(prep.source)
        else:
            stepper = EpisodeStepper(runner, maze_path=str(prep.source))
        lsu = LockstepUnit(unit_id, stepper, checkpoint_path=checkpoint_path)
        handed_out[unit_id] = unit
        lockstep_units[unit_id] = lsu
        preps[unit_id] = prep
        finalized.discard(unit_id)  # allow a re-assigned (retried) unit to re-run
        return lsu

    def _finalize_unit(unit_id: str, result: dict[str, Any]) -> None:
        unit = handed_out[unit_id]
        try:
            if isinstance(result, dict) and "error" in result:
                _safe_fail(client, worker_id, unit_id, str(result["error"]))
                failed.append(unit_id)
                return
            prep = preps[unit_id]
            render = _unit_render(unit)
            if render.backend != "minigrid":                 # as run_episode stamps it
                result["render"] = render.provenance(prep.runtime_spec)
            flush_episode_log(result, prep.run_dir)          # episode.json (+frames)
            prep.write_run_inputs(extras={"pricing_tier": "batch"})
            episode = json.loads(prep.episode_path.read_text(encoding="utf-8"))
            prep.score_episode(episode)                      # run_score.json
            archive_path = package_run_archive(unit, artifacts_root=artifacts_root)
            _upload_archive(client, worker_id, unit_id, archive_path)
            completed.append(unit_id)
        except Exception as exc:  # noqa: BLE001 - one bad unit must not kill the batch
            logger.warning("lockstep worker %s: finalize unit %s failed: %s", worker_id, unit_id, exc)
            _safe_fail(
                client, worker_id, unit_id,
                "".join(traceback.format_exception_only(type(exc), exc)).strip(),
            )
            failed.append(unit_id)

    def refill():
        try:
            unit = client.assign(worker_id, capabilities).get("unit")
        except Exception as exc:
            logger.warning("lockstep worker %s: assign failed: %s", worker_id, exc)
            return None
        if not unit:
            return None
        unit_id = unit["unit_id"]
        # A unit id we still hold active (not yet finalized) is the coordinator's
        # concurrency-cap re-return, not new work — don't add it twice.
        if unit_id in handed_out and unit_id not in finalized:
            return None
        return _build_unit(unit)

    def on_round(active) -> None:
        active_ids = {u.unit_id for u in active}
        for u in active:
            _safe_heartbeat(client, worker_id, u.unit_id, getattr(u.stepper, "query_count", 0))
        # Finalize units that dropped out of the working set this round. Their
        # results are already in the runner's results map (populated before this
        # hook fires), including the ``{"error": ...}`` shape for failed steppers.
        results = getattr(runner_box.get("runner"), "_results", {})
        for unit_id in list(handed_out):
            if unit_id in active_ids or unit_id in finalized:
                continue
            result = results.get(unit_id)
            if result is None:
                continue
            finalized.add(unit_id)
            _finalize_unit(unit_id, result)

    first_unit = None
    try:
        first_unit = client.assign(worker_id, capabilities).get("unit")
    except Exception as exc:
        logger.warning("lockstep worker %s: initial assign failed: %s", worker_id, exc)
    if not first_unit:
        return {"worker_id": worker_id, "model_key": None, "completed": 0, "failed": []}

    first_lsu = _build_unit(first_unit)
    if first_lsu is None:
        return {"worker_id": worker_id, "model_key": group_model_key["key"], "completed": 0, "failed": failed}

    runner = LockstepBatchRunner(
        agent_box["agent"],
        max_batches=max_batches,
        round_deadline_s=round_deadline_s,
        refill=refill,
        on_round=on_round,
    )
    runner_box["runner"] = runner
    runner.add(first_lsu)
    runner.run()

    return {
        "worker_id": worker_id,
        "model_key": group_model_key["key"],
        "completed": len(completed),
        "failed": failed,
    }


def _safe_fail(client: Any, worker_id: str, unit_id: str, reason: str) -> bool:
    """``client.fail`` swallowing transport errors so a coordinator blip cannot
    abort the in-flight batch (the unit will go stale and be re-handed anyway)."""
    try:
        client.fail(worker_id, unit_id, reason)
        return True
    except Exception as exc:
        logger.warning("Fail report failed for unit %s: %s", unit_id, exc)
        return False


def _validate_final_run_files(unit: dict[str, Any], artifacts_root: Path) -> list[str]:
    run_dir = artifacts_root / unit["run_dir"]
    return [
        name
        for name in unit.get("expected_files") or EXPECTED_RUN_FILES
        if not (run_dir / name).exists()
    ]


def finalize_job(
    *,
    artifacts_root: str | Path,
    run_set_id: Optional[str] = None,
    allow_partial: bool = False,
    storage: Optional[StorageConfig] = None,
) -> dict[str, Any]:
    artifacts_root = Path(artifacts_root)
    store = CoordinatorStore(artifacts_root, storage=storage)
    plan = store.load_plan()
    state = store.load_state()
    config = ScorerConfig.from_dict(plan["scorer_config"])
    difficulty_max = float(plan["difficulty_max_static_score"])

    missing: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    composites: dict[tuple, Optional[float]] = {}

    for unit in plan["units"]:
        missing_files = _validate_final_run_files(unit, artifacts_root)
        unit_state = state["units"].setdefault(unit["unit_id"], {})
        if missing_files:
            missing.append({"unit_id": unit["unit_id"], "missing_files": missing_files})
            continue

        task_id = unit["task_id"]
        run_dir = artifacts_root / unit["run_dir"]
        episode = _read_json(run_dir / "episode.json")
        canonical = _read_json(artifacts_root / "tasks" / task_id / "canonical_paths.json")
        static_score = _read_json(artifacts_root / "tasks" / task_id / "scored_static.json")
        manifest_row = dict(unit["task_row"])
        metrics = episode_metrics.build_metrics(episode, canonical, manifest_row)
        backend = unit.get("backend", "minigrid")
        enriched = episode_metrics.enrich_run_for_scoring(
            episode,
            manifest_row,
            agent_or_model=unit["model_id"],
            seed=int(unit["seed"]),
            metrics=metrics,
            backend=backend,
        )
        run_score = compute_runtime_score(
            enriched,
            static_score=static_score,
            canonical_paths=canonical,
            config=config,
            difficulty_max_static_score=difficulty_max,
        ).to_dict()
        (run_dir / "run_score.json").write_text(json.dumps(run_score, indent=2), encoding="utf-8")
        run_row = episode_metrics.build_run_row(
            episode,
            canonical,
            manifest_row,
            agent_or_model=unit["model_id"],
            seed=int(unit["seed"]),
            raw_output_ref=str((run_dir / "episode.json").relative_to(artifacts_root)),
            metrics=metrics,
            prompt_variant=str(unit["prompt_variant"]),
            backend=backend,
        )
        run_rows.append(run_row)
        composites[
            (
                task_id,
                unit["model_id"],
                int(unit["seed"]),
                manifest_row.get("condition"),
                unit["prompt_variant"],
            )
        ] = run_score.get("composite")
        unit_state.update({"status": "verified", "finalized_at": _iso(), "updated_at": _iso()})

    if missing and not allow_partial:
        raise RuntimeError(f"Missing distributed work units: {missing}")

    run_set = run_set_id or plan["run_set_id"]
    payloads = pipeline._write_aggregate(
        run_rows,
        composites,
        plan["static_by_task"],
        plan["tasks"],
        artifacts_root,
        run_set,
    )
    store.save_state(state)
    if state.get("budget") is not None:
        _write_json_atomic(
            _distributed_root(artifacts_root) / BUDGET_REPORT_FILENAME, store.budget_report()
        )

    if storage and storage.active:
        # Re-push any per-unit runs whose live mirror failed, then mirror the
        # aggregate outputs, so the bucket holds a complete, durable copy.
        for unit in plan["units"]:
            unit_state = state["units"].get(unit["unit_id"], {})
            if unit_state.get("status") == "verified" and unit_state.get("gcs_pending"):
                store._mirror_unit(unit["unit_id"], unit["run_dir"], run_set)
        jsonl = artifacts_root / "episode_runs.jsonl"
        if jsonl.exists():
            mirror_to_bucket(
                jsonl, gcs_destination(storage.bucket, run_set, "episode_runs.jsonl"),
                gsutil=storage.gsutil,
            )
        report_dir = artifacts_root / "reports" / run_set
        if report_dir.exists():
            mirror_to_bucket(
                report_dir, gcs_destination(storage.bucket, run_set, "reports", run_set),
                gsutil=storage.gsutil,
            )

    return {
        "job_id": plan["job_id"],
        "run_count": len(run_rows),
        "missing_units": missing,
        "payloads": payloads,
    }


def _load_storage(args: Any) -> Optional[StorageConfig]:
    path = getattr(args, "storage_config", None)
    if not path:
        return None
    storage = StorageConfig.from_file(path)
    if not storage.active:
        logger.warning("Storage config %s has no bucket / is disabled; bucket mirroring is OFF.", path)
    return storage


def dispatch_distributed_role(args: Any) -> None:
    role = args.distributed_role
    if role == "coordinator-prepare":
        if not args.run_config:
            raise SystemExit("--run-config is required for coordinator-prepare.")
        plan = prepare_job(
            run_config_path=args.run_config,
            manifest_path=args.manifest,
            seeds=[int(s) for s in args.seeds],
            conditions=args.conditions,
            prompt_variant=args.prompt_variant,
            artifacts_root=args.artifacts_root,
            run_set_id=args.run_set_id,
            difficulty_max_static_score=args.difficulty_max_static_score,
            force=args.force,
            job_id=args.job_id,
            total_cap_usd=getattr(args, "total_cap_usd", None),
            assign_window_seconds=getattr(args, "assign_window_seconds", None),
            assign_deadline_epoch=getattr(args, "assign_deadline_epoch", None),
            require_prescored=bool(getattr(args, "require_prescored", False)),
            check_agents=True,
        )
        print(
            f"Prepared distributed job {plan['job_id']}: {len(plan['units'])} units "
            f"-> {plan_path(args.artifacts_root)}"
        )
        if plan.get("budget") is not None:
            caps = sum(float(u["spend_cap_usd"]) for u in plan["units"])
            print(f"Budgeted: total cap ${float(args.total_cap_usd):.2f}; per-episode caps sum to ${caps:.2f}.")
        return
    if role == "coordinator-budget":
        store = CoordinatorStore(args.artifacts_root)
        action = args.budget_action
        if action == "pause":
            result = store.set_paused(True)
        elif action == "resume":
            result = store.set_paused(False)
        elif action == "set-total-cap":
            if args.total_cap_usd is None:
                raise SystemExit("--total-cap-usd is required for --budget-action set-total-cap.")
            result = store.set_total_cap(args.total_cap_usd)
        elif action == "requeue":
            if not args.unit_id:
                raise SystemExit("--unit-id is required for --budget-action requeue.")
            result = store.requeue(args.unit_id)
        elif action == "seal":
            result = store.seal()
        elif action == "close":
            if not args.unit_id:
                raise SystemExit("--unit-id is required for --budget-action close.")
            result = store.close(args.unit_id)
        elif action == "recover":
            if not args.unit_id:
                raise SystemExit("--unit-id is required for --budget-action recover.")
            result = store.recover(args.unit_id)
        else:
            result = store.budget_report()
        print(json.dumps(result, indent=2))
        return
    if role == "coordinator-serve":
        serve_coordinator(
            args.artifacts_root,
            host=args.host,
            port=args.port,
            stale_after_seconds=args.stale_after_seconds,
            storage=_load_storage(args),
        )
        return
    if role == "worker":
        if not args.coordinator_url:
            raise SystemExit("--coordinator-url is required for worker.")
        state_file = args.worker_state or str(Path(args.artifacts_root) / DISTRIBUTED_DIR / "worker_state.json")
        capabilities = {
            "model_group": args.model_group,
            "hardware_profile": args.hardware_profile,
            "worker_tags": args.worker_tag or [],
            "local_model_cache": args.local_model_cache or [],
            "worker_concurrency": int(getattr(args, "worker_concurrency", 1) or 1),
        }
        completed = run_worker_loop(
            coordinator_url=args.coordinator_url,
            artifacts_root=args.artifacts_root,
            capabilities=capabilities,
            worker_state_path=state_file,
            poll_interval_seconds=args.poll_interval_seconds,
            heartbeat_interval_seconds=args.heartbeat_interval_seconds,
            once=args.once,
            concurrency=int(getattr(args, "worker_concurrency", 1) or 1),
        )
        print(f"Worker {'completed one unit' if completed else 'found no unit'}.")
        return
    if role == "lockstep-worker":
        if not args.coordinator_url:
            raise SystemExit("--coordinator-url is required for lockstep-worker.")
        state_file = args.worker_state or str(
            Path(args.artifacts_root) / DISTRIBUTED_DIR / "lockstep_worker_state.json"
        )
        # worker_concurrency == MAX_BATCHES for the lockstep runner's working set.
        max_batches = int(getattr(args, "worker_concurrency", 1) or 1)
        capabilities = {
            "model_group": args.model_group,
            "hardware_profile": args.hardware_profile,
            "worker_tags": args.worker_tag or [],
            "worker_concurrency": max_batches,
        }
        result = run_lockstep_worker(
            coordinator_url=args.coordinator_url,
            artifacts_root=args.artifacts_root,
            capabilities=capabilities,
            max_batches=max_batches,
            worker_state_path=state_file,
        )
        print(
            f"Lockstep worker completed {result['completed']} unit(s) "
            f"({len(result['failed'])} failed) for group={args.model_group}."
        )
        return
    if role == "coordinator-run-api-client":
        result = run_coordinator_api_client(
            artifacts_root=args.artifacts_root,
            model_group=args.model_group,
            max_units=args.max_units,
            client_artifacts_root=args.client_artifacts_root,
        )
        print(
            f"Coordinator API client completed {result['completed']} unit(s) "
            f"for groups={result['groups']}."
        )
        return
    if role == "coordinator-finalize":
        result = finalize_job(
            artifacts_root=args.artifacts_root,
            run_set_id=args.run_set_id,
            allow_partial=args.allow_partial_finalize,
            storage=_load_storage(args),
        )
        print(
            f"Finalized distributed job {result['job_id']}: {result['run_count']} runs, "
            f"{len(result['missing_units'])} missing units."
        )
        return
    raise SystemExit(f"Unknown distributed role: {role}")
