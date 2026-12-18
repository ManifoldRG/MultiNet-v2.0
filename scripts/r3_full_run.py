"""Plan one stage of the R3 full run and keep the run's ledger.

The R3 full run is 18 mazes x 3 views x the default models in
gridworld/fixtures/r3_full/models.json, run by the distributed coordinator as
budgeted jobs (scripts/distributed_run_pipeline.py, "Budgeted jobs"). One launch
is one STAGE: one view, any subset of models and mazes, one coordinator, its own
RUN_ID. Planning is local. Only a stage-cap change with --coordinator uses SSH.

    python -m scripts.r3_full_run plan --stage a1 --view nl --models astra63 \
        --mazes mix_all mix_commitment --total-cap-usd 5500 \
        --prescored <root with tasks/> --difficulty-max 500000 [--out DIR] [--strict]
    python -m scripts.r3_full_run ledger [show | launching RUN_ID | launched RUN_ID |
        finalize RUN_ID --report <budget_report.json> | stage-cap RUN_ID USD --total-cap-usd N]

``plan`` builds the stage's run config, checks it (agents build without network,
static scores are present and current, a local coordinator-prepare lists the
units) and prints the episode list, caps, worst case and topology. It never
builds an agent that is called and never touches a VM.

The ledger (.runs/r3-full/ledger.json) is what makes the total cap and "never
twice" hold across stages:
* A stage holds its whole stage cap against --total-cap-usd until it is
  finalized; then it holds what its coordinator charged.
* An episode a stage has started (anything but still pending when the stage was
  finalized) is left out of later stages. Finished or died makes no difference:
  only --relaunch view:model:maze puts it in again.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER = REPO / ".runs" / "r3-full" / "ledger.json"
# Paths whose change can move a static score: a bundle scored at another SHA is
# accepted only if none of them differs. custom_env.py is the live env, which the
# scorer never loads (tests/test_r3_full_run.py checks that).
SCORING_PATHS = ("scorer", "gridworld", ":!gridworld/fixtures", ":!gridworld/render3d", ":!gridworld/backends",
                 ":!gridworld/custom_env.py")


def _write_configs():
    spec = importlib.util.spec_from_file_location(
        "r3_full_write_configs", REPO / "gridworld" / "fixtures" / "r3_full" / "write_configs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout.strip()


def run_id_for(stage: str, view: str) -> str:
    return f"r3full-{stage}-{view}"


def episode_key(view: str, model: str, maze: str) -> str:
    return f"{view}:{model}:{maze}"


# --------------------------------------------------------------------------- #
# Ledger
# --------------------------------------------------------------------------- #
def load_ledger(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"stages": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_ledger(path: Path, ledger: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def stage_held_usd(stage: dict[str, Any]) -> float:
    """What a stage holds against the run total: its cap until finalized, then its charge."""
    if stage.get("status") == "finalized":
        return float(stage["charged_usd"])
    return float(stage["stage_cap_usd"])


def started_episodes(ledger: dict[str, Any], skip_run_id: Optional[str] = None) -> dict[str, str]:
    """episode key -> "<run id>: <what happened>" for every episode a stage has started."""
    out: dict[str, str] = {}
    for run_id, stage in ledger["stages"].items():
        if run_id == skip_run_id:
            continue
        results = stage.get("episode_results") or {}
        for key in stage["episodes"]:
            if stage.get("status") != "finalized":
                out[key] = f"{run_id}: {stage.get('status')}, not finalized"
            elif results.get(key, {}).get("status") != "pending":
                r = results.get(key, {})
                out[key] = f"{run_id}: {r.get('status')}/{r.get('outcome')} ${float(r.get('charged_usd') or 0):.2f}"
    return out


def ledger_finalize(ledger: dict[str, Any], run_id: str, report: dict[str, Any]) -> dict[str, Any]:
    """Record a stage's coordinator budget report. Refused while a unit is in flight:
    its spend is not final."""
    stage = ledger["stages"][run_id]
    by_pair = {(u["model_key"], u["task_id"]): u for u in report["units"]}
    in_flight = [u["unit_id"] for u in report["units"] if u["status"] in ("assigned", "running")]
    if in_flight:
        raise ValueError(f"{run_id}: {len(in_flight)} unit(s) still in flight ({in_flight[:3]}...); "
                         "finalize again once they have ended.")
    # A stale unit's worker may be alive and take it back: its spend is not final either.
    stale = [u["unit_id"] for u in report["units"] if u["status"] == "stale"]
    if stale:
        raise ValueError(f"{run_id}: {len(stale)} unit(s) are stale ({stale[:3]}...): their workers may still be "
                         "running them. `close` or `requeue` each one, then finalize again.")
    # A pending unit counts as never started, and a later stage may run it: only
    # true if this stage's coordinator can never hand it out again.
    pending = [u["unit_id"] for u in report["units"] if u["status"] == "pending"]
    if pending and not report["budget"].get("sealed"):
        raise ValueError(f"{run_id}: {len(pending)} unit(s) are pending and the coordinator is not sealed, so it "
                         "could still start them. Finalize through launch_r3_full.sh (it seals first).")
    results = {}
    if len(by_pair) != len(stage["episode_tasks"]):
        raise ValueError(f"{run_id}: the report has {len(by_pair)} units, the stage {len(stage['episode_tasks'])} "
                         "episodes; it is another job's report.")
    for key, (model, task_id) in stage["episode_tasks"].items():
        # Matched by model and maze, not unit id: a 3D unit id carries the mujoco
        # version of the machine that prepared it, and the plan was made locally.
        u = by_pair.get((model, task_id))
        if u is None:
            raise ValueError(f"{run_id}: the report has no unit for {key}; it is another job's report.")
        results[key] = {k: u.get(k) for k in ("status", "outcome", "end_reason", "failure_reason", "spend_usd", "charged_usd")}
    stage.update({"status": "finalized", "charged_usd": float(report["budget"]["committed_usd"]),
                  "reported_spend_usd": float(report["budget"]["reported_spend_usd"]), "episode_results": results})
    return stage


# --------------------------------------------------------------------------- #
# Static scores
# --------------------------------------------------------------------------- #
def check_prescored(prescored: Path, task_ids: list[str], manifest_path: Path, difficulty_max: float,
                    max_steps: Optional[dict[str, int]] = None) -> dict[str, str]:
    """task id -> "ok" or why its bundle cannot be used. Nothing is solved here.
    ``max_steps`` (optional) is filled with each usable task's runtime step budget."""
    from scorer import load_scorer_config
    from scripts import run_pipeline as pipeline

    config = load_scorer_config()
    rows = {r["task_id"]: r for r in pipeline.load_manifest(manifest_path)}
    out = {}
    for task_id in task_ids:
        task_dir = prescored / "tasks" / task_id
        scored_path, canonical_path = task_dir / "scored_static.json", task_dir / "canonical_paths.json"
        if not (scored_path.exists() and canonical_path.exists()):
            out[task_id] = "MISSING: no scored_static.json + canonical_paths.json"
            continue
        scored = json.loads(scored_path.read_text(encoding="utf-8"))
        source = pipeline._resolve_source(rows[task_id], manifest_path)
        spec = pipeline.task_spec_from_payload(json.loads(Path(source).read_text(encoding="utf-8")))
        if scored.get("inputs_hash") != pipeline._expected_static_hash(spec, config):
            out[task_id] = "STALE: scored for another maze, scorer config or scorer version"
        elif not scored.get("is_beatable", True):
            out[task_id] = "UNBEATABLE: the coordinator would drop its units"
        elif float(scored.get("static_score", 0.0)) > difficulty_max:
            out[task_id] = f"OVER DIFFICULTY_MAX: static score {scored['static_score']} > {difficulty_max}"
        else:
            out[task_id] = "ok"
            if max_steps is not None:
                canonical = json.loads(canonical_path.read_text(encoding="utf-8"))
                max_steps[task_id] = int(pipeline._runtime_capped_spec(spec, canonical).max_steps)
    return out


def prescored_provenance(prescored: Optional[Path]) -> dict[str, Any]:
    """The record the scoring run left next to tasks/ (PROVENANCE*.json: code_sha, ogbench_sha)."""
    if prescored is None:
        return {}
    for path in sorted(Path(prescored).glob("PROVENANCE*.json")):
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def check_prescored_sha(prescored_sha: Optional[str], prescored: Optional[Path] = None) -> str:
    """"ok ..." when the code that scored the bundles is the code at HEAD as far as
    scoring goes: same maze submodule commit, no change under the scoring paths.
    A bundle's own hash covers the maze, the scorer config and SCORER_VERSION but
    not the solver's code, so this is the only guard against a changed solver.
    The commit comes from the bundles' PROVENANCE file; ``prescored_sha`` overrides it."""
    recorded = prescored_provenance(prescored)
    claimed = prescored_sha or recorded.get("code_sha")
    if not claimed:
        return "UNVERIFIED: no PROVENANCE*.json with code_sha beside tasks/, and no --prescored-sha"
    try:
        sha = _git("rev-parse", "--verify", f"{claimed}^{{commit}}")
        mazes_then = _git("rev-parse", f"{sha}:ogbench")
    except subprocess.CalledProcessError:
        return f"UNVERIFIED: {claimed} is not a commit of this repository with the maze submodule"
    mazes_now = _git("rev-parse", "HEAD:ogbench")
    if mazes_then != mazes_now or recorded.get("ogbench_sha", mazes_now) != mazes_now:
        return f"MISMATCH: the maze submodule differs (scored at {recorded.get('ogbench_sha', mazes_then)[:9]}, HEAD pins {mazes_now[:9]})"
    changed = _git("diff", "--name-only", sha, "HEAD", "--", *SCORING_PATHS)
    if changed:
        return f"MISMATCH: scoring code changed since {sha[:9]}: {', '.join(changed.splitlines()[:6])}"
    return f"ok (scored at {sha[:9]}; maze submodule and scoring code unchanged at HEAD)"


# --------------------------------------------------------------------------- #
# Plan
# --------------------------------------------------------------------------- #
def plan_stage(
    *,
    stage: str,
    view: str,
    total_cap_usd: float,
    prescored: Optional[Path],
    difficulty_max: float,
    models: Optional[list[str]] = None,
    mazes: Optional[list[str]] = None,
    concurrency: Optional[dict[str, int]] = None,
    relaunch: Optional[list[str]] = None,
    stage_cap_usd: Optional[float] = None,
    prescored_sha: Optional[str] = None,
    ledger: Optional[dict[str, Any]] = None,
    out_dir: Optional[Path] = None,
    registry: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Everything about one stage that can be known without a VM. ``problems`` lists
    what would stop a launch; an empty list means the stage may start."""
    from scripts import run_pipeline as pipeline
    from scripts.distributed_topology import derive_topology

    wc = _write_configs()
    registry = registry or wc.load_models()
    ledger = ledger if ledger is not None else {"stages": {}}
    run_id = run_id_for(stage, view)
    problems: list[str] = []
    ids = wc.maze_ids(registry)
    model_names = wc.pick_models(registry, models)
    maze_names = wc._pick(mazes, ids, "maze")

    prior = ledger["stages"].get(run_id)
    if prior is not None and prior.get("status") != "planned":
        problems.append(f"stage {run_id} is already in the ledger ({prior.get('status')}); pick another --stage name")
    started = started_episodes(ledger, skip_run_id=run_id)
    relaunch = list(relaunch or [])
    for key in relaunch:
        if key not in started:
            problems.append(f"--relaunch {key}: no earlier stage started it")
    selected, skipped = [], {}
    for model in model_names:
        for maze in maze_names:
            key = episode_key(view, model, maze)
            if key in started and key not in relaunch:
                skipped[key] = started[key]
            else:
                selected.append((model, maze))
    plan: dict[str, Any] = {
        "run_id": run_id, "stage": stage, "view": view, "skipped": skipped, "relaunch": relaunch,
        "problems": problems, "episodes": [], "total_cap_usd": float(total_cap_usd),
        "manifest": str(registry["manifest"]),
    }
    if not selected:
        problems.append("nothing to run: every selected episode was started by an earlier stage")
        return plan

    config = wc.build_run_config(view, models=model_names, mazes=maze_names, concurrency=concurrency,
                                 episodes=selected, registry=registry)
    caps = {name: float(entry["spend_cap_usd"]) for name, entry in config["models"].items()}
    plan["episodes"] = [{"key": episode_key(view, m, z), "model": m, "maze": z, "task_id": ids[z], "cap_usd": caps[m]}
                        for m, z in selected]
    worst = sum(e["cap_usd"] for e in plan["episodes"])
    held = {rid: stage_held_usd(st) for rid, st in ledger["stages"].items() if rid != run_id}
    remaining = float(total_cap_usd) - sum(held.values())
    cap = min(worst, remaining) if stage_cap_usd is None else float(stage_cap_usd)
    if cap > remaining + 1e-9:
        problems.append(f"stage cap ${cap:,.2f} is above what the total cap leaves (${remaining:,.2f})")
    if cap < max(caps.values()):
        problems.append(f"stage cap ${cap:,.2f} is below one episode's cap (${max(caps.values()):,.2f}): "
                        "nothing could start. Finalize earlier stages or raise the total cap.")
    plan.update({"worst_case_usd": worst, "stage_cap_usd": cap, "held_by_other_stages": held,
                 "remaining_before_usd": remaining, "config": config,
                 "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()})

    try:
        pipeline.check_agent_construction(config)
    except ValueError as exc:
        problems.append(str(exc))

    manifest_path = Path(registry["manifest"])
    task_ids = sorted({e["task_id"] for e in plan["episodes"]})
    max_steps: dict[str, int] = {}
    if prescored is None:
        plan["prescored"] = {t: "MISSING: no --prescored root given" for t in task_ids}
    else:
        plan["prescored"] = check_prescored(Path(prescored), task_ids, REPO / manifest_path, difficulty_max, max_steps)
    for e in plan["episodes"]:
        # How far the cap reaches into the episode's step budget at the smoke's spend per step.
        e["max_steps"] = max_steps.get(e["task_id"])
        rate = (registry["models"][e["model"]].get("usd_per_step") or {}).get(view)
        e["cap_buys_steps"] = None if rate is None else [int(e["cap_usd"] / rate[1]), int(e["cap_usd"] / rate[0])]
    bad = {t: why for t, why in plan["prescored"].items() if why != "ok"}
    problems.extend(f"static score {t}: {why}" for t, why in bad.items())
    plan["prescored_sha"] = check_prescored_sha(prescored_sha, prescored)
    if not plan["prescored_sha"].startswith("ok"):
        problems.append(f"static scores: {plan['prescored_sha']}")

    topology = derive_topology(config, run_id)
    plan["topology"] = {
        "coordinator": topology["coordinator"]["name"],
        "workers": [{"name": w["name"], "model_group": w["model_group"], "model": w["model"],
                     "worker_concurrency": int(w["worker_concurrency"] or 1)} for w in topology["workers"]],
        "required_credentials": topology["required_credentials"],
    }

    plan["unit_ids"] = {}
    if out_dir is not None and prior is None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        config_path = out_dir / "run_config.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        plan["run_config_path"] = str(config_path)
        if not bad and cap >= max(caps.values()):
            # The coordinator's own prepare, run here with the shipped bundles: same
            # checks, same units, no solve (require_prescored), no model call.
            try:
                plan["unit_ids"] = _local_prepare(config_path, manifest_path, Path(prescored), task_ids, run_id,
                                                  difficulty_max, cap, plan["episodes"])
            except Exception as exc:  # noqa: BLE001 - whatever prepare refuses, the launch would too
                problems.append(f"local coordinator-prepare failed: {exc}")
    return plan


def _local_prepare(config_path: Path, manifest_path: Path, prescored: Path, task_ids: list[str], run_id: str,
                   difficulty_max: float, stage_cap: float, episodes: list[dict[str, Any]]) -> dict[str, str]:
    import os

    from scripts.distributed_run_pipeline import prepare_job

    cwd = os.getcwd()
    os.chdir(REPO)  # the manifest path is hashed into the job id as the VM will see it: relative
    try:
        with tempfile.TemporaryDirectory(prefix="r3full-prepare-") as tmp:
            for task_id in task_ids:
                shutil.copytree(prescored / "tasks" / task_id, Path(tmp) / "tasks" / task_id)
            job = prepare_job(run_config_path=config_path, manifest_path=manifest_path, seeds=[0], conditions=None,
                              artifacts_root=tmp, run_set_id=run_id, difficulty_max_static_score=difficulty_max,
                              total_cap_usd=stage_cap, require_prescored=True, check_agents=True)
    finally:
        os.chdir(cwd)
    by_pair = {(u["model_key"], u["task_id"]): u["unit_id"] for u in job["units"]}
    missing = [e["key"] for e in episodes if (e["model"], e["task_id"]) not in by_pair]
    if missing or len(job["units"]) != len(episodes):
        raise RuntimeError(f"prepare planned {len(job['units'])} units for {len(episodes)} episodes; missing {missing}")
    return {e["key"]: by_pair[(e["model"], e["task_id"])] for e in episodes}


def render_plan(plan: dict[str, Any]) -> str:
    lines = [f"== stage {plan['run_id']}  (view {plan['view']})"]
    for key, why in plan["skipped"].items():
        lines.append(f"   skipped (started before; --relaunch to run again)  {key}  <- {why}")
    if plan["episodes"]:
        lines.append(f"   {'episode':62} {'cap USD':>8} {'max steps':>9}  {'cap buys (steps, share of max)':32} unit")
        short: dict[str, int] = {}
        for e in plan["episodes"]:
            buys = "no $/step on record"
            if e.get("cap_buys_steps"):
                lo, hi = e["cap_buys_steps"]
                buys = f"{lo}-{hi}"
                if e.get("max_steps"):
                    buys += f" ({100 * lo // e['max_steps']}-{100 * hi // e['max_steps']}%)"
                    if hi < e["max_steps"]:
                        short[e["model"]] = short.get(e["model"], 0) + 1
            lines.append(f"   {e['key']:62} {e['cap_usd']:8,.0f} {str(e.get('max_steps') or '?'):>9}  {buys:32} "
                         f"{plan.get('unit_ids', {}).get(e['key'], '-')}")
        per_model: dict[str, list[float]] = {}
        for e in plan["episodes"]:
            per_model.setdefault(e["model"], []).append(e["cap_usd"])
        for model, caps in per_model.items():
            lines.append(f"   {model}: {len(caps)} episodes x ${caps[0]:,.0f} = ${sum(caps):,.0f} worst case")
            if short.get(model):
                lines.append(f"   {model}: in {short[model]} of {len(caps)} episodes the cap ends the episode before "
                             "max_steps even at the lowest smoke $/step (an episode that runs long is cut by its cap)")
        lines.append(f"   worst case (sum of episode caps): ${plan['worst_case_usd']:,.0f}")
        lines.append(f"   stage cap handed to the coordinator: ${plan['stage_cap_usd']:,.2f}   "
                     f"(run total cap ${plan['total_cap_usd']:,.2f}; other stages hold "
                     f"${sum(plan['held_by_other_stages'].values()):,.2f})")
        topo = plan["topology"]
        lines.append(f"   topology: 1 coordinator VM ({topo['coordinator']}) + {len(topo['workers'])} API worker VM(s)")
        for w in topo["workers"]:
            lines.append(f"     {w['name']}: {w['model']} (group {w['model_group']}), {w['worker_concurrency']} episodes at once")
        lines.append(f"   keys needed: {', '.join(topo['required_credentials'])}")
        n_bad = sum(1 for why in plan["prescored"].values() if why != "ok")
        lines.append(f"   static scores: {len(plan['prescored']) - n_bad}/{len(plan['prescored'])} mazes usable; "
                     f"{plan['prescored_sha']}")
    if plan["problems"]:
        lines.append(f"   NOT LAUNCHABLE ({len(plan['problems'])} problem(s)):")
        lines.extend(f"     - {p}" for p in plan["problems"])
    else:
        lines.append("   launchable: no problem found")
    return "\n".join(lines)


def ledger_entry(plan: dict[str, Any], status: str) -> dict[str, Any]:
    return {
        "status": status, "view": plan["view"], "stage": plan["stage"],
        "episodes": [e["key"] for e in plan["episodes"]],
        "episode_tasks": {e["key"]: [e["model"], e["task_id"]] for e in plan["episodes"]},
        "locally_planned_unit_ids": plan["unit_ids"],
        "stage_cap_usd": plan["stage_cap_usd"], "worst_case_usd": plan["worst_case_usd"],
        "config_sha256": plan["config_sha256"], "code_sha": _git("rev-parse", "HEAD"),
        "ogbench_sha": _git("rev-parse", "HEAD:ogbench"),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _cmd_plan(a: argparse.Namespace) -> int:
    ledger_path = Path(a.ledger)
    ledger = load_ledger(ledger_path)
    concurrency = {k: int(v) for k, v in (item.split("=", 1) for item in a.concurrency)}
    registry = _write_configs().load_models(Path(a.registry) if a.registry else None)
    views = registry["views"] if a.view == "all" else [a.view]
    plans, total_worst, n = [], 0.0, 0
    for view in views:
        out_dir = Path(a.out) / run_id_for(a.stage, view) if a.out else None
        prior = ledger["stages"].get(run_id_for(a.stage, view))
        plan = plan_stage(stage=a.stage, view=view, total_cap_usd=a.total_cap_usd, prescored=a.prescored,
                          difficulty_max=a.difficulty_max, models=a.models, mazes=a.mazes, concurrency=concurrency,
                          relaunch=[k for k in a.relaunch if k.startswith(f"{view}:")], stage_cap_usd=a.stage_cap_usd,
                          prescored_sha=a.prescored_sha, ledger=ledger, out_dir=out_dir, registry=registry)
        plans.append(plan)
        print(render_plan(plan))
        if plan["episodes"]:
            total_worst += plan["worst_case_usd"]
            n += len(plan["episodes"])
            if len(views) > 1:  # a later view of the same dry run sees this one holding its cap
                ledger["stages"][plan["run_id"]] = {"status": "planned", "episodes": [e["key"] for e in plan["episodes"]],
                                                   "stage_cap_usd": plan["stage_cap_usd"]}
        if out_dir is not None and prior is None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "stage.json").write_text(json.dumps({k: v for k, v in plan.items() if k != "config"}, indent=2) + "\n")
    print(f"== {n} episode(s) in {len(plans)} stage(s); worst case ${total_worst:,.0f}; "
          f"run total cap ${a.total_cap_usd:,.2f}")
    if len(views) > 1:
        print("   (one launch is one view: each stage above is its own launch_r3_full.sh launch)")
    bad = [p for p in plans if p["problems"]]
    return 1 if (bad and a.strict) else 0


def _cmd_ledger(a: argparse.Namespace) -> int:
    """Every ledger action reads, checks and writes under one file lock, so two
    launches started at once cannot both take the same headroom or episode."""
    import fcntl

    path = Path(a.ledger)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _ledger_action(a, path)


def _ledger_action(a: argparse.Namespace, path: Path) -> int:
    ledger = load_ledger(path)
    if a.action == "show":
        held = 0.0
        for run_id, stage in ledger["stages"].items():
            held += stage_held_usd(stage)
            print(f"{run_id:28} {stage['status']:10} {len(stage['episodes']):3d} episodes  holds ${stage_held_usd(stage):10,.2f}"
                  f"  (stage cap ${stage['stage_cap_usd']:,.2f})")
            for key, r in (stage.get("episode_results") or {}).items():
                print(f"    {key:60} {str(r.get('status')):9} {str(r.get('outcome')):12} ${float(r.get('charged_usd') or 0):8.2f}")
        print(f"held against the run total: ${held:,.2f}")
        return 0
    if a.action in ("launching", "launched"):
        stage_file = Path(a.stage_json)
        plan = json.loads(stage_file.read_text(encoding="utf-8"))
        existing = ledger["stages"].get(plan["run_id"])
        if a.action == "launching":
            if plan["problems"]:
                raise SystemExit(f"{plan['run_id']} is not launchable: {plan['problems']}")
            if existing is not None:
                raise SystemExit(f"{plan['run_id']} is already in the ledger ({existing['status']}).")
            config = json.loads((stage_file.parent / "run_config.json").read_text(encoding="utf-8"))
            digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
            if digest != plan["config_sha256"]:
                raise SystemExit("The run config changed after planning. Refusing to reserve it.")
            # The plan was checked against the ledger as it was when planned; another
            # launch may have reserved since. Check again against the ledger as it is.
            held = sum(stage_held_usd(s) for s in ledger["stages"].values())
            if held + float(plan["stage_cap_usd"]) > float(plan["total_cap_usd"]) + 1e-9:
                raise SystemExit(
                    f"{plan['run_id']}: stage cap ${plan['stage_cap_usd']:,.2f} + ${held:,.2f} held by other stages is "
                    f"above the run total cap ${plan['total_cap_usd']:,.2f} (another stage was reserved since the plan).")
            taken = started_episodes(ledger)
            twice = sorted(e["key"] for e in plan["episodes"] if e["key"] in taken and e["key"] not in plan.get("relaunch", []))
            if twice:
                raise SystemExit(f"{plan['run_id']}: {len(twice)} episode(s) were started by another stage since the "
                                 f"plan: {twice[:3]} ...")
            ledger["stages"][plan["run_id"]] = ledger_entry(plan, "launching")
        else:
            if existing is None or existing["status"] != "launching":
                raise SystemExit(f"{plan['run_id']} is not in the ledger as launching.")
            existing["status"] = "launched"
        save_ledger(path, ledger)
        return 0
    if a.action == "abandon":
        # The operator's statement that a launch failed before its coordinator
        # prepared the job: no episode started, nothing was spent. Frees the entry.
        stage = ledger["stages"].get(a.run_id)
        if stage is None or stage["status"] != "launching":
            raise SystemExit(f"{a.run_id} is not in the ledger as launching "
                             f"({None if stage is None else stage['status']}); only a failed launch can be abandoned.")
        ledger.setdefault("abandoned", []).append({**ledger["stages"].pop(a.run_id), "run_id": a.run_id})
        save_ledger(path, ledger)
        print(f"{a.run_id}: launching entry removed; its ${stage['stage_cap_usd']:,.2f} is free again")
        return 0
    if a.action == "finalize":
        report = json.loads(Path(a.report).read_text(encoding="utf-8"))
        stage = ledger_finalize(ledger, a.run_id, report)
        save_ledger(path, ledger)
        print(f"{a.run_id}: finalized; charged ${stage['charged_usd']:,.2f} of its ${stage['stage_cap_usd']:,.2f} stage cap")
        return 0
    if a.action == "stage-cap":
        stage = ledger["stages"][a.run_id]
        if stage["status"] != "launched":
            raise SystemExit(f"{a.run_id} is {stage['status']}. Only a running stage can change caps.")
        if not all(v is not None and math.isfinite(v) and v > 0 for v in (a.usd, a.total_cap_usd)):
            raise SystemExit("Both caps must be finite and positive.")
        others = sum(stage_held_usd(s) for rid, s in ledger["stages"].items() if rid != a.run_id)
        if others + a.usd > a.total_cap_usd + 1e-9:
            raise SystemExit(f"stage cap ${a.usd:,.2f} + other stages ${others:,.2f} is above the run total cap "
                             f"${a.total_cap_usd:,.2f}")
        previous = stage_held_usd(stage)
        if bool(a.coordinator) != bool(a.zone) or (a.usd < previous and not a.coordinator):
            raise SystemExit("Use the launcher to confirm a cap decrease with the coordinator.")

        # Keep the ledger locked through the remote update. An ambiguous SSH
        # result must leave the larger amount reserved, in either direction.
        if a.usd > previous:
            stage["stage_cap_usd"] = a.usd
            save_ledger(path, ledger)
        if a.coordinator:
            command = "cd ~/MultiNet-v2.0 && source .venv-multinet/bin/activate && " + shlex.join([
                "python", "-m", "scripts.run_pipeline", "--distributed-role", "coordinator-budget",
                "--artifacts-root", f"artifacts/{a.run_id}", "--budget-action", "set-total-cap",
                "--total-cap-usd", str(a.usd),
            ])
            subprocess.run(["gcloud", "compute", "ssh", a.coordinator, "--zone", a.zone,
                            "--command", command], check=True)
        if a.usd < previous:
            stage["stage_cap_usd"] = a.usd
            save_ledger(path, ledger)
        return 0
    raise SystemExit(f"unknown ledger action {a.action}")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--stage", required=True, help="a short name for this launch; the RUN_ID is r3full-<stage>-<view>")
    p.add_argument("--view", required=True, help="nl | 2d | 3d | all (all: plan only)")
    p.add_argument("--models", nargs="+")
    p.add_argument("--mazes", nargs="+", help="short names, e.g. mix_all (default: all 18)")
    p.add_argument("--concurrency", nargs="+", default=[], metavar="MODEL=N")
    p.add_argument("--relaunch", nargs="+", default=[], metavar="VIEW:MODEL:MAZE")
    p.add_argument("--total-cap-usd", type=float, required=True, help="the cap of the WHOLE run (no default)")
    p.add_argument("--stage-cap-usd", type=float, default=None)
    p.add_argument("--prescored", type=Path, default=None)
    p.add_argument("--prescored-sha", default=None)
    p.add_argument("--difficulty-max", type=float, required=True)
    p.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    p.add_argument("--registry", default=None, help="another models.json (tests); default gridworld/fixtures/r3_full/models.json")
    p.add_argument("--out", default=None, help="write run_config.json + stage.json under <out>/<run id>/")
    p.add_argument("--strict", action="store_true", help="exit 1 when a stage is not launchable")
    p.set_defaults(fn=_cmd_plan)
    q = sub.add_parser("ledger")
    q.add_argument("action", choices=["show", "launching", "launched", "finalize", "stage-cap", "abandon"], nargs="?", default="show")
    q.add_argument("run_id", nargs="?")
    q.add_argument("usd", nargs="?", type=float)
    q.add_argument("--stage-json")
    q.add_argument("--coordinator")
    q.add_argument("--zone")
    q.add_argument("--report")
    q.add_argument("--total-cap-usd", type=float)
    q.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    q.set_defaults(fn=_cmd_ledger)
    a = ap.parse_args(argv)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
