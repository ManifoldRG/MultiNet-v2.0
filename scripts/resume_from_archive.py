#!/usr/bin/env python
"""Resume an infra-killed episode from its on-disk archive, under as-run code.

The R1 episode r1_M6_14x14_dense_kr_sg_kb_1 / kimi-k2.6 / seed_0 was killed at
env step 143 by a Moonshot network outage (terminal ``parse_failed`` produced
by empty replies, not by the model). R1-frontier GPT-6 Astra episodes were
killed mid-run by OpenAI billing exhaustion (terminal
``agent_error:RuntimeError: OpenAI API quota exhausted ...``). Both archived
``episode.json`` transcripts have exactly the record shape that
``interface/episode_checkpoint.py`` persists in a query-boundary checkpoint, so
this driver:

1. inserts ``--repo-root`` (a git worktree of the as-run SHA) at ``sys.path[0]``
   BEFORE importing any harness module, so ``interface``/``gridworld`` come
   from the old code;
2. reconstructs the ``TaskSpecification`` from the ``task_spec`` EMBEDDED in
   ``episode.json`` (no manifests/submodules touched);
3. builds a synthetic checkpoint payload from the archive (query counter and
   trailing parse-failure count rebuilt from the query records; the terminal
   infra-kill status — ``parse_failed`` or any ``agent_error:`` — cleared) and
   hands it to the old code's ``resume_stepper``, which replays the recorded
   actions through a fresh backend, verifying position_after/state_after per
   step and rebuilding stall-watchdog state with the old code's
   ``_progress_signature``;
4. ``--mode replay-verify``: prints a verification report and exits 0 only if
   the replayed final state matches the archive's last recorded state;
5. ``--mode continue``: keeps running the live query loop (the Kimi or OpenAI
   agent rebuilt from ``run_inputs.json``'s model config verbatim, OpenAI taking
   ``enable_prompt_cache`` from the experiment when the entry leaves it unset;
   OpenAI also needs ``--spend-cap-usd`` because its spend ledger is per process) and
   flushes full episode artifacts to ``--out-dir`` via the old code's
   ``flush_episode_log``.

The archive directory is never written to; the worktree is never modified.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import tempfile
from pathlib import Path

ARCHIVED_END_REASONS_TO_CLEAR = {"parse_failed"}
# The runner ends an episode with "agent_error:<Type>: ..." only for transport or
# billing failures (interface/runner.py) — an infra outcome, never a model one.
# A resume that was itself cut short ("resume_interrupted:<why>": the new-query
# limit, a transport failure) is the same kind of stop, so it can be resumed again.
INFRA_KILL_PREFIXES = ("agent_error:", "resume_interrupted:")
# Written into a continued episode's directory: which archive it continues.
RESUMED_FROM = "resumed_from.json"
# The stepper's in-progress default (see EpisodeStepper.start()).
IN_PROGRESS_END_REASON = "max_steps"


# --------------------------------------------------------------------------
# Pure helpers (no harness imports; unit-testable from the main checkout).
# --------------------------------------------------------------------------

def drop_superseded(episode_paths: list) -> list:
    """Leave out every episode.json that a continued episode in the same list
    replaces (its directory is named by the other's resumed_from.json), so the
    original and its continuation are not both counted."""
    paths = [Path(p) for p in episode_paths]
    replaced = set()
    for path in paths:
        marker = path.parent / RESUMED_FROM
        if marker.is_file():
            replaced.add(Path(json.loads(marker.read_text(encoding="utf-8"))["archive_dir"]).resolve())
    return [p for p in paths if p.parent.resolve() not in replaced]


def trailing_parse_failures(query_records: list[dict]) -> int:
    """parse_failures resets to 0 on any successfully parsed reply, so the
    live counter equals the number of TRAILING consecutive parse_ok=False
    query records."""
    n = 0
    for rec in reversed(query_records):
        if rec.get("parse_ok"):
            break
        n += 1
    return n


def is_infra_kill(end_reason: object) -> bool:
    """True for archived end reasons this driver may clear and resume."""
    return end_reason in ARCHIVED_END_REASONS_TO_CLEAR or str(end_reason).startswith(
        INFRA_KILL_PREFIXES
    )


def build_checkpoint_payload(episode: dict, *, allow_probe_budget: bool = False) -> dict:
    """A synthetic query-boundary checkpoint equivalent to what the as-run
    process would have saved just before the infra failure killed it, with the
    terminal status cleared so the episode continues as if the lost query were
    re-issued."""
    transcript = episode["transcript"]
    query_records = [r for r in transcript if r.get("kind") == "query"]
    step_records = [r for r in transcript if r.get("kind") == "step"]
    end_reason = episode.get("end_reason")
    harness_stop = str(end_reason).startswith("harness_error:")
    if harness_stop and episode.get("resume_at_query_boundary") is not True:
        raise SystemExit("No confirmed query boundary. Recover the last checkpoint if available.")
    # A probe's hidden step budget is an experimenter stop, not a model outcome:
    # it may be extended, but only when asked for explicitly (--extend-probe-budget).
    if not (harness_stop or is_infra_kill(end_reason) or (allow_probe_budget and end_reason == "probe_budget")):
        raise SystemExit(
            f"archive end_reason={end_reason!r} is not an infra-kill this driver "
            f"knows how to clear (expected one of {sorted(ARCHIVED_END_REASONS_TO_CLEAR)} "
            f"or a {INFRA_KILL_PREFIXES} prefix); refusing to resume a genuinely "
            "finished episode"
        )
    parse_failures = trailing_parse_failures(query_records)
    return {
        "transcript": transcript,
        "seed": episode["task_spec"]["seed"],
        "query_count": len(query_records),
        "parse_failures": parse_failures,
        "consecutive_failures": (
            step_records[-1]["consecutive_failures_after"] if step_records else 0
        ),
        "finished": False,
        "end_reason": IN_PROGRESS_END_REASON,
    }


def rehydrate_agent_messages(transcript: list[dict], archive_dir: Path) -> int:
    """Archived query records store images as {"type": "image", "file": ...}
    references into the archive's queries/ dir. The old flush path only
    understands live {"type": "image_url", ...data URI...} blocks and would
    silently drop the archived references on re-flush. Convert them back so a
    continue-mode flush writes complete artifacts. A PNG missing from the
    archive (the outage-era pull lost queries 134-146's images) becomes an
    explicit text placeholder rather than a silent drop. Reads only; mutates
    the in-memory transcript copy. Returns the count of missing images."""
    missing = 0
    for rec in transcript:
        if rec.get("kind") != "query":
            continue
        qdir = archive_dir / "queries" / f"query_{rec['query_index']:03d}"
        for msg in rec.get("agent_messages", []):
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for blk in content:
                if isinstance(blk, dict) and blk.get("type") == "image" and "file" in blk:
                    png_path = qdir / blk["file"]
                    if png_path.is_file():
                        b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
                        blk.clear()
                        blk["type"] = "image_url"
                        blk["image_url"] = {"url": "data:image/png;base64," + b64}
                    else:
                        missing += 1
                        name = blk["file"]
                        blk.clear()
                        blk["type"] = "text"
                        blk["text"] = f"[image {name} missing from source archive]"
    return missing


def drive_continue_loop(stepper, agent, *, max_new_queries: int, log=print, reset_usage=None):
    """Run live query rounds until the stepper finishes, the cap is hit, or the
    agent dies. Returns ``(new_queries, stopped_early)``; a non-None
    ``stopped_early`` becomes a ``resume_interrupted:`` end_reason.

    A transport failure (socket timeout past the retry budget, non-retryable
    HTTP status) is caught rather than propagated: crashing here would discard
    every paid query of a multi-hour resume, since artifacts are only flushed
    after this loop returns.

    Duck-typed on the as-run code's stepper/agent so it stays importable (and
    testable) from the main checkout.
    """
    new_queries = 0
    stopped_early: str | None = None
    while (messages := stepper.next_query()) is not None:
        if getattr(agent, "exhausted", False):
            stopped_early = "scripted_agent_exhausted"
        elif max_new_queries is not None and new_queries >= max_new_queries:
            stopped_early = f"max_new_queries({max_new_queries})"
        if stopped_early:
            # next_query already reserved this query's index; roll it back so
            # the artifact's query_count equals the applied-query count (same
            # convention resume_stepper uses for an in-flight round).
            stepper.query_count -= 1
            break
        if reset_usage is not None:
            reset_usage(agent)
        try:
            reply = agent.generate(messages)
            stepper.apply_reply(reply)
        except Exception as exc:  # noqa: BLE001 — never lose paid work
            stopped_early = f"agent_error:{type(exc).__name__}: {exc}"[:200]
            log(f"  ABORTING on agent error (artifacts still flushed): {exc}")
            stepper.query_count -= 1
            break
        new_queries += 1
        log(f"  new query {new_queries}: env_step={stepper.state.step_count} "
            f"parsed={stepper.action_queue or 'PARSE-FAIL'}")
    return new_queries, stopped_early


def _render_block(payload: dict) -> dict | None:
    render = payload.get("render")
    if render is None or (isinstance(render, dict) and render.get("backend", "minigrid") == "minigrid"):
        return None
    return render


def recorded_render(episode: dict, run_inputs: dict) -> dict | None:
    """The 3D render block an archive recorded, or None for a 2D archive.

    run_inputs.json and episode.json must record the same block, and a 3D
    backend label needs one: otherwise the driver cannot tell how the frames
    were drawn, so it refuses rather than continue on a guessed backend."""
    from_inputs, from_episode = _render_block(run_inputs), _render_block(episode)
    if from_inputs != from_episode:
        raise SystemExit(
            f"refusing to resume: run_inputs.json render={from_inputs!r} and "
            f"episode.json render={from_episode!r} disagree"
        )
    label = run_inputs.get("backend", "minigrid")
    if from_inputs is None and label != "minigrid":
        raise SystemExit(
            f"refusing to resume: run_inputs.json backend {label!r} names a 3D render, "
            "but no render block records how its frames were drawn"
        )
    return from_inputs


def scripted_action_from_spec(spec: str) -> str:
    prefix = "scripted:"
    if not spec.startswith(prefix) or not spec[len(prefix):]:
        raise SystemExit(f"--agent must look like scripted:<ACTION>, got {spec!r}")
    return spec[len(prefix):]


def build_live_agent(model_cfg: dict, *, timeout: float | None = None,
                     spend_cap_usd: float | None = None, log=print):
    """Rebuild the live agent from the archived run_inputs model config.

    Imports are deferred so that, under main(), they resolve against the as-run
    worktree. Only fields the agent's config dataclass defines pass through;
    fleet routing keys (group, max_in_flight, tasks, ...) are dropped.
    """
    cfg = dict(model_cfg)
    if timeout is not None:
        log(f"  timeout override: {cfg.get('timeout')} -> {timeout}s")
        cfg["timeout"] = timeout
    provider = str(cfg.get("provider") or "kimi").lower()
    if provider == "openai":
        from interface.agents.openai_agent import OpenAIAgent, OpenAIConfig

        if spend_cap_usd is None:
            raise SystemExit(
                "--spend-cap-usd is required to resume an OpenAI episode: the agent's "
                "spend ledger is per process and starts at $0 here, so the archived "
                f"per-run cap (${cfg.get('spend_cap_usd')}) would not bound this resume"
            )
        cfg["spend_cap_usd"] = float(spend_cap_usd)
        allowed = set(OpenAIConfig.__dataclass_fields__)
        return OpenAIAgent(config=OpenAIConfig(**{k: v for k, v in cfg.items() if k in allowed}))
    if provider == "claude":
        from interface.agents.claude import ClaudeAnthropicAgent, ClaudeAnthropicConfig

        if spend_cap_usd is None:
            raise SystemExit("--spend-cap-usd is required to resume a Claude episode (per-process ledger)")
        cfg["spend_cap_usd"] = float(spend_cap_usd)
        allowed = set(ClaudeAnthropicConfig.__dataclass_fields__)
        return ClaudeAnthropicAgent(config=ClaudeAnthropicConfig(**{k: v for k, v in cfg.items() if k in allowed}))
    if provider == "kimi":
        from interface.agents.kimi_k26 import KimiK26Agent, KimiK26Config

        allowed = set(KimiK26Config.__dataclass_fields__)
        return KimiK26Agent(config=KimiK26Config(**{k: v for k, v in cfg.items() if k in allowed}))
    raise SystemExit(f"resume does not support provider {provider!r}")


# --------------------------------------------------------------------------
# Driver.
# --------------------------------------------------------------------------

def _install_repo_root(repo_root: Path) -> None:
    """Make the as-run worktree the ONLY source of harness modules."""
    already = {"interface", "gridworld", "prompting_experiments", "scorer"}
    loaded = [m for m in sys.modules if m.split(".")[0] in already]
    if loaded:
        raise SystemExit(f"harness modules imported before path setup: {loaded}")
    resolved = str(repo_root.resolve())
    # Drop any entry that would shadow the worktree with the live checkout
    # (script dir, cwd, '' etc. all resolve under some other repo root).
    sys.path[:] = [p for p in sys.path if str(Path(p or ".").resolve()) != resolved]
    sys.path.insert(0, resolved)


class _ScriptedAgent:
    """Offline stand-in for the live agent: emits one fixed action in valid
    FINAL_OUTPUT form for ``limit`` queries, then reports itself exhausted."""

    def __init__(self, action: str, reply_cls, limit: int = 2) -> None:
        self.action = action
        self.limit = limit
        self.calls = 0
        self._reply_cls = reply_cls

    @property
    def exhausted(self) -> bool:
        return self.calls >= self.limit

    def generate(self, messages):
        self.calls += 1
        return self._reply_cls(
            text=f"FINAL_OUTPUT: {self.action}",
            usage={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            stop_reason="scripted",
        )


def mismatched_state_keys(replayed: dict, archived: dict) -> list:
    """Keys whose values differ, comparing set-valued fields (collected keys,
    open doors, ...) without regard to order, as the per-step replay check does."""
    from interface.episode_checkpoint import _canonical_state

    a, b = _canonical_state(replayed), _canonical_state(archived)
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def states_match(replayed: dict, archived: dict) -> bool:
    return not mismatched_state_keys(replayed, archived)


STUCK_RULES = {"r3": False, "portal-recovers": True}


def resolve_stuck_rule(exp_cfg: dict, stuck_rule: str | None) -> dict:
    """The archived run's stuck rule (ExperimentConfig.death_portal_recovers), never a guess.

    An archive whose config names the rule keeps it (``--stuck-rule`` may only
    repeat it). One that does not was made before the rule was configurable or
    ran on the default, so ``--stuck-rule`` is required: ``r3`` for R3, its probes
    and the frontier smoke (death portals are walls), ``portal-recovers`` for runs
    on r3_mazes' default.
    """
    exp_cfg = dict(exp_cfg)
    recorded = exp_cfg.get("death_portal_recovers")
    if recorded is None:
        if stuck_rule is None:
            raise SystemExit("the archive's experiment_config does not name a stuck rule: pass --stuck-rule r3 "
                             "(R3, its probes, the frontier smoke) or --stuck-rule portal-recovers")
        exp_cfg["death_portal_recovers"] = STUCK_RULES[stuck_rule]
    elif stuck_rule is not None and STUCK_RULES[stuck_rule] != recorded:
        raise SystemExit(f"--stuck-rule {stuck_rule} contradicts the archive's death_portal_recovers={recorded}")
    return exp_cfg


# A 7x5 room whose goal sits behind a locked red door with its only key behind it;
# a death portal is the one other reachable cell. The R3 rule calls this stuck,
# r3_mazes' default does not, so it tells which rule a runtime applies.
_STUCK_RULE_PROBE_SCENE = {
    "task_id": "stuck_rule_probe", "version": "2.0", "seed": 0, "difficulty_tier": 1, "description": "t",
    "maze": {"dimensions": [7, 5],
             "walls": [[x, y] for x in range(7) for y in range(5) if x in (0, 6) or y in (0, 4)] + [[4, 1], [4, 3]],
             "start": [1, 2], "goal": [5, 2]},
    "mechanisms": {"keys": [{"id": "kR", "position": [5, 3], "color": "red"}],
                   "doors": [{"id": "DR", "position": [4, 2], "color": "red", "requires_key": "red",
                              "initial_state": "locked"}],
                   "switches": [], "gates": [], "blocks": [], "teleporters": [], "hazards": [], "rotating_tiles": [],
                   "rotating_initial_directions": [], "frozen_tiles": [], "freeze_steps": 5,
                   "death_portals": [[2, 3]], "phased_patches": []},
    "rules": {"key_consumption": True}, "goal": {"type": "reach_position", "target": [5, 2]}, "max_steps": 50,
}


def _as_run_default_stuck_rule() -> bool:
    """True if the imported (as-run) runtime counts a reachable death portal as recovery by default."""
    from gridworld.backends.minigrid_backend import MiniGridBackend
    from gridworld.task_spec import TaskSpecification
    from gridworld.world_model import goal_still_reachable

    be = MiniGridBackend(render_mode="rgb_array")
    be.configure(TaskSpecification.from_dict(_STUCK_RULE_PROBE_SCENE))
    be.reset(seed=0)
    env = be.env.unwrapped if hasattr(be.env, "unwrapped") else be.env
    ctx = env._planning_context()
    return bool(goal_still_reachable(ctx, env._read_planner_state(ctx)))


def fit_stuck_rule_to_as_run_code(exp_cfg: dict) -> dict:
    """Hand the rule to as-run code that takes it; older code has a fixed rule, which must match."""
    from dataclasses import fields

    from interface.config import ExperimentConfig

    if "death_portal_recovers" in {f.name for f in fields(ExperimentConfig)}:
        return exp_cfg
    exp_cfg = dict(exp_cfg)
    wanted = exp_cfg.pop("death_portal_recovers")
    applied = _as_run_default_stuck_rule()
    if applied != wanted:
        raise SystemExit(f"refusing to resume: the as-run code's fixed stuck rule is death_portal_recovers={applied}, "
                         f"but the archive needs {wanted}")
    return exp_cfg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--archive-dir", required=True, type=Path,
                    help="the archived seed_<n>/<variant> episode dir (read-only)")
    ap.add_argument("--repo-root", required=True, type=Path,
                    help="worktree of the as-run SHA; inserted at sys.path[0]")
    ap.add_argument("--out-dir", required=True, type=Path,
                    help="fresh dir for resumed-episode artifacts")
    ap.add_argument("--mode", required=True, choices=["replay-verify", "continue"])
    ap.add_argument("--max-new-queries", type=int, default=None,
                    help="stop after this many NEW model queries in continue mode (default: no limit; the "
                         "episode's own step budget and --spend-cap-usd bound it). An episode stopped "
                         "here ends as resume_interrupted and can be resumed again.")
    ap.add_argument("--timeout", type=float, default=None,
                    help="override the archived per-call socket timeout (seconds). "
                         "Client patience only — no effect on sampling or on "
                         "comparability with the as-run episode. The archived 600s "
                         "predates the run_config default for 64k thinking runs "
                         "(the as-run process had the KIMI_TIMEOUT_OVERRIDE hack).")
    ap.add_argument("--spend-cap-usd", type=float, default=None,
                    help="hard spend cap for THIS process; required for OpenAI agents. "
                         "Their ledger is per process and starts at $0, so pass this "
                         "resume's share of the remaining budget, not the archived cap.")
    ap.add_argument("--extend-probe-budget", type=int, default=None,
                    help="continue an episode that ended on its hidden probe_step_budget, with this "
                         "new TOTAL step budget (still hidden from the model)")
    ap.add_argument("--stop-on-doors", default=None,
                    help="comma-separated door ids: end the continued episode (end_reason probe_decision) once any is open")
    ap.add_argument("--stuck-rule", choices=sorted(STUCK_RULES), default=None,
                    help="required when the archive's config does not name the stuck rule: r3 (death portals "
                         "are walls; R3, its probes, the frontier smoke) or portal-recovers (r3_mazes' default)")
    ap.add_argument("--agent", default=None,
                    help="override: scripted:<ACTION> emits that action for 2 "
                         "queries then stops (no API key / spend)")
    args = ap.parse_args()

    archive_dir: Path = args.archive_dir.resolve()
    out_dir: Path = args.out_dir.resolve()
    if not (archive_dir / "episode.json").is_file():
        raise SystemExit(f"no episode.json under {archive_dir}")
    if not (args.repo_root / "interface" / "episode_checkpoint.py").is_file():
        raise SystemExit(f"{args.repo_root} does not look like a harness worktree")
    if out_dir == archive_dir or archive_dir in out_dir.parents:
        raise SystemExit("--out-dir must not point into the archive")

    _install_repo_root(args.repo_root)

    # Old-code imports — only AFTER the worktree owns sys.path[0].
    from gridworld.backends.minigrid_backend import MiniGridBackend
    from gridworld.task_spec import TaskSpecification
    from interface.config import ExperimentConfig
    from interface.episode_checkpoint import resume_stepper
    from interface.episode_log import _json_safe, flush_episode_log, state_snapshot
    from interface.runner import build_runner

    episode = json.loads((archive_dir / "episode.json").read_text(encoding="utf-8"))
    run_inputs = json.loads((archive_dir / "run_inputs.json").read_text(encoding="utf-8"))
    render = recorded_render(episode, run_inputs)

    # Everything derives from the archive: experiment config (incl. stall K and
    # parse-retry caps) from run_inputs, the task (incl. the runtime-capped
    # max_steps) from the embedded task_spec.
    exp_cfg = fit_stuck_rule_to_as_run_code(resolve_stuck_rule(run_inputs["experiment_config"], args.stuck_rule))
    if args.extend_probe_budget is not None:
        if episode.get("end_reason") != "probe_budget":
            raise SystemExit("--extend-probe-budget is only for episodes that ended on probe_budget")
        if args.extend_probe_budget <= int(episode.get("steps_used") or 0):
            raise SystemExit("--extend-probe-budget must exceed the steps already used")
        exp_cfg["probe_step_budget"] = int(args.extend_probe_budget)
    if args.stop_on_doors:
        exp_cfg["probe_stop_on_doors"] = [d.strip() for d in args.stop_on_doors.split(",") if d.strip()]
    config = ExperimentConfig.from_dict(exp_cfg)
    task_spec = TaskSpecification.from_dict(episode["task_spec"])
    if render is None:
        backend, label = MiniGridBackend(render_mode="rgb_array"), "minigrid"
    else:
        # Rebuild the recorded 3D backend, only if this worktree draws the same
        # frames (render version, mujoco, settings, frame size).
        from gridworld.backends import get_backend
        from gridworld.render_settings import RenderSettings

        keys = ("backend", "camera", "resolution", "start_map")
        settings = RenderSettings.from_run_config({"render": {k: render[k] for k in keys if k in render}})
        current = settings.provenance(task_spec)
        if current != render or run_inputs.get("backend") != settings.label:
            raise SystemExit(
                f"refusing to resume: the archive's frames were drawn with render={render!r} "
                f"(backend {run_inputs.get('backend')!r}), but this worktree draws "
                f"render={current!r} (backend {settings.label!r})"
            )
        backend, label = get_backend(settings.backend, **settings.backend_kwargs(task_spec)), settings.label
    print(f"backend: {label}")
    backend.configure(task_spec)
    runner = build_runner(config, backend, task_spec)

    payload = build_checkpoint_payload(episode, allow_probe_budget=args.extend_probe_budget is not None)
    with tempfile.TemporaryDirectory(prefix="resume_ckpt_") as tmp:
        ckpt_path = Path(tmp) / "checkpoint.json"
        ckpt_path.write_text(json.dumps(payload), encoding="utf-8")
        try:
            # resume_stepper replays every recorded action through the fresh
            # backend, verifying position_after AND full state_after per step
            # (positions, event outcomes, env_step_count, collected keys,
            # doors, ...), and rebuilds stall state via _progress_signature.
            stepper = resume_stepper(ckpt_path, runner=runner)
        except ValueError as exc:
            print("REPLAY DIVERGED — the worktree SHA does not reproduce the "
                  "as-run env semantics:")
            print(f"  {exc}")
            return 1

    step_records = [r for r in episode["transcript"] if r.get("kind") == "step"]
    replayed_final = _json_safe(state_snapshot(stepper.state))
    archived_final = episode["final_state"]
    final_matches = states_match(replayed_final, archived_final)
    mismatched_keys = mismatched_state_keys(replayed_final, archived_final)

    report = {
        "steps_replayed": stepper.step_index,
        "archived_steps_used": episode["steps_used"],
        "env_step_count": replayed_final["step_count"],
        "final_position_xy": replayed_final["agent_position"],
        "final_position_row_col": replayed_final["position_row_col"],
        "facing": replayed_final["facing"],
        "collected_keys": replayed_final["collected_keys"],
        "open_doors": replayed_final["open_doors"],
        "stall_count": stepper._stall_watchdog.stall_count if stepper._stall_watchdog else 0,
        "stall_k": stepper.stall_k,
        "queries_counted": stepper.query_count,
        "parse_failures_pending": stepper.parse_failures,
        "consecutive_failures": stepper.consecutive_failures,
        "next_feedback": stepper.last_feedback,
        "divergences": 0 if final_matches and stepper.step_index == episode["steps_used"] else len(mismatched_keys) or 1,
        "final_state_matches_archive": final_matches,
        "mismatched_final_state_keys": mismatched_keys,
    }
    print("=== replay verification ===")
    for key, value in report.items():
        print(f"  {key}: {value}")

    if args.mode == "replay-verify":
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "replay_verification.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        if final_matches and stepper.step_index == episode["steps_used"]:
            print("replay-verify: PASS")
            return 0
        print("replay-verify: FAIL (final state mismatch)")
        return 1

    # ---- continue mode ------------------------------------------------------
    if not final_matches or stepper.step_index != episode["steps_used"]:
        print("refusing to continue from a divergent replay")
        return 1

    from interface.runner import _reset_agent_usage

    if args.agent:
        from interface.agents.reply import Reply
        agent = _ScriptedAgent(scripted_action_from_spec(args.agent), Reply)
    else:
        model_cfg = {**run_inputs["model_config"], **(run_inputs.get("runtime_model_config") or {})}
        # The pipeline derives OpenAI's enable_prompt_cache from the experiment's
        # prompt_cache when the entry leaves it unset (run_pipeline._agent_model_config);
        # inlined because this module imports from the as-run worktree.
        if str(model_cfg.get("provider") or "").lower() == "openai":
            model_cfg.setdefault(
                "enable_prompt_cache",
                bool(run_inputs["experiment_config"].get("prompt_cache", False)),
            )
        agent = build_live_agent(model_cfg, timeout=args.timeout, spend_cap_usd=args.spend_cap_usd)

    new_queries, stopped_early = drive_continue_loop(
        stepper,
        agent,
        max_new_queries=args.max_new_queries,
        reset_usage=_reset_agent_usage,
    )

    result = stepper.result()
    if stopped_early:
        result["end_reason"] = f"resume_interrupted:{stopped_early}"
    # What the as-run pipeline stamped on the episode (the 3D ``render`` block,
    # phase caps): the continued episode is the same run, and a later resume
    # needs the render block to rebuild the backend.
    for key in ("pass", "max_tokens", "max_model_len", "phase_label", "render"):
        if episode.get(key) is not None and result.get(key) is None:
            result[key] = episode[key]
    # Re-attach archived image payloads so the old flush path re-writes the
    # replayed queries' images instead of silently dropping the references.
    missing_images = rehydrate_agent_messages(result["transcript"], archive_dir)
    if missing_images:
        print(f"  note: {missing_images} archived query image(s) were absent from "
              "the archive and recorded as text placeholders")
    episode_path = flush_episode_log(result, out_dir)
    # The continued directory is a complete archive of its own (it can be
    # resumed again), and says which one it replaces so a report counts one.
    (out_dir / "run_inputs.json").write_text(json.dumps(run_inputs, indent=2), encoding="utf-8")
    (out_dir / RESUMED_FROM).write_text(json.dumps({
        "archive_dir": str(archive_dir), "archived_end_reason": episode.get("end_reason"),
        "archived_steps_used": episode.get("steps_used"), "archived_query_count": episode.get("query_count"),
        "new_queries": new_queries,
    }, indent=2), encoding="utf-8")

    print("=== continue outcome ===")
    print(f"  end_reason: {result['end_reason']}")
    print(f"  success: {result['success']}")
    print(f"  steps_used: {result['steps_used']} (archived at {episode['steps_used']})")
    print(f"  query_count: {result['query_count']} (+{new_queries} new)")
    print(f"  artifacts: {episode_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
