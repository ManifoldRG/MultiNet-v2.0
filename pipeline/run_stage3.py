"""Stage 3 — runtime runs on the ``interface/`` stack (Stack A, live models).

Builds the state backend (MiniGrid, optionally drawn by the 3D render layer —
see ``RenderSettings``) + ``ExperimentRunner`` for one task, runs a single
episode with a live-model agent, and flushes the canonical ``episode.json``
artifact (plus PNG frames). Baselines are NOT run here — they feed Stage-2
difficulty/canonical paths via the scorer.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Callable, Optional

from interface.config import ExperimentConfig
from interface.episode_log import flush_episode_log
from gridworld.backends import get_backend
from gridworld.render_settings import RenderSettings
from interface.runner import build_runner
from gridworld.task_spec import TaskSpecification


# An agent is any callable mapping chat messages -> model text (optionally
# exposing a ``last_usage`` attribute for token telemetry).
Agent = Callable[[list[dict]], str]


def _spec_with_seed(spec: TaskSpecification, seed: int) -> TaskSpecification:
    """Return a copy of ``spec`` with ``seed`` overridden (runner seeds from it)."""
    if spec.seed == seed:
        return spec
    return dataclasses.replace(spec, seed=seed)


def build_episode_runner(
    task_source: str | Path,
    config: ExperimentConfig,
    seed: int,
    *,
    max_steps: int | None = None,
    render: RenderSettings | None = None,
):
    """Build a configured ``ExperimentRunner`` for one task (no episode run yet).

    Shared by the serial ``run_episode`` (below) and the batch-API lockstep worker,
    which drives the runner through an ``EpisodeStepper`` instead of ``runner.run``.
    Keeping the backend/spec/seed/max_steps wiring in one place ensures both paths
    build an identical runner. ``render`` selects the backend/camera/resolution
    that draws the frames (2D MiniGrid by default).
    """
    render = render or RenderSettings()
    # Parse once and configure once: a 3D configure compiles the MjModel and
    # opens a GL context, so it must not also run on the pre-seed spec.
    spec = TaskSpecification.from_json(str(task_source))
    backend = get_backend(render.backend, **render.backend_kwargs(spec))
    spec = _spec_with_seed(spec, seed)
    if max_steps is not None and spec.max_steps != max_steps:
        spec = dataclasses.replace(spec, max_steps=int(max_steps))
    backend.configure(spec)
    return build_runner(config, backend, spec)


def run_episode(
    task_source: str | Path,
    config: ExperimentConfig,
    agent: Agent,
    seed: int,
    out_dir: str | Path,
    *,
    max_steps: int | None = None,
    provenance: Optional[dict[str, Any]] = None,
    render: RenderSettings | None = None,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run one episode and flush ``episode.json`` into ``out_dir``.

    Returns the in-memory episode dict (the JSON-safe payload written to
    ``out_dir/episode.json``), so callers can derive metrics without re-reading.

    ``provenance`` is additive phase/caps metadata (Task B3: ``pass``,
    ``phase_label``, ``max_tokens``, ``max_model_len``) stamped onto the runner
    result so ``flush_episode_log`` persists it on ``episode.json``. It is never
    part of any input hash.

    With ``checkpoint_path`` the episode so far is written there before every
    model call (stateless chat only: the checkpoint does not hold a chat), so a
    killed process leaves every reply it paid for on disk; ``recover_episode``
    turns that file into an episode directory. Keep the checkpoint if a harness
    failure interrupted a move. A checkpoint left by an earlier killed attempt
    is kept beside it under a ``.killed-<n>`` name, never overwritten.
    """
    runner = build_episode_runner(task_source, config, seed, max_steps=max_steps, render=render)
    on_query = None
    if checkpoint_path is not None and config.chat_history == "stateless":
        from interface.episode_checkpoint import discard_checkpoint, parts_dir, save_checkpoint

        checkpoint_path = Path(checkpoint_path)
        if checkpoint_path.exists():
            n = 1
            while (kept := checkpoint_path.with_name(f"{checkpoint_path.name}.killed-{n}")).exists():
                n += 1
            checkpoint_path.rename(kept)
            if parts_dir(checkpoint_path).exists():
                parts_dir(checkpoint_path).rename(parts_dir(kept))
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        on_query = lambda stepper: save_checkpoint(checkpoint_path, stepper)  # noqa: E731
    result = runner.run(agent, verbose=False, maze_path=str(task_source), on_query=on_query)
    episode = _flush(result, out_dir, provenance)
    interrupted_move = (str(episode.get("end_reason")).startswith("harness_error:")
                        and episode.get("resume_at_query_boundary") is not True)
    if on_query is not None and not interrupted_move:
        discard_checkpoint(checkpoint_path)
    return episode


KILLED_END_REASON = "agent_error:ProcessKilled: recovered from the last checkpoint"


def recover_episode(
    checkpoint_path: str | Path,
    task_source: str | Path,
    config: ExperimentConfig,
    seed: int,
    out_dir: str | Path,
    *,
    max_steps: int | None = None,
    provenance: Optional[dict[str, Any]] = None,
    render: RenderSettings | None = None,
) -> dict[str, Any]:
    """Write the episode directory of a killed run from its checkpoint. No model
    is called: the recorded actions are replayed through a fresh backend (which
    checks every recorded state) and the transcript is flushed with an
    ``agent_error:`` end reason, which ``scripts/resume_from_archive.py`` can
    continue. The checkpoint itself is left in place."""
    from interface.episode_checkpoint import resume_stepper

    runner = build_episode_runner(task_source, config, seed, max_steps=max_steps, render=render)
    stepper = resume_stepper(checkpoint_path, runner=runner, missing_parts_ok=True)
    result = stepper.result()
    result["end_reason"], result["success"] = KILLED_END_REASON, False
    return _flush(result, out_dir, provenance)


def _flush(result: dict[str, Any], out_dir: str | Path, provenance: Optional[dict[str, Any]]) -> dict[str, Any]:
    if provenance:
        for key, value in provenance.items():
            if value is not None:
                result[key] = value

    out_dir = Path(out_dir)
    episode_path = flush_episode_log(result, out_dir)
    return json.loads(episode_path.read_text(encoding="utf-8"))
