"""Serialize ``MiniGridPlaySession`` state for the web player."""

from __future__ import annotations

import base64
import io
import json

import numpy as np
from PIL import Image

from demo.compare import R1ResultCatalog, R2ResultCatalog, TaskComparison
from demo.r1_tasks import available_play_modes, canonical_task_id, mujoco_available
from demo.session import SETTINGS_AXES, MiniGridPlaySession, TASK_INSTRUCTION
from demo.theme import recolor_walls
from interface.action_space import EGOCENTRIC_ACTIONS, valid_actions


def _png_data_url(rgb: np.ndarray) -> str:
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8)[:, :, :3], mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _grid_image_b64(session: MiniGridPlaySession) -> str:
    rgb = np.asarray(session.backend.render(), dtype=np.uint8)
    if session.backend.frame_is_grid_aligned:
        rgb = recolor_walls(rgb)
    return _png_data_url(rgb)


def _start_map_b64(session: MiniGridPlaySession) -> str | None:
    """The 3D runs' start map (render.start_map): a top-down view of the
    maze at reset, which the model saw beside its first-person frames."""
    frame_for = getattr(session.backend, "start_map_frame", None)
    rgb = frame_for() if frame_for is not None else None
    return _png_data_url(rgb) if rgb is not None else None


def _comparison(session: MiniGridPlaySession, catalog) -> TaskComparison | None:
    """The models' results for this task and mode, or None when the catalog
    has no row for it (a stale catalog must not fail the request)."""
    tid = canonical_task_id(session)
    if tid not in catalog:
        return None
    try:
        if getattr(session, "release", "r2") == "r1":
            return catalog.lookup(tid)
        return catalog.lookup(tid, session.play_mode)
    except KeyError:
        return None


def serialize_comparison(comparison: TaskComparison) -> dict:
    return {
        "taskId": comparison.task_id,
        "optimalSteps": comparison.optimal_steps,
        "models": [
            {
                "displayName": m.display_name,
                "success": m.success,
                "steps": m.steps,
                "summaryLine": m.summary_line,
            }
            for m in comparison.models
        ],
    }


def serialize_task(session: MiniGridPlaySession) -> dict:
    return {
        "taskId": canonical_task_id(session),
        "description": (session.task_spec.description or "").strip(),
        "instruction": TASK_INSTRUCTION,
        "difficultyTier": session.task_spec.difficulty_tier,
        "optimalSteps": session.optimal_steps,
        "maxSteps": session.state.max_steps,
        "taskIndex": session.task_index,
        "taskCount": len(session.task_list),
    }


def serialize_view(
    session: MiniGridPlaySession,
    *,
    catalog: R2ResultCatalog | R1ResultCatalog,
    include_static: bool = False,
) -> dict:
    """One step's view. Text modes carry only the initial maze and the current
    observation; the full history (which grows every step) is served by
    /model-view. ``include_static`` adds per-maze data that does not change
    between steps (the 3D start map), so /action responses stay small."""
    state = session.state
    stall = session._stall
    observation = session.config.observation
    # Match desktop: text_only modes replace the grid with model-facing text.
    text_only = observation == "text_only"
    view = {
        "playMode": getattr(session, "play_mode", "2d"),
        "observation": observation,
        "gridImage": None if text_only else _grid_image_b64(session),
        "textSections": (
            [
                {"title": title, "text": text}
                for title, text in session._build_model_view_sections(include_history=False)
            ]
            if text_only
            else None
        ),
        "stepCount": state.step_count,
        "maxSteps": state.max_steps,
        "movesRemaining": max(0, state.max_steps - state.step_count),
        "stallRemaining": stall.remaining if stall else None,
        "stallK": stall.k if stall else None,
        "facing": state.agent_direction,
        "lastAction": session.last_action_name,
        "carrying": state.agent_carrying,
        "progress": [
            {
                "prefix": ev.prefix,
                "objectPhrase": ev.object_phrase,
                "suffix": ev.suffix,
                "color": ev.color,
                "icon": ev.icon,
            }
            for ev in session.event_log
        ],
        "done": session.episode_done,
        "success": session.episode_success,
        "endReason": session.end_reason,
        "actions": list(EGOCENTRIC_ACTIONS),
        "optimalSteps": session.optimal_steps,
        "displayReward": session.display_reward,
    }
    if include_static:
        view["startMapImage"] = _start_map_b64(session)
    if session.episode_done:
        comparison = _comparison(session, catalog)
        view["comparison"] = serialize_comparison(comparison) if comparison else None
    return view


def is_allowed_action(session: MiniGridPlaySession, action: str) -> bool:
    return action in valid_actions(session.config.action_space)


def serialize_settings(session: MiniGridPlaySession, *, editable: bool = False) -> dict:
    release = getattr(session, "release", "r2")
    if release == "r1":
        # Legacy R1: show frozen experiment axes, nothing editable.
        editable = False
        axes = [
            {
                "key": key_char,
                "attr": attr,
                "value": getattr(session.config, attr),
                "editable": False,
            }
            for key_char, attr, _choices in SETTINGS_AXES
        ]
        help_text = "Frozen for R1 parity. Tab / Esc to close."
    else:
        # R2 / Mechanics-15: only play mode is editable; 1–7 stay fixed defaults.
        modes = list(available_play_modes())
        axes = [
            {
                "key": "0",
                "attr": "play_mode",
                "value": session.play_mode,
                "choices": modes,
                "editable": editable,
            }
        ] + [
            {
                "key": key_char,
                "attr": attr,
                "value": getattr(session.config, attr),
                "editable": False,  # only play mode (key 0) can change
            }
            for key_char, attr, _choices in SETTINGS_AXES
        ]
        mode_help = "/".join(modes)
        mujoco_note = "" if mujoco_available() else " The 3D view is not available on this server."
        help_text = (
            f"0 cycles play mode ({mode_help}). "
            f"Other settings are frozen.{mujoco_note} Tab / Esc to close."
            if editable
            else "Settings frozen. Tab / Esc to close."
        )
    manifest_row = None
    if session.manifest_mode and session.task_path is not None:
        manifest_row = session.manifest_row_by_path.get(session.task_path)
    return {
        "editable": editable,
        "axes": axes,
        "manifestRow": manifest_row,
        "help": help_text,
    }


def serialize_model_view(session: MiniGridPlaySession) -> dict:
    return {
        "observation": session.config.observation,
        "contextWindow": session.config.context_window,
        "sections": [
            {"title": title, "text": text}
            for title, text in session._build_model_view_sections()
        ],
    }


def serialize_trajectory(session: MiniGridPlaySession) -> dict:
    return json.loads(json.dumps(session.trajectory_dict(), default=str))
