"""FastAPI surface for the MultiNet web MiniGrid player.

    python -m uvicorn demo.api.app:app --reload --app-dir .

``release=r2`` (default) = Mechanics-15. ``release=r1`` = legacy R1 set
(for the website's early preview page).

Environment:
  MULTINET_SETTINGS_EDITABLE  default on: players can switch the view
                              (2d / coords / ascii / json / 3d) with
                              /play-mode or key 0 of /setting. Other axes stay
                              fixed. Set to 0 to freeze the view too.
  MULTINET_CORS_ORIGINS       comma-separated allowed origins.
  MULTINET_MAX_GAMES          live games per instance (default 64).
  MULTINET_MAX_3D_SCENES      3D scenes kept loaded at once (default 4); other
                              3D games rebuild theirs on their next move.
  MULTINET_R2_RESULTS_JSON    Mechanics-15 results catalog to compare against
                              (default: the vendored
                              demo/data/mechanics_15_results_catalog.json).
  MUJOCO_GL                   egl / osmesa / glfw for the 3D view.
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np

from demo.api.registry import GameClosed, GameRegistry
from demo.api.view import (
    is_allowed_action,
    serialize_model_view,
    serialize_settings,
    serialize_task,
    serialize_trajectory,
    serialize_view,
)
from demo.fx import effects_for_dispatch
from demo.r1_config import DEFAULT_PLAY_MODE, PLAY_MODES
from demo.r1_tasks import (
    PlayModeUnavailable,
    apply_play_mode,
    available_play_modes,
    cycle_play_mode,
    list_legacy_r1_tasks,
    list_play_tasks,
)
from demo.sounds import sfx_for_dispatch


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_origins(name: str, default: str) -> list[str]:
    return [p.strip() for p in os.environ.get(name, default).split(",") if p.strip()]


SETTINGS_EDITABLE = _env_flag("MULTINET_SETTINGS_EDITABLE", default=True)
_CORS_ORIGINS = _env_origins(
    "MULTINET_CORS_ORIGINS",
    "http://127.0.0.1:5500,http://localhost:5500,http://127.0.0.1:8899,http://localhost:8899",
)

registry = GameRegistry(
    max_games=int(os.environ.get("MULTINET_MAX_GAMES", "64")),
    max_3d_scenes=int(os.environ.get("MULTINET_MAX_3D_SCENES", "4")),
)


@asynccontextmanager
async def _lifespan(_app):
    # The 3D check draws a test frame (once per process). Do it on the game
    # thread: every other thread that draws holds on to its own GL memory.
    await registry.run(available_play_modes)
    yield
    registry.close_all()


app = FastAPI(title="MultiNet MiniGrid Game API", version="0.2.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

class StartBody(BaseModel):
    taskId: str
    release: Literal["r1", "r2"] = "r2"
    playMode: Optional[str] = None


class ActionBody(BaseModel):
    action: str


class NavigateBody(BaseModel):
    delta: Literal[-1, 1]


class SettingBody(BaseModel):
    key: str


class PlayModeBody(BaseModel):
    mode: str


_GONE = "Unknown or expired gameId"


def _get(game_id: str):
    try:
        return registry.get(game_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=_GONE) from None


async def _run(entry, fn, *args):
    """Run ``fn`` on the game thread (see demo/api/registry.py)."""
    try:
        return await entry.run(fn, *args)
    except GameClosed:
        raise HTTPException(status_code=404, detail=_GONE) from None


async def _run_locked(game_id: str, fn, *args):
    entry = _get(game_id)
    async with entry.lock:
        return await _run(entry, fn, entry, *args)


def _catalog_for(session) -> object:
    return registry.r1_catalog if getattr(session, "release", "r2") == "r1" else registry.catalog


def _check_play_mode(mode: str) -> None:
    """400 for a mode that does not exist, 503 for one this server cannot
    draw (3d without a working MuJoCo/GL)."""
    if mode not in PLAY_MODES:
        raise HTTPException(status_code=400, detail=f"Unknown playMode {mode!r}")
    if mode not in available_play_modes():
        raise HTTPException(status_code=503, detail="The 3D view is not available on this server.")


def _switch_failed(exc: Exception) -> HTTPException:
    if isinstance(exc, PlayModeUnavailable):
        # Refused before anything changed: the game carries on as it was.
        return HTTPException(status_code=409, detail=str(exc))
    # The switch itself failed; apply_play_mode restored the previous view
    # and restarted the maze in it.
    return HTTPException(status_code=503, detail=f"Could not switch view: {exc}")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.get("/api/game/tasks")
def list_tasks(release: Literal["r1", "r2"] = Query("r2")) -> dict:
    if release == "r1":
        return {"tasks": list_legacy_r1_tasks(registry.r1_catalog)}
    return {"tasks": list_play_tasks(registry.catalog)}


@app.post("/api/game/start")
async def start_game(body: StartBody) -> dict:
    play_mode = body.playMode or DEFAULT_PLAY_MODE
    if body.release == "r2":
        _check_play_mode(play_mode)

    def first_response(session) -> dict:
        return {
            "task": serialize_task(session),
            "view": serialize_view(session, catalog=_catalog_for(session), include_static=True),
            "settings": serialize_settings(session, editable=SETTINGS_EDITABLE),
        }

    try:
        entry, payload = await registry.start(
            body.taskId, release=body.release, play_mode=play_mode, prepare=first_response
        )
    except PlayModeUnavailable as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
    except Exception as exc:  # e.g. the 3D renderer failing to start
        raise HTTPException(status_code=503, detail=f"Could not start the game: {exc}") from exc
    return {"gameId": entry.game_id, **payload}


@app.get("/api/game/{game_id}/settings")
async def game_settings(game_id: str) -> dict:
    entry = _get(game_id)
    return await _run(entry, lambda: serialize_settings(entry.session, editable=SETTINGS_EDITABLE))


@app.post("/api/game/{game_id}/setting")
async def game_setting(game_id: str, body: SettingBody) -> dict:
    return await _run_locked(game_id, _game_setting, body)


def _game_setting(entry, body: SettingBody) -> dict:
    session = entry.session
    # R2: only play mode (key 0). R1: nothing editable.
    if SETTINGS_EDITABLE and getattr(session, "release", "r2") != "r1" and str(body.key) == "0":
        try:
            cycle_play_mode(session)
        except Exception as exc:
            raise _switch_failed(exc) from exc
    return {
        "view": serialize_view(session, catalog=_catalog_for(session), include_static=True),
        "settings": serialize_settings(session, editable=SETTINGS_EDITABLE),
    }


@app.post("/api/game/{game_id}/play-mode")
async def game_play_mode(game_id: str, body: PlayModeBody) -> dict:
    """Switch straight to one view (2d / coords / ascii / json / 3d); the
    website's view buttons use this instead of cycling with key 0."""
    return await _run_locked(game_id, _game_play_mode, body)


def _game_play_mode(entry, body: PlayModeBody) -> dict:
    session = entry.session
    if getattr(session, "release", "r2") == "r1" or not SETTINGS_EDITABLE:
        raise HTTPException(status_code=400, detail="This game's view is fixed.")
    _check_play_mode(body.mode)
    if body.mode != session.play_mode:
        try:
            apply_play_mode(session, body.mode)
        except Exception as exc:
            raise _switch_failed(exc) from exc
    return {
        "view": serialize_view(session, catalog=_catalog_for(session), include_static=True),
        "settings": serialize_settings(session, editable=SETTINGS_EDITABLE),
    }


@app.get("/api/game/{game_id}/model-view")
async def game_model_view(game_id: str) -> dict:
    entry = _get(game_id)
    return await _run(entry, lambda: serialize_model_view(entry.session))


@app.get("/api/game/{game_id}/trajectory")
async def game_trajectory(game_id: str) -> dict:
    entry = _get(game_id)
    return await _run(entry, lambda: serialize_trajectory(entry.session))


@app.post("/api/game/{game_id}/action")
async def game_action(game_id: str, body: ActionBody) -> dict:
    return await _run_locked(game_id, _game_action, body)


def _game_action(entry, body: ActionBody) -> dict:
    session = entry.session
    action = body.action.upper()
    if not is_allowed_action(session, action):
        raise HTTPException(status_code=400, detail=f"Invalid action {action!r}")
    sfx = None
    effects: list = []
    if not session.episode_done:
        prev_state = session.state
        events_before = len(session.event_log)
        # Text views show no picture, so they get no image effects either
        # (no frame render before the move, no tile crops after it).
        pictured = session.config.observation != "text_only"
        prev_rgb = None
        if pictured and session.backend.is_configured:
            prev_rgb = np.asarray(session.backend.render(), dtype=np.uint8)
        session._dispatch_token(action)
        sfx = sfx_for_dispatch(session, events_before, prev_state)
        if pictured:
            effects = effects_for_dispatch(
                session, action, prev_state, events_before, prev_rgb=prev_rgb
            )
    return {
        "view": serialize_view(session, catalog=_catalog_for(session)),
        "sfx": sfx,
        "effects": effects,
    }


@app.post("/api/game/{game_id}/reset")
async def game_reset(game_id: str) -> dict:
    return await _run_locked(game_id, _game_reset)


def _game_reset(entry) -> dict:
    entry.session._reset_env()
    return {
        "view": serialize_view(entry.session, catalog=_catalog_for(entry.session), include_static=True),
        "sfx": "restart",
    }


@app.post("/api/game/{game_id}/navigate")
async def game_navigate(game_id: str, body: NavigateBody) -> dict:
    return await _run_locked(game_id, _game_navigate, body)


def _game_navigate(entry, body: NavigateBody) -> dict:
    entry.session._load_adjacent_task(body.delta)
    return {
        "task": serialize_task(entry.session),
        "view": serialize_view(entry.session, catalog=_catalog_for(entry.session), include_static=True),
        "sfx": "navigate",
    }
