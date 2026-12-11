"""Task helpers for Mechanics-15 (default) and legacy R1 play demos."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from demo.compare import R1ResultCatalog, R2ResultCatalog, r1_task_id
from demo.r1_config import (
    DEFAULT_EXPERIMENT,
    DEFAULT_MANIFEST,
    DEFAULT_PLAY_MODE,
    LEGACY_R1_CONFIG,
    LEGACY_R1_EXPERIMENT,
    LEGACY_R1_MANIFEST,
    PLAY_MODE_ORDER,
    PLAY_MODES,
    R1_CONFIG,
)
from demo.session import MiniGridPlaySession, load_manifest_tasks

_REPO_ROOT = Path(__file__).resolve().parent.parent
_MUJOCO_OK: bool | None = None


def mujoco_available() -> bool:
    """True when this host can draw 3D frames: mujoco imports *and* a GL
    context can render one frame. An import check alone offers 3d on hosts
    with mujoco but no working GL (no OSMesa/EGL, blocked mujoco.dll), where
    the first 3d frame would then fail. Checked once per process."""
    global _MUJOCO_OK
    if _MUJOCO_OK is not None:
        return _MUJOCO_OK
    try:
        from gridworld.render3d.gl import default_mujoco_gl

        default_mujoco_gl()  # must precede the first `import mujoco`
        import mujoco

        model = mujoco.MjModel.from_xml_string("<mujoco/>")
        renderer = mujoco.Renderer(model, 8, 8)
        try:
            renderer.update_scene(mujoco.MjData(model))
            renderer.render()
        finally:
            renderer.close()
    except Exception:
        _MUJOCO_OK = False
    else:
        _MUJOCO_OK = True
    return _MUJOCO_OK


def available_play_modes() -> tuple[str, ...]:
    if mujoco_available():
        return PLAY_MODE_ORDER
    return tuple(m for m in PLAY_MODE_ORDER if PLAY_MODES[m][2] != "mujoco3d")


def canonical_task_id(session: MiniGridPlaySession) -> str:
    row = session.manifest_row_by_path.get(session.task_path)
    if row is not None:
        return row["task_id"]
    if getattr(session, "release", "r2") == "r1":
        return r1_task_id(session.task_path)
    return session.task_path.stem


def _resolve(manifest: str, experiment: str, task_id: str) -> Path:
    for path, row in load_manifest_tasks(_REPO_ROOT / manifest, experiment):
        if row["task_id"] == task_id:
            return path
    raise KeyError(f"Unknown taskId {task_id!r}")


def apply_play_mode(session: MiniGridPlaySession, mode: str) -> None:
    if mode not in PLAY_MODES:
        raise KeyError(f"Unknown play mode {mode!r}")
    if PLAY_MODES[mode][2] == "mujoco3d" and not mujoco_available():
        raise RuntimeError("The 3D view is not available on this server.")

    prev_mode = session.play_mode
    prev_obs = session.config.observation
    prev_fmt = session.config.observation_text_format
    prev_backend = session.backend_name
    observation, text_format, backend, camera = PLAY_MODES[mode]
    try:
        session.play_mode = mode
        session.config.observation = observation
        session.config.observation_text_format = text_format
        if session.backend_name != backend:
            session._reconfigure_backend(backend, camera=camera)
        elif camera:
            session.backend.set_camera(camera)
        if not session._load_task(str(session.task_path)):
            raise RuntimeError(f"Failed to reload task for play mode {mode!r}")
    except Exception:
        # Roll back so a failed 3d switch does not leave a broken backend.
        session.play_mode = prev_mode
        session.config.observation = prev_obs
        session.config.observation_text_format = prev_fmt
        if session.backend_name != prev_backend:
            prev_cam = PLAY_MODES[prev_mode][3]
            session._reconfigure_backend(prev_backend, camera=prev_cam)
        session._load_task(str(session.task_path))
        raise


def cycle_play_mode(session: MiniGridPlaySession) -> str:
    modes = available_play_modes()
    cur = session.play_mode if session.play_mode in modes else modes[0]
    nxt = modes[(modes.index(cur) + 1) % len(modes)]
    apply_play_mode(session, nxt)
    return nxt


def create_play_session(
    task_id: str,
    *,
    catalog: R2ResultCatalog,
    play_mode: str = DEFAULT_PLAY_MODE,
) -> MiniGridPlaySession:
    observation, text_format, backend, camera = PLAY_MODES[play_mode]
    session = MiniGridPlaySession(
        task_path=str(_resolve(DEFAULT_MANIFEST, DEFAULT_EXPERIMENT, task_id)),
        config=dataclasses.replace(
            R1_CONFIG,
            observation=observation,
            observation_text_format=text_format,
        ),
        manifest=DEFAULT_MANIFEST,
        experiment=DEFAULT_EXPERIMENT,
        backend=backend,
        camera=camera,
        result_catalog=catalog,
    )
    session.task_list_locked = True
    session.play_mode = play_mode
    session.release = "r2"
    return session


def create_legacy_r1_session(task_id: str, *, catalog: R1ResultCatalog) -> MiniGridPlaySession:
    path = _resolve(LEGACY_R1_MANIFEST, LEGACY_R1_EXPERIMENT, task_id)
    if task_id not in catalog:
        raise KeyError(f"Task {task_id!r} is not in the R1 results table")
    session = MiniGridPlaySession(
        task_path=str(path),
        config=dataclasses.replace(LEGACY_R1_CONFIG),
        manifest=LEGACY_R1_MANIFEST,
        experiment=LEGACY_R1_EXPERIMENT,
        result_catalog=catalog,
    )
    session.task_list_locked = True
    session.play_mode = "2d"
    session.release = "r1"
    return session


def list_play_tasks(catalog: R2ResultCatalog) -> list[dict]:
    out = []
    for _path, row in load_manifest_tasks(_REPO_ROOT / DEFAULT_MANIFEST, DEFAULT_EXPERIMENT):
        if row["task_id"] not in catalog:
            continue  # one stale catalog must not take the whole list down
        cmp = catalog.lookup(row["task_id"])
        out.append(
            {
                "taskId": row["task_id"],
                "optimalSteps": cmp.optimal_steps,
                "gridSize": cmp.grid_size,
                "mazeCategory": row.get("maze_category"),
            }
        )
    return out


def list_legacy_r1_tasks(catalog: R1ResultCatalog) -> list[dict]:
    out = []
    for _path, row in load_manifest_tasks(_REPO_ROOT / LEGACY_R1_MANIFEST, LEGACY_R1_EXPERIMENT):
        tid = row["task_id"]
        if tid not in catalog:
            continue
        cmp = catalog.lookup(tid)
        out.append(
            {
                "taskId": tid,
                "optimalSteps": cmp.optimal_steps,
                "gridSize": cmp.grid_size,
                "mazeCategory": row.get("maze_category"),
            }
        )
    return out
