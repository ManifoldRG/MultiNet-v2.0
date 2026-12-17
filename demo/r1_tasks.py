"""Task helpers for Mechanics-15 (default) and legacy R1 play demos."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from demo.compare import R1ResultCatalog, R2ResultCatalog, TaskComparison, task_id_for_path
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
    # Same derivation as the session's step cap (session._load_task), so the
    # cap and the end-of-game comparison always look up the same id.
    return task_id_for_path(session.task_path, getattr(session, "_r1_catalog", None))


def comparison_for(session: MiniGridPlaySession, catalog) -> TaskComparison | None:
    """The models' results for this maze and view, or None when the catalog
    has no complete row for it (a stale catalog must not fail the caller)."""
    tid = canonical_task_id(session)
    if tid not in catalog:
        return None
    try:
        if getattr(session, "release", "r2") == "r1":
            return catalog.lookup(tid)
        return catalog.lookup(tid, session.play_mode)
    except KeyError:
        return None


def _resolve(manifest: str, experiment: str, task_id: str) -> Path:
    for path, row in load_manifest_tasks(_REPO_ROOT / manifest, experiment):
        if row["task_id"] == task_id:
            return path
    raise KeyError(f"Unknown taskId {task_id!r}")


class PlayModeUnavailable(RuntimeError):
    """The view cannot be used for this maze or on this host. Raised before
    anything changes: the game carries on as it was."""


def play_mode_supported(session: MiniGridPlaySession, mode: str) -> bool:
    """Whether ``mode`` can show the session's current maze. 3D needs a
    working renderer and a maze the 3D scene can draw (no blocks or hazards,
    a reach-the-goal task, full observability)."""
    if PLAY_MODES[mode][2] != "mujoco3d":
        return True
    if not mujoco_available():
        return False
    if session.task_spec is None:
        return True
    from gridworld.render3d.scene import UnsupportedSpecError, check_supported

    try:
        check_supported(session.task_spec)
    except UnsupportedSpecError:
        return False
    return True


def apply_play_mode(session: MiniGridPlaySession, mode: str) -> None:
    """Switch the session to another view. Switching restarts the maze: each
    view is its own episode, compared with the models' runs in that view.

    A view this host or maze cannot use raises PlayModeUnavailable before
    anything changes. If the switch itself fails (e.g. the GL context cannot
    be created), the previous view is restored and the maze restarts in it.
    """
    if mode not in PLAY_MODES:
        raise KeyError(f"Unknown play mode {mode!r}")
    if PLAY_MODES[mode][2] == "mujoco3d" and not mujoco_available():
        raise PlayModeUnavailable("The 3D view is not available on this server.")
    if not play_mode_supported(session, mode):
        raise PlayModeUnavailable("This maze has features the 3D view cannot draw.")

    prev_mode = session.play_mode
    prev_obs = session.config.observation
    prev_fmt = session.config.observation_text_format
    prev_backend = session.backend_name
    # The camera the session really has (play_task.py --camera may differ
    # from the play mode's preset), so a rollback restores that one.
    prev_cam = getattr(session.backend, "camera", None) if prev_backend == "mujoco3d" else None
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
            session._reconfigure_backend(prev_backend, camera=prev_cam)
        session._load_task(str(session.task_path))
        raise


def cycle_play_mode(session: MiniGridPlaySession) -> str:
    """Move to the next view this maze supports (skips 3D for mazes the 3D
    scene cannot draw, so cycling never gets stuck retrying it)."""
    modes = tuple(m for m in available_play_modes() if play_mode_supported(session, m))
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
    _require_loaded(session, task_id, play_mode)
    session.task_list_locked = True
    session.play_mode = play_mode
    session.release = "r2"
    return session


def _require_loaded(session: MiniGridPlaySession, task_id: str, play_mode: str) -> None:
    """The constructor reports a maze its backend rejects by leaving the
    session empty; turn that into an error and release the renderer."""
    if session.state is None or session.task_spec is None:
        session.close()
        raise PlayModeUnavailable(f"Task {task_id!r} cannot be shown in the {play_mode!r} view.")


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
    _require_loaded(session, task_id, "2d")
    session.task_list_locked = True
    session.play_mode = "2d"
    session.release = "r1"
    return session


def list_play_tasks(catalog: R2ResultCatalog) -> list[dict]:
    out = []
    for _path, row in load_manifest_tasks(_REPO_ROOT / DEFAULT_MANIFEST, DEFAULT_EXPERIMENT):
        # One stale or partial catalog row must not take the whole list down.
        if row["task_id"] not in catalog:
            continue
        try:
            cmp = catalog.lookup(row["task_id"])
        except KeyError:
            continue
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
        try:
            cmp = catalog.lookup(tid)
        except KeyError:
            continue
        out.append(
            {
                "taskId": tid,
                "optimalSteps": cmp.optimal_steps,
                "gridSize": cmp.grid_size,
                "mazeCategory": row.get("maze_category"),
            }
        )
    return out
