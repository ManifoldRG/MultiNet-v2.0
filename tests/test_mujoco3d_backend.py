"""The 3D wrapper must pass state through untouched: same GridState, reward,
termination and info as the bare state backend, every step."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("minigrid")

from gridworld.actions import MiniGridActions as A  # noqa: E402
from gridworld.backends import get_backend  # noqa: E402
from gridworld.backends.minigrid_backend import MiniGridBackend  # noqa: E402
from gridworld.baselines import plan_bfs_path  # noqa: E402
from gridworld.render3d.scene import UnsupportedSpecError, check_supported  # noqa: E402
from gridworld.task_spec import TaskSpecification  # noqa: E402
from maze_test_utils import MAZE_JSON_DIR  # noqa: E402
from render3d_test_utils import CORRIDOR, MECHANISMS, corpus_sample  # noqa: E402

RES = 96
_SET_FIELDS = ("open_doors", "collected_keys", "active_switches", "open_gates", "visible_cells", "explored_cells")


def _canon(state) -> dict:
    d = state.to_dict()
    for name in _SET_FIELDS:
        d[name] = sorted(map(str, d[name]))
    return d


def _assert_lockstep(spec, actions):
    ref = MiniGridBackend(render_mode="rgb_array")
    wrapped = get_backend("mujoco3d", resolution=RES)
    ref.configure(spec)
    wrapped.configure(spec)
    try:
        _, s_ref, i_ref = ref.reset(seed=spec.seed)
        frame, s_w, i_w = wrapped.reset(seed=spec.seed)
        assert frame.shape == (RES, RES, 3) and frame.dtype == np.uint8
        assert _canon(s_w) == _canon(s_ref) and i_w == i_ref
        for action in actions:
            _, r1, t1, u1, s1, i1 = ref.step(action)
            frame, r2, t2, u2, s2, i2 = wrapped.step(action)
            assert (r2, t2, u2, i2) == (r1, t1, u1, i1)
            assert _canon(s2) == _canon(s1)
            assert wrapped.door_states() == ref.door_states()
            assert frame.shape == (RES, RES, 3)
            if t1 or u1:
                break
    finally:
        wrapped.close()
        ref.close()


@pytest.mark.parametrize("path", corpus_sample(), ids=lambda p: p.stem)
def test_bfs_plan_replays_identically_through_wrapper(path):
    spec = TaskSpecification.from_json(str(path))
    plan = plan_bfs_path(spec)
    assert plan.success
    _assert_lockstep(spec, plan.actions)


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("path", corpus_sample(), ids=lambda p: p.stem)
def test_random_actions_replay_identically_through_wrapper(path, seed):
    spec = TaskSpecification.from_json(str(path))
    rng = random.Random(f"{path.stem}-{seed}")
    _assert_lockstep(spec, [rng.randrange(7) for _ in range(60)])


@pytest.mark.slow
@pytest.mark.parametrize(
    "path", sorted(MAZE_JSON_DIR.rglob("*.json")), ids=lambda p: f"{p.parent.name}/{p.stem}"
)
def test_full_corpus_bfs_replays_identically_through_wrapper(path):
    spec = TaskSpecification.from_json(str(path))
    try:
        check_supported(spec)
    except UnsupportedSpecError as exc:
        pytest.skip(f"never drawn in 3D: {exc}")  # e.g. pushable blocks
    _assert_lockstep(spec, plan_bfs_path(spec).actions)


def test_corridor_reaches_goal_and_toggling_an_open_door_changes_nothing():
    spec = TaskSpecification.from_dict(CORRIDOR)
    backend = get_backend("mujoco3d", resolution=RES)
    backend.configure(spec)
    backend.reset(seed=0)
    try:
        for action in (A.MOVE_FORWARD, A.PICKUP):
            backend.step(int(action))
        closed = backend.render().copy()
        opened = backend.step(int(A.TOGGLE))[0].copy()
        assert not np.array_equal(closed, opened)
        # PR #57 rulebook: TOGGLE on an open door is a no-op, so the frame is reused.
        again, _r, _t, _u, state, _i = backend.step(int(A.TOGGLE))
        assert backend.door_states() == {"d1": True} and "d1" in state.open_doors
        assert np.array_equal(opened, again)
        for _ in range(3):
            *_, state, _info = backend.step(int(A.MOVE_FORWARD))
        assert state.goal_reached
    finally:
        backend.close()


def test_render_is_cached_until_state_or_camera_changes(monkeypatch):
    backend = get_backend("mujoco3d", resolution=RES)
    backend.configure(TaskSpecification.from_dict(CORRIDOR))
    backend.reset(seed=0)
    try:
        calls = []
        real_render = backend._renderer.render
        monkeypatch.setattr(
            backend._renderer, "render", lambda s, d, **kw: calls.append(1) or real_render(s, d, **kw)
        )
        first, second = backend.render(), backend.render()
        assert calls == []  # reset already rendered this state
        np.testing.assert_array_equal(first, second)
        backend.set_camera("first_person")
        assert backend.render().shape == (RES, RES, 3) and calls == [1]
        backend.step(int(A.TURN_LEFT))
        assert calls == [1, 1]
    finally:
        backend.close()


def test_render_hands_out_a_copy_of_the_cached_frame():
    """Like MiniGrid, each render() is the caller's own array: drawing on one
    must not change the next frame of the same state (the cache)."""
    backend = get_backend("mujoco3d", resolution=RES)
    backend.configure(TaskSpecification.from_dict(CORRIDOR))
    backend.reset(seed=0)
    try:
        first = backend.render()
        pristine = first.copy()
        first[:4, :4] = (255, 0, 255)  # a consumer draws an overlay
        second = backend.render()
        assert not np.shares_memory(first, second)
        np.testing.assert_array_equal(second, pristine)
    finally:
        backend.close()


def test_configure_rejects_unsupported_spec_before_touching_state_backend():
    d = copy.deepcopy(CORRIDOR)
    d["mechanisms"] = {"blocks": [{"id": "b1", "position": [4, 1]}]}
    backend = get_backend("mujoco3d", resolution=RES)
    with pytest.raises(UnsupportedSpecError, match="blocks"):
        backend.configure(TaskSpecification.from_dict(d))
    assert not backend.is_configured and not backend.state_backend.is_configured


def test_configure_with_bad_colour_leaves_backend_still_playable():
    """I3: check_supported must reject unknown colours before configure()
    touches the state backend or closes the current renderer."""
    backend = get_backend("mujoco3d", resolution=RES)
    backend.configure(TaskSpecification.from_dict(CORRIDOR))
    backend.reset(seed=0)
    try:
        bad = copy.deepcopy(CORRIDOR)
        bad["task_id"] = "render3d_corridor_bad_colour"
        bad["mechanisms"]["keys"][0]["color"] = "chartreuse"
        with pytest.raises(UnsupportedSpecError, match="colour"):
            backend.configure(TaskSpecification.from_dict(bad))
        assert backend.render().shape == (RES, RES, 3)
        assert backend.state_backend.task_spec.task_id == "render3d_corridor"
    finally:
        backend.close()


def test_configure_is_atomic_when_the_new_renderer_fails_to_build(monkeypatch):
    """If building the new SceneRenderer raises (GL context, scene compile),
    the backend must stay on the OLD task: state backend, task_spec and the
    old renderer untouched, still rendering and stepping."""
    from gridworld.render3d import renderer as renderer_mod

    backend = get_backend("mujoco3d", resolution=RES)
    backend.configure(TaskSpecification.from_dict(CORRIDOR))
    backend.reset(seed=0)
    try:
        before = backend.render().copy()
        other = copy.deepcopy(MECHANISMS)

        class _Boom:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("GL context lost")

        monkeypatch.setattr(renderer_mod, "SceneRenderer", _Boom)
        with pytest.raises(RuntimeError, match="GL context lost"):
            backend.configure(TaskSpecification.from_dict(other))
        monkeypatch.undo()

        assert backend.is_configured
        assert backend.task_spec.task_id == "render3d_corridor"
        assert backend.state_backend.task_spec.task_id == "render3d_corridor"
        np.testing.assert_array_equal(backend.render(), before)
        *_, state, _info = backend.step(int(A.MOVE_FORWARD))
        assert tuple(state.agent_position) == (2, 1)  # the corridor, not the 9x5 room
    finally:
        backend.close()


@pytest.mark.parametrize("switch", ["camera", "tilt"])
def test_a_failed_view_switch_leaves_the_backend_on_its_old_view(monkeypatch, switch):
    """A camera/tilt switch that fails to rebuild the scene must leave the
    backend reporting, and drawing, the view it had."""
    from gridworld.render3d import renderer as renderer_mod
    from gridworld.render3d.cameras import TILT_LEVELS

    backend = get_backend("mujoco3d", resolution=RES)
    backend.configure(TaskSpecification.from_dict(CORRIDOR))
    backend.reset(seed=0)
    try:
        before = backend.render()

        def _boom(*_args, **_kwargs):
            raise RuntimeError("scene compile failed")

        monkeypatch.setattr(renderer_mod, "build_scene", _boom)
        with pytest.raises(RuntimeError, match="scene compile failed"):
            if switch == "camera":
                backend.set_camera("first_person")
            else:
                backend.set_tilt(len(TILT_LEVELS) - 1)
        monkeypatch.undo()
        assert backend.camera == "top_down" and backend.tilt is None
        np.testing.assert_array_equal(backend.render(), before)
    finally:
        backend.close()


@pytest.mark.parametrize("camera", ["top_down", "first_person"])
def test_a_reconfigured_backend_draws_what_a_fresh_one_draws(camera):
    """configure() builds the new renderer before closing the old one. Closing
    a mujoco Renderer frees GL objects in whatever context is current, which
    is then the NEW renderer's: the demo's task switch drew damaged frames."""
    first, second = (TaskSpecification.from_dict(d) for d in (CORRIDOR, MECHANISMS))
    fresh = get_backend("mujoco3d", camera=camera, resolution=RES)
    reused = get_backend("mujoco3d", camera=camera, resolution=RES)
    try:
        fresh.configure(second)
        expected = fresh.reset(seed=0)[0]
        reused.configure(first)
        reused.reset(seed=0)
        reused.configure(second)
        np.testing.assert_array_equal(reused.reset(seed=0)[0], expected)
    finally:
        fresh.close()
        reused.close()


def test_a_reconfigured_start_map_backend_draws_what_a_fresh_one_draws():
    """With start_map the backend holds a second (top-down) renderer, closed
    at the first reset after a task switch, while the view renderer's
    context is current. Both frames must match a fresh backend's."""
    first, second = (TaskSpecification.from_dict(d) for d in (CORRIDOR, MECHANISMS))
    fresh = get_backend("mujoco3d", camera="first_person", resolution=RES, start_map=True)
    reused = get_backend("mujoco3d", camera="first_person", resolution=RES, start_map=True)
    try:
        fresh.configure(second)
        view = fresh.reset(seed=0)[0]
        start_map = fresh.start_map_frame()
        reused.configure(first)
        reused.reset(seed=0)
        reused.configure(second)
        np.testing.assert_array_equal(reused.reset(seed=0)[0], view)
        np.testing.assert_array_equal(reused.start_map_frame(), start_map)
        np.testing.assert_array_equal(reused.render(), view)  # the view renderer survived the map close
    finally:
        fresh.close()
        reused.close()


@pytest.mark.parametrize("camera", ["first_person"])
def test_first_person_pickup_and_switch_toggle_change_the_frame(camera):
    """Pranav's PR #55 measurement: along tier3/key_switch_001's BFS plan, a
    successful PICKUP and a switch TOGGLE each changed 0 first-person pixels
    (both eyes), since both act on the agent's own cell, below the view."""
    path = Path(__file__).resolve().parents[1] / "gridworld" / "tasks" / "tier3" / "key_switch_001.json"
    spec = TaskSpecification.from_dict(json.loads(path.read_text()))
    plan = plan_bfs_path(spec)
    backend = get_backend("mujoco3d", camera=camera, resolution=RES)
    backend.configure(spec)
    backend.reset(seed=spec.seed)
    changed = {}
    try:
        for action, label in zip(plan.actions, plan.action_labels):
            before = backend.render()
            backend.step(action)
            kind = label.split(":")[0]
            if kind in ("pickup", "toggle"):
                changed[kind] = int((backend.render() != before).any(axis=-1).sum())
    finally:
        backend.close()
    assert changed["pickup"] > 0 and changed["toggle"] > 0


def test_close_clears_configured_flag_and_guards_reset_and_step():
    """M8: close() must not leave the backend reporting configured, and
    reset()/step() must fail loudly (not silently reuse a dead renderer)."""
    backend = get_backend("mujoco3d", resolution=RES)
    backend.configure(TaskSpecification.from_dict(CORRIDOR))
    backend.reset(seed=0)
    backend.close()
    assert backend.is_configured is False
    with pytest.raises(RuntimeError, match="must be configured"):
        backend.reset(seed=0)
    with pytest.raises(RuntimeError, match="must be configured"):
        backend.step(0)


def test_registry_wraps_minigrid_by_default():
    backend = get_backend("mujoco3d", camera="first_person", resolution=RES)
    assert isinstance(backend.state_backend, MiniGridBackend)
    assert backend.camera == "first_person"
    assert backend.camera_names == ("top_down", "first_person")
    assert backend.frame_is_grid_aligned is False
    assert backend.observation_shape == (RES, RES, 3)


def test_unknown_camera_rejected():
    with pytest.raises(ValueError, match="unknown camera preset"):
        get_backend("mujoco3d", camera="isometric")


@pytest.mark.parametrize("camera", ["first_person"])
def test_render_turn_animates_between_headings_and_touches_nothing(camera):
    backend = get_backend("mujoco3d", camera=camera, resolution=RES)
    backend.configure(TaskSpecification.from_dict(CORRIDOR))
    try:
        backend.reset(seed=0)
        before = backend.render().copy()  # facing east
        backend.step(int(A.TURN_RIGHT))
        after = backend.render().copy()  # facing south
        state = backend.get_state().to_dict()
        start, middle, end = (backend.render_turn(0, f) for f in (0.0, 0.5, 1.0))
        assert start.tobytes() == before.tobytes()
        assert end.tobytes() == after.tobytes()
        assert middle.tobytes() not in (before.tobytes(), after.tobytes())
        assert backend.get_state().to_dict() == state
        assert backend.render().tobytes() == after.tobytes()
    finally:
        backend.close()


def test_view_turns_with_agent_only_on_heading_following_cameras():
    backend = get_backend("mujoco3d", resolution=RES)
    turning = set()
    for camera in backend.camera_names:
        backend.set_camera(camera)
        if backend.view_turns_with_agent:
            turning.add(camera)
    assert turning == {"first_person"}


def test_tilt_is_display_only_and_steps_through_every_level():
    from gridworld.render3d.cameras import TILT_LEVELS, tilt_wall_height

    backend = get_backend("mujoco3d", camera="top_down", resolution=RES)
    backend.configure(TaskSpecification.from_dict(CORRIDOR))
    try:
        backend.reset(seed=0)
        state = backend.get_state().to_dict()
        assert backend.tilt is None and backend.tilt_levels == len(TILT_LEVELS)
        frames = set()
        for level in range(len(TILT_LEVELS)):
            backend.set_tilt(level)
            assert backend.tilt == level
            assert backend.wall_height_shown == tilt_wall_height(level)
            assert backend.view_turns_with_agent == (level > 0)
            frames.add(backend.render().tobytes())
        assert len(frames) == len(TILT_LEVELS)
        assert backend.get_state().to_dict() == state
        with pytest.raises(ValueError, match="tilt level"):
            backend.set_tilt(len(TILT_LEVELS))
        backend.set_camera("first_person")  # V leaves tilt mode
        assert backend.tilt is None and backend.view_turns_with_agent
        assert backend.wall_height_shown == 1.0
    finally:
        backend.close()


def test_tilt_anchor_levels_render_exactly_like_their_presets():
    from gridworld.render3d.cameras import TILT_LEVELS

    spec = TaskSpecification.from_dict(CORRIDOR)
    anchors = {0: "top_down", len(TILT_LEVELS) - 1: "first_person"}
    for level, preset in anchors.items():
        # start from the other preset, so the tilt level alone sets the view
        other = "first_person" if preset == "top_down" else "top_down"
        tilted = get_backend("mujoco3d", camera=other, resolution=RES)
        plain = get_backend("mujoco3d", camera=preset, resolution=RES)
        try:
            for b in (tilted, plain):
                b.configure(spec)
                b.reset(seed=0)
                b.step(int(A.TURN_RIGHT))
            tilted.set_tilt(level)
            assert tilted.render().tobytes() == plain.render().tobytes(), preset
        finally:
            tilted.close()
            plain.close()


def test_release_renderer_keeps_the_episode_and_its_pictures():
    spec = TaskSpecification.from_dict(CORRIDOR)
    kept = get_backend("mujoco3d", camera="first_person", resolution=RES, start_map=True)
    released = get_backend("mujoco3d", camera="first_person", resolution=RES, start_map=True)
    try:
        for backend in (kept, released):
            backend.configure(spec)
            backend.reset(seed=0)
        for action in (A.TURN_LEFT, A.TURN_RIGHT, A.MOVE_FORWARD, A.MOVE_FORWARD):
            released.release_renderer()
            assert not released.renderer_loaded
            np.testing.assert_array_equal(released.render(), kept.render())  # cached frame, no rebuild
            assert not released.renderer_loaded
            a, b = kept.step(int(action)), released.step(int(action))
            np.testing.assert_array_equal(a[0], b[0])
            assert _canon(a[4]) == _canon(b[4])
        np.testing.assert_array_equal(kept.start_map_frame(), released.start_map_frame())
        released.release_renderer()
        released.set_camera("top_down")  # while unloaded: the rebuild uses the new view
        kept.set_camera("top_down")
        np.testing.assert_array_equal(released.render(), kept.render())
    finally:
        kept.close()
        released.close()
    with pytest.raises(RuntimeError):
        released.render()  # closed, not merely unloaded
