"""The web game API (demo/api): play modes, 3D availability, response size.

These cover what the website relies on: every representation can be chosen,
a server that cannot draw 3D says so instead of failing, and text-mode
responses stay the same size however long the game runs.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import demo.r1_tasks as r1_tasks
from demo.api import app as api

TEXT_MODES = ("coords", "ascii", "json")


@pytest.fixture()
def client():
    with TestClient(api.app) as c:
        yield c


def _first_task(client) -> str:
    return client.get("/api/game/tasks").json()["tasks"][0]["taskId"]


def _start(client, **body) -> dict:
    res = client.post("/api/game/start", json={"taskId": _first_task(client), **body})
    assert res.status_code == 200, res.text
    return res.json()


def _no_3d(monkeypatch):
    monkeypatch.setattr(r1_tasks, "_MUJOCO_OK", False)


def test_default_release_is_the_multi_domain_set(client):
    tasks = client.get("/api/game/tasks").json()["tasks"]
    assert len(tasks) == 15
    assert all(t["taskId"].startswith("mech15_") for t in tasks)


@pytest.mark.parametrize("mode", TEXT_MODES + ("2d",))
def test_play_mode_switches_to_each_mode(client, mode):
    game = _start(client)
    res = client.post(f"/api/game/{game['gameId']}/play-mode", json={"mode": mode})
    assert res.status_code == 200, res.text
    view = res.json()["view"]
    assert view["playMode"] == mode
    if mode in TEXT_MODES:
        assert view["observation"] == "text_only"
        assert view["gridImage"] in (None, "")
        assert [s["title"] for s in view["textSections"]][-1] == "Current observation"
    else:
        assert view["gridImage"].startswith("data:image/png")


def test_unknown_play_mode_is_a_400(client):
    game = _start(client)
    res = client.post(f"/api/game/{game['gameId']}/play-mode", json={"mode": "4d"})
    assert res.status_code == 400


def test_early_preview_games_cannot_switch_mode(client):
    tid = client.get("/api/game/tasks?release=r1").json()["tasks"][0]["taskId"]
    game = client.post("/api/game/start", json={"taskId": tid, "release": "r1"}).json()
    res = client.post(f"/api/game/{game['gameId']}/play-mode", json={"mode": "ascii"})
    assert res.status_code == 400


def test_3d_is_refused_cleanly_without_a_renderer(client, monkeypatch):
    _no_3d(monkeypatch)
    tid = _first_task(client)
    res = client.post("/api/game/start", json={"taskId": tid, "playMode": "3d"})
    assert res.status_code == 503
    game = _start(client)
    assert "3d" not in game["settings"]["axes"][0]["choices"]
    res = client.post(f"/api/game/{game['gameId']}/play-mode", json={"mode": "3d"})
    assert res.status_code == 503
    # The game is still usable in the mode it had.
    res = client.post(f"/api/game/{game['gameId']}/action", json={"action": "TURN_LEFT"})
    assert res.status_code == 200
    assert res.json()["view"]["playMode"] == "2d"


@pytest.mark.parametrize("mode", TEXT_MODES)
def test_text_mode_responses_do_not_grow_with_the_game(client, mode):
    game = _start(client, playMode=mode)
    gid = game["gameId"]
    # Turning in place reaches no new state, so lift the stall watchdog: the
    # game must really run 60 moves, not end at the 30-move stall limit.
    api.registry._games[gid].session._stall = None
    sizes = []
    for i in range(60):
        res = client.post(f"/api/game/{gid}/action", json={"action": "TURN_LEFT" if i % 2 else "TURN_RIGHT"})
        assert res.status_code == 200
        sizes.append(len(res.content))
    assert res.json()["view"]["stepCount"] == 60
    assert not res.json()["view"]["done"]
    # Turning in place: the observation text is the same length every step.
    assert max(sizes) <= sizes[0] * 1.2, sizes[::10]
    # The full history is still there, on demand.
    sections = client.get(f"/api/game/{gid}/model-view").json()["sections"]
    assert len(json.dumps(sections)) > max(sizes)


def test_only_play_mode_is_marked_editable(client):
    axes = _start(client)["settings"]["axes"]
    assert [a["key"] for a in axes if a["editable"]] == ["0"]


def test_task_list_skips_rows_missing_from_the_catalog(client, monkeypatch):
    catalog = api.registry.catalog
    first = _first_task(client)
    real = type(catalog).__contains__
    monkeypatch.setattr(type(catalog), "__contains__", lambda self, tid: tid != first and real(self, tid))
    tasks = client.get("/api/game/tasks").json()["tasks"]
    assert first not in [t["taskId"] for t in tasks]
    assert len(tasks) == 14


def test_3d_game_started_in_3d_keeps_playing(client):
    """The 3D renderer's GL context belongs to the thread that made it; /start
    and /action must use the same one (this used to hang on the first move)."""
    if not r1_tasks.mujoco_available():
        pytest.skip("no 3D renderer on this host")
    game = _start(client, playMode="3d")
    assert game["view"]["startMapImage"].startswith("data:image/png")
    gid = game["gameId"]
    for action in ("MOVE_FORWARD", "TURN_RIGHT", "MOVE_FORWARD"):
        res = client.post(f"/api/game/{gid}/action", json={"action": action})
        assert res.status_code == 200
        view = res.json()["view"]
        assert view["gridImage"].startswith("data:image/png")
        assert "startMapImage" not in view  # sent once per maze, not every move


def test_a_failed_start_does_not_evict_a_live_game(client, monkeypatch):
    game = _start(client)
    gid = game["gameId"]
    # Full: the next successful start would evict the oldest game.
    monkeypatch.setattr(api.registry, "max_games", len(api.registry._games))
    res = client.post("/api/game/start", json={"taskId": "mech15_no_such_maze"})
    assert res.status_code == 404
    res = client.post(f"/api/game/{gid}/action", json={"action": "TURN_LEFT"})
    assert res.status_code == 200


@pytest.mark.parametrize("mode", TEXT_MODES)
def test_text_modes_get_no_image_effects(client, monkeypatch, mode):
    called = []
    monkeypatch.setattr(api, "effects_for_dispatch", lambda *a, **k: called.append(1) or [{"tileImage": "x"}])
    game = _start(client, playMode=mode)
    res = client.post(f"/api/game/{game['gameId']}/action", json={"action": "MOVE_FORWARD"})
    assert res.status_code == 200
    assert res.json()["effects"] == [] and not called
    game = _start(client, playMode="2d")
    client.post(f"/api/game/{game['gameId']}/action", json={"action": "MOVE_FORWARD"})
    assert called  # pictured views still get them


def test_task_list_survives_a_partial_catalog_row(client, monkeypatch):
    catalog = api.registry.catalog
    first = _first_task(client)
    real = type(catalog).lookup

    def lookup(self, tid, modality="2d"):
        if tid == first:
            raise KeyError(tid)  # task present, a model row missing
        return real(self, tid, modality)

    monkeypatch.setattr(type(catalog), "lookup", lookup)
    res = client.get("/api/game/tasks")
    assert res.status_code == 200
    assert len(res.json()["tasks"]) == 14


def test_step_cap_does_not_depend_on_the_comparison_rows():
    from demo.compare import R2ResultCatalog

    catalog = R2ResultCatalog()
    tid = next(iter(catalog._tasks))
    catalog._modalities["2d"].pop(tid)  # comparison gone, metadata intact
    assert catalog.optimal_steps(tid) > 0


def test_expired_games_are_closed_on_the_next_request(client):
    old = _start(client)["gameId"]
    new = _start(client)["gameId"]
    api.registry._games[old].last_used = 0
    assert client.get(f"/api/game/{new}/settings").status_code == 200
    assert old not in api.registry._games
    assert client.post(f"/api/game/{old}/action", json={"action": "TURN_LEFT"}).status_code == 404


def test_all_games_share_one_thread(client):
    """A thread that has drawn in 3D keeps ~115 MB, so a thread per game ran
    the server out of memory."""
    import threading

    gids = [_start(client)["gameId"] for _ in range(3)]
    seen = {client.portal.call(api.registry._games[g].run, threading.get_ident) for g in gids}
    assert len(seen) == 1 and seen != {threading.get_ident()}


def test_only_the_most_recent_3d_scenes_stay_loaded(client, monkeypatch):
    """Over the limit, the least recently used game's scene is unloaded and
    comes back, with the same picture, on its next move."""
    if not r1_tasks.mujoco_available():
        pytest.skip("no 3D renderer on this host")
    monkeypatch.setattr(api.registry, "max_3d_scenes", 2)
    moves = ("TURN_RIGHT", "MOVE_FORWARD", "TURN_LEFT")

    def play(gid, action):
        res = client.post(f"/api/game/{gid}/action", json={"action": action})
        assert res.status_code == 200, res.text
        return res.json()["view"]["gridImage"]

    alone = _start(client, playMode="3d")["gameId"]
    expected = [play(alone, a) for a in moves]
    games = [_start(client, playMode="3d")["gameId"] for _ in range(4)]
    loaded = [api.registry._games[g].session.backend.renderer_loaded for g in games]
    assert loaded == [False, False, True, True]
    # Taking turns, every move of games[0] and games[1] needs a rebuild.
    got = {g: [] for g in games}
    for a in moves:
        for g in games:
            got[g].append(play(g, a))
            assert sum(e.session.backend.renderer_loaded for e in api.registry._games.values()
                       if hasattr(e.session.backend, "renderer_loaded")) <= 2
    assert all(frames == expected for frames in got.values())


def test_mechanics15_maze_opened_by_path_finds_its_results():
    from pathlib import Path

    from demo.compare import R2ResultCatalog, task_id_for_path

    path = Path("ogbench/ogbench/procgen/maze_jsons/M7/18x18_dense_kr_sg_kb_portals_0.json")
    assert task_id_for_path(path, R2ResultCatalog()) == "mech15_M7_18x18_dense_kr_sg_kb_portals_0"
    assert task_id_for_path(path) == "r1_M7_18x18_dense_kr_sg_kb_portals_0"
