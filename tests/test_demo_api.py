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
    sizes = []
    for i in range(60):
        res = client.post(f"/api/game/{gid}/action", json={"action": "TURN_LEFT" if i % 2 else "TURN_RIGHT"})
        assert res.status_code == 200
        sizes.append(len(res.content))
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
