"""In-memory game session registry.

Every game runs on one shared worker thread. A 3D game's GL context belongs to
the thread that created it, so every call for a game (start, moves, view
switches, close) must run on the same thread. Sharing one thread also keeps
memory bounded: software GL holds on to about 115 MB in each thread that has
drawn a 3D frame, even after its contexts are closed, so one thread per game
ran the server out of memory.

A live 3D scene is heavy too, so only the ``max_3d_scenes`` most recently used
ones stay loaded. The others are rebuilt on their next move; the game itself is
untouched.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from demo.compare import R1ResultCatalog, R2ResultCatalog
from demo.r1_config import DEFAULT_PLAY_MODE
from demo.r1_tasks import create_legacy_r1_session, create_play_session
from demo.session import MiniGridPlaySession


class GameClosed(KeyError):
    """The game was closed (expired or evicted) while a request was waiting."""


@dataclass
class GameEntry:
    game_id: str
    session: MiniGridPlaySession
    registry: "GameRegistry"
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_used: float = field(default_factory=time.time)
    closed: bool = False

    async def run(self, fn, *args, **kwargs):
        """Run ``fn`` on the game thread."""
        if self.closed:  # expired or evicted while waiting for the lock
            raise GameClosed(self.game_id)

        def call():
            try:
                return fn(*args, **kwargs)
            finally:
                self.registry._limit_3d_scenes(self)

        return await self.registry.run(call)

    def close(self) -> None:
        """Close the session on the game thread, after any queued call. Does
        not block."""
        if self.closed:
            return
        self.closed = True
        self.registry._close_on_game_thread(self)


class GameRegistry:
    def __init__(self, ttl_seconds: float = 3600.0, max_games: int = 64, max_3d_scenes: int = 4):
        self.ttl_seconds = ttl_seconds
        self.max_games = max_games
        self.max_3d_scenes = max(1, max_3d_scenes)
        self.catalog = R2ResultCatalog()
        self.r1_catalog = R1ResultCatalog()
        self._games: dict[str, GameEntry] = {}
        # Games with a loaded 3D scene, least recently used first. Only the
        # game thread touches this.
        self._scenes: OrderedDict[str, GameEntry] = OrderedDict()
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="multinet-games")

    def _close_on_game_thread(self, entry: GameEntry) -> None:
        def close():
            self._scenes.pop(entry.game_id, None)
            entry.session.close()

        self._thread.submit(close)

    async def run(self, fn):
        """Run ``fn()`` on the game thread."""
        return await asyncio.get_running_loop().run_in_executor(self._thread, fn)

    def _limit_3d_scenes(self, used: GameEntry) -> None:
        """After a call for ``used``: unload the least recently used 3D scenes
        over the limit. Runs on the game thread, which owns them."""
        self._scenes.pop(used.game_id, None)
        if getattr(used.session.backend, "renderer_loaded", False):
            self._scenes[used.game_id] = used
        while len(self._scenes) > self.max_3d_scenes:
            _, entry = self._scenes.popitem(last=False)
            release = getattr(entry.session.backend, "release_renderer", None)
            if release is not None:
                release()

    def _build(self, task_id: str, release: str, play_mode: str) -> MiniGridPlaySession:
        if release == "r1":
            return create_legacy_r1_session(task_id, catalog=self.r1_catalog)
        return create_play_session(task_id, catalog=self.catalog, play_mode=play_mode)

    async def start(
        self,
        task_id: str,
        *,
        release: str = "r2",
        play_mode: str = DEFAULT_PLAY_MODE,
        prepare=None,
    ) -> tuple[GameEntry, object]:
        """Build a game on the game thread, then register it.

        Nothing is evicted until the new game exists, so a start that fails
        (unknown task, 3D unavailable) never closes another player's game.
        ``prepare(session)`` runs on the game thread right after the session is
        built (e.g. to serialize the first response); its result is returned
        with the entry. If either step fails the error propagates."""

        def build():
            session = self._build(task_id, release, play_mode)
            try:
                prepared = prepare(session) if prepare else None
            except BaseException:
                session.close()
                raise
            entry = GameEntry(game_id=uuid.uuid4().hex, session=session, registry=self)
            self._limit_3d_scenes(entry)
            return entry, prepared

        entry, prepared = await self.run(build)
        self._purge()
        self._evict_overflow()
        self._games[entry.game_id] = entry
        return entry, prepared

    def get(self, game_id: str) -> GameEntry:
        # Closing is non-blocking (it is queued on the game thread), so expired
        # games are cleaned up on every lookup, not only on start.
        self._purge()
        entry = self._games[game_id]
        entry.last_used = time.time()
        return entry

    def _purge(self) -> None:
        now = time.time()
        for gid in [g for g, e in self._games.items() if now - e.last_used > self.ttl_seconds]:
            self._games.pop(gid).close()

    def _evict_overflow(self) -> None:
        while len(self._games) >= self.max_games:
            oldest_id = min(self._games, key=lambda gid: self._games[gid].last_used)
            self._games.pop(oldest_id).close()

    def close_all(self) -> None:
        for gid in list(self._games):
            self._games.pop(gid).close()
