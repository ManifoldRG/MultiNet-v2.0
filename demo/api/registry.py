"""In-memory game session registry.

Each game runs on its own single worker thread. A 3D game's GL context
belongs to the thread that created it, so every call for a game (start,
moves, view switches, close) must run on that game's thread. One thread per
game keeps that guarantee without making one player's slow 3D frame hold up
everyone else's moves.
"""

from __future__ import annotations

import asyncio
import functools
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from demo.compare import R1ResultCatalog, R2ResultCatalog
from demo.r1_config import DEFAULT_PLAY_MODE
from demo.r1_tasks import create_legacy_r1_session, create_play_session
from demo.session import MiniGridPlaySession


class GameClosed(KeyError):
    """The game was closed (expired or evicted) while a request was waiting."""


def _new_thread() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="multinet-game")


@dataclass
class GameEntry:
    game_id: str
    session: MiniGridPlaySession
    thread: ThreadPoolExecutor
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_used: float = field(default_factory=time.time)

    async def run(self, fn, *args, **kwargs):
        """Run ``fn`` on this game's thread."""
        loop = asyncio.get_running_loop()
        try:
            fut = loop.run_in_executor(self.thread, functools.partial(fn, *args, **kwargs))
        except RuntimeError:  # executor already shut down
            raise GameClosed(self.game_id) from None
        return await fut

    def close(self) -> None:
        """Close the session on its own thread (its GL context lives there)
        after any queued call, then let the thread end. Does not block."""
        try:
            self.thread.submit(self.session.close)
        except RuntimeError:
            return
        self.thread.shutdown(wait=False)


class GameRegistry:
    def __init__(self, ttl_seconds: float = 3600.0, max_games: int = 64):
        self.ttl_seconds = ttl_seconds
        self.max_games = max_games
        self.catalog = R2ResultCatalog()
        self.r1_catalog = R1ResultCatalog()
        self._games: dict[str, GameEntry] = {}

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
        """Build a game on a new thread, then register it.

        Nothing is evicted until the new game exists, so a start that fails
        (unknown task, 3D unavailable) never closes another player's game.
        ``prepare(session)`` runs on the new game's thread right after the
        session is built (e.g. to serialize the first response); its result is
        returned with the entry. If either step fails the thread is released
        and the error propagates."""
        thread = _new_thread()
        loop = asyncio.get_running_loop()

        def build():
            session = self._build(task_id, release, play_mode)
            try:
                return session, (prepare(session) if prepare else None)
            except BaseException:
                session.close()
                raise

        try:
            session, prepared = await loop.run_in_executor(thread, build)
        except BaseException:
            thread.shutdown(wait=False)
            raise
        self._purge()
        self._evict_overflow()
        entry = GameEntry(game_id=uuid.uuid4().hex, session=session, thread=thread)
        self._games[entry.game_id] = entry
        return entry, prepared

    def get(self, game_id: str) -> GameEntry:
        # Closing is non-blocking (it is queued on each game's own thread),
        # so expired games are cleaned up on every lookup, not only on start.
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
