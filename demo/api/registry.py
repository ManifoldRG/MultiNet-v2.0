"""In-memory game session registry."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field

from demo.compare import R1ResultCatalog, R2ResultCatalog
from demo.r1_config import DEFAULT_PLAY_MODE
from demo.r1_tasks import create_legacy_r1_session, create_play_session
from demo.session import MiniGridPlaySession


@dataclass
class GameEntry:
    game_id: str
    session: MiniGridPlaySession
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_used: float = field(default_factory=time.time)


class GameRegistry:
    def __init__(self, ttl_seconds: float = 3600.0, max_games: int = 64):
        self.ttl_seconds = ttl_seconds
        self.max_games = max_games
        self.catalog = R2ResultCatalog()
        self.r1_catalog = R1ResultCatalog()
        self._games: dict[str, GameEntry] = {}

    def start(
        self,
        task_id: str,
        *,
        release: str = "r2",
        play_mode: str = DEFAULT_PLAY_MODE,
    ) -> GameEntry:
        self._purge()
        self._evict_overflow()
        if release == "r1":
            session = create_legacy_r1_session(task_id, catalog=self.r1_catalog)
        else:
            session = create_play_session(
                task_id, catalog=self.catalog, play_mode=play_mode
            )
        entry = GameEntry(game_id=uuid.uuid4().hex, session=session)
        self._games[entry.game_id] = entry
        return entry

    def get(self, game_id: str) -> GameEntry:
        # No purge here: closing a game releases its GL context, which must
        # happen on the API's game thread; get() also runs on the event loop.
        # An expired game is refused now and closed by the next start().
        entry = self._games[game_id]
        if time.time() - entry.last_used > self.ttl_seconds:
            raise KeyError(game_id)
        entry.last_used = time.time()
        return entry

    def _purge(self) -> None:
        now = time.time()
        for gid in [g for g, e in self._games.items() if now - e.last_used > self.ttl_seconds]:
            self._games.pop(gid).session.close()

    def _evict_overflow(self) -> None:
        while len(self._games) >= self.max_games:
            oldest_id = min(self._games, key=lambda gid: self._games[gid].last_used)
            self._games.pop(oldest_id).session.close()
