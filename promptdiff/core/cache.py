"""
SQLite-backed, content-addressed response cache.

Cache keys are xxhash digests of (provider, model, temperature, messages_json).
Responses older than TTL are automatically evicted on startup.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import aiosqlite
import xxhash

from promptdiff.config import get_settings
from promptdiff.providers.base import CompletionResponse

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS response_cache (
    key         TEXT PRIMARY KEY,
    text        TEXT NOT NULL,
    prompt_tokens    INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    model       TEXT DEFAULT '',
    raw_json    TEXT DEFAULT '{}',
    created_at  REAL NOT NULL,
    expires_at  REAL NOT NULL
);
"""

_INSERT = """
INSERT OR REPLACE INTO response_cache
    (key, text, prompt_tokens, completion_tokens, model, raw_json, created_at, expires_at)
VALUES (?, ?, ?, ?, ?, ?, ?, ?);
"""

_LOOKUP = """
SELECT text, prompt_tokens, completion_tokens, model, raw_json
FROM response_cache
WHERE key = ? AND expires_at > ?;
"""

_EVICT = "DELETE FROM response_cache WHERE expires_at <= ?;"


def _make_key(
    provider: str,
    model: str,
    temperature: float,
    messages: list[dict[str, str]],
    system: str | None,
) -> str:
    payload = json.dumps(
        {
            "provider": provider,
            "model": model,
            "temperature": temperature,
            "messages": messages,
            "system": system or "",
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return xxhash.xxh128_hexdigest(payload.encode())


class ResponseCache:
    """Async SQLite response cache. Use as an async context manager."""

    def __init__(self, db_path: Path | None = None, ttl: int | None = None) -> None:
        self._db_path = db_path or get_settings().cache_db
        self._ttl = ttl if ttl is not None else get_settings().cache_ttl_seconds
        self._conn: aiosqlite.Connection | None = None

    async def __aenter__(self) -> ResponseCache:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self._db_path)
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute(_CREATE_TABLE)
        await self._conn.commit()
        await self._evict_expired()
        return self

    async def __aexit__(self, *_: Any) -> None:
        if self._conn:
            await self._conn.close()
            self._conn = None

    async def _evict_expired(self) -> None:
        assert self._conn is not None
        await self._conn.execute(_EVICT, (time.time(),))
        await self._conn.commit()

    async def get(
        self,
        provider: str,
        model: str,
        temperature: float,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> CompletionResponse | None:
        assert self._conn is not None
        key = _make_key(provider, model, temperature, messages, system)
        async with self._conn.execute(_LOOKUP, (key, time.time())) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return None
        text, prompt_tokens, completion_tokens, model_name, raw_json = row
        return CompletionResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=model_name,
            raw=json.loads(raw_json),
        )

    async def set(
        self,
        provider: str,
        model: str,
        temperature: float,
        messages: list[dict[str, str]],
        response: CompletionResponse,
        system: str | None = None,
    ) -> None:
        assert self._conn is not None
        key = _make_key(provider, model, temperature, messages, system)
        now = time.time()
        await self._conn.execute(
            _INSERT,
            (
                key,
                response.text,
                response.prompt_tokens,
                response.completion_tokens,
                response.model,
                json.dumps(response.raw),
                now,
                now + self._ttl,
            ),
        )
        await self._conn.commit()

    async def clear(self) -> int:
        """Delete all cached entries. Returns number of rows deleted."""
        assert self._conn is not None
        async with self._conn.execute("DELETE FROM response_cache") as cursor:
            deleted = cursor.rowcount
        await self._conn.commit()
        return deleted or 0

    async def stats(self) -> dict[str, Any]:
        """Return cache statistics."""
        assert self._conn is not None
        async with self._conn.execute(
            "SELECT COUNT(*), SUM(LENGTH(text)) FROM response_cache WHERE expires_at > ?",
            (time.time(),),
        ) as cursor:
            row = await cursor.fetchone()
        count, total_chars = row if row is not None else (0, 0)
        return {"entries": count or 0, "total_chars": total_chars or 0}
