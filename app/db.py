"""Пул PostgreSQL и идемпотентные миграции (CREATE TABLE IF NOT EXISTS)."""
from pathlib import Path

import asyncpg

MIGRATIONS_DIR = Path("/srv/migrations")


async def run_migrations(pool: asyncpg.Pool) -> None:
    files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    async with pool.acquire() as conn:
        for f in files:
            await conn.execute(f.read_text(encoding="utf-8"))


async def init_pool(dsn: str) -> asyncpg.Pool:
    pool = await asyncpg.create_pool(dsn, min_size=2, max_size=20)
    await run_migrations(pool)
    return pool


def dialog_lock_key(ns: str, dialog_id: str) -> int:
    import hashlib

    h = hashlib.sha256(f"{ns}|{dialog_id}".encode()).digest()
    return int.from_bytes(h[:8], "little", signed=False) >> 1
