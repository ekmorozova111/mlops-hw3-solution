"""Диалоги, сообщения, история, последовательная обработка одного диалога.

Политика параллельности (раздел 4 задания): два одновременных запроса одного
диалога сериализуются через pg advisory lock с таймаутом ожидания; при
превышении — явный конфликт 409. Разные диалоги обрабатываются параллельно.
"""
import asyncio
import json
from contextlib import asynccontextmanager
from uuid import uuid4

import asyncpg
from fastapi import HTTPException

from .db import dialog_lock_key


async def create_dialog(pool: asyncpg.Pool, ns: str, user, title: str | None) -> dict:
    dialog_id = str(uuid4())
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "INSERT INTO dialogs(dialog_id,ns,user_id,tenant_id,title)"
            " VALUES($1,$2,$3,$4,$5) RETURNING dialog_id, created_at",
            dialog_id, ns, user.user_id, user.tenant_id, title)
    return {"dialog_id": dialog_id, "created_at": row["created_at"].isoformat()}


async def get_dialog(pool: asyncpg.Pool, ns: str, user, dialog_id: str) -> dict:
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT dialog_id,ns,user_id,tenant_id,title,created_at FROM dialogs"
            " WHERE dialog_id=$1", dialog_id)
    if not row or row["ns"] != ns or row["user_id"] != user.user_id:
        raise HTTPException(status_code=404, detail={"error": {"code": "no_dialog",
                                        "message": "Диалог не найден (или чужой)"}})
    return dict(row)


async def list_dialogs(pool: asyncpg.Pool, ns: str, user) -> list[dict]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT dialog_id,title,created_at FROM dialogs"
            " WHERE ns=$1 AND user_id=$2 ORDER BY created_at DESC LIMIT 100", ns, user.user_id)
    return [dict(r) for r in rows]


async def append_message(pool: asyncpg.Pool, ns: str, dialog_id: str, role: str,
                         content: str, state: str = "complete",
                         meta: dict | None = None) -> None:
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO messages(dialog_id,ns,role,content,state,meta)"
            " VALUES($1,$2,$3,$4,$5,$6)",
            dialog_id, ns, role, content, state,
            json.dumps(meta, ensure_ascii=False) if meta else None)


async def history(pool: asyncpg.Pool, dialog_id: str, limit: int = 40) -> list[dict]:
    """Только завершённые реплики: partial/cancelled/error в историю не попадают."""
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT role, content FROM messages WHERE dialog_id=$1 AND state='complete'"
            " AND role IN ('user','assistant','system') ORDER BY id DESC LIMIT $2",
            dialog_id, limit)
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


@asynccontextmanager
async def dialog_lock(pool: asyncpg.Pool, ns: str, dialog_id: str,
                      timeout_s: float = 15.0):
    """Последовательная обработка запросов одного диалога."""
    key = dialog_lock_key(ns, dialog_id)
    conn = await pool.acquire()
    try:
        deadline = asyncio.get_event_loop().time() + timeout_s
        while True:
            if await conn.fetchval("SELECT pg_try_advisory_lock($1)", key):
                break
            if asyncio.get_event_loop().time() >= deadline:
                raise HTTPException(
                    status_code=409,
                    detail={"error": {"code": "dialog_busy",
                            "message": "В диалоге уже выполняется другой запрос; "
                                       "повторите позже (политика сериализации)"}})
            await asyncio.sleep(0.25)
        yield
    finally:
        try:
            await conn.fetchval("SELECT pg_advisory_unlock($1)", key)
        finally:
            await pool.release(conn)
