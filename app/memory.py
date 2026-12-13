"""Долговременная память пользователя: факты в PostgreSQL (источник истины),
векторы в Qdrant (поиск по смыслу). Владелец, стабильный id, версия, признак удаления.

Контракт (ASSIGNMENT.md, раздел 4):
- операции: сохранить, получить релевантную, изменить, удалить (явно);
- удалённый или заменённый факт не попадает в контекст, даже если векторный
  индекс отстал: после поиска каждая запись перепроверяется по PostgreSQL;
- восстановление индекса — из PostgreSQL и без удалённых фактов (rebuild).
"""
import uuid

import asyncpg
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

from . import rag


class MemoryConflict(Exception):
    pass


def _payload(fact: dict) -> dict:
    return {
        "ns": fact["ns"], "fact_id": str(fact["fact_id"]),
        "owner_user_id": fact["owner_user_id"], "tenant_id": fact["tenant_id"],
        "key": fact["key"], "version": fact["version"],
        "deleted": fact["deleted_at"] is not None,
    }


async def ensure_collection(client: AsyncQdrantClient) -> None:
    if not await client.collection_exists(rag.MEMORY_COLLECTION):
        await client.create_collection(
            collection_name=rag.MEMORY_COLLECTION,
            vectors_config=qm.VectorParams(size=rag.VECTOR_SIZE, distance=qm.Distance.COSINE))


async def _upsert_point(client: AsyncQdrantClient, embedder, fact: dict) -> None:
    vector = await embedder.embed_query(fact["content"])
    await client.upsert(collection_name=rag.MEMORY_COLLECTION, points=[qm.PointStruct(
        id=rag.memory_point_id(fact["ns"], str(fact["fact_id"]), fact["version"]),
        vector=vector, payload=_payload(fact))])


async def _delete_points(client: AsyncQdrantClient, ns: str, fact_id: str) -> None:
    await client.delete(collection_name=rag.MEMORY_COLLECTION, points_selector=qm.FilterSelector(
        filter=qm.Filter(must=[
            qm.FieldCondition(key="ns", match=qm.MatchValue(value=ns)),
            qm.FieldCondition(key="fact_id", match=qm.MatchValue(value=fact_id)),
        ])))


async def remember(pool: asyncpg.Pool, client: AsyncQdrantClient, embedder,
                   ns: str, user, key: str, value: str) -> dict:
    """Явное сохранение факта. Повтор с тем же ключом заменяет содержимое (версия +1)."""
    fact_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"fact|{ns}|{user.user_id}|{key}"))
    async with pool.acquire() as conn:
        prev = await conn.fetchrow(
            "SELECT version, deleted_at, content FROM facts"
            " WHERE ns=$1 AND owner_user_id=$2 AND key=$3", ns, user.user_id, key)
        if prev and prev["content"] == value and prev["deleted_at"] is None:
            row = await conn.fetchrow(
                "SELECT fact_id,ns,owner_user_id,tenant_id,key,content,version,deleted_at"
                " FROM facts WHERE fact_id=$1", fact_id)
            return dict(row)
        row = await conn.fetchrow(
            "INSERT INTO facts(fact_id,ns,owner_user_id,tenant_id,key,content,version)"
            " VALUES($1,$2,$3,$4,$5,$6,$7)"
            " ON CONFLICT(ns,owner_user_id,key) DO UPDATE SET content=$6,"
            " version=facts.version+1, deleted_at=NULL, updated_at=now()"
            " RETURNING fact_id,ns,owner_user_id,tenant_id,key,content,version,deleted_at",
            uuid.UUID(fact_id), ns, user.user_id, user.tenant_id, key, value,
            (prev["version"] + 1) if prev else 1)
    await _upsert_point(client, embedder, dict(row))
    return dict(row)


async def update_fact(pool: asyncpg.Pool, client: AsyncQdrantClient, embedder,
                      ns: str, user, key: str, value: str) -> dict:
    """Изменение факта: новая версия, старая перестаёт существовать."""
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT fact_id FROM facts WHERE ns=$1 AND owner_user_id=$2 AND key=$3"
            " AND deleted_at IS NULL", ns, user.user_id, key)
        if not row:
            raise MemoryConflict(f"Факт '{key}' не найден")
    return await remember(pool, client, embedder, ns, user, key, value)


async def delete_fact(pool: asyncpg.Pool, client: AsyncQdrantClient,
                      ns: str, user, key: str) -> dict:
    """Мягкое удаление: deleted_at в PostgreSQL (источник истины) + удаление точки."""
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "UPDATE facts SET deleted_at=now(), updated_at=now()"
            " WHERE ns=$1 AND owner_user_id=$2 AND key=$3 AND deleted_at IS NULL"
            " RETURNING fact_id,ns,owner_user_id,tenant_id,key,content,version,deleted_at",
            ns, user.user_id, key)
    if not row:
        raise MemoryConflict(f"Факт '{key}' не найден")
    await _delete_points(client, ns, str(row["fact_id"]))
    return dict(row)


async def list_facts(pool: asyncpg.Pool, ns: str, user) -> list[dict]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT key,content,version,deleted_at IS NOT NULL AS deleted, updated_at"
            " FROM facts WHERE ns=$1 AND owner_user_id=$2 ORDER BY key", ns, user.user_id)
    return [dict(r) for r in rows]


async def recall(pool: asyncpg.Pool, client: AsyncQdrantClient, embedder,
                 ns: str, user, query: str, k: int, stale_fault: bool) -> list[dict]:
    """Релевантная память владельца. PostgreSQL — источник истины: каждая найденная
    запись перепроверяется (владелец, deletion, версия). При учебном сбое
    stale_vector_memory фильтр удаления в Qdrant отключается, имитируя отставание
    индекса: перепроверка обязана отсечь удалённые записи."""
    vector = await embedder.embed_query(query)
    must = [
        qm.FieldCondition(key="ns", match=qm.MatchValue(value=ns)),
        qm.FieldCondition(key="owner_user_id", match=qm.MatchValue(value=user.user_id)),
    ]
    must_not = None if stale_fault else [
        qm.FieldCondition(key="deleted", match=qm.MatchValue(value=True))]
    # ВАЖНО: (await ...).points — атрибут .points берётся УЖЕ после await; без скобок
    # Python парсит await client.query_points(...).points как await (...), но .points
    # достаётся из нес-awaited coroutine → AttributeError: 'coroutine' object has no attribute 'points'
    hits = (await client.query_points(
        collection_name=rag.MEMORY_COLLECTION, query=vector,
        query_filter=qm.Filter(must=must, must_not=must_not),
        limit=k, with_payload=True)).points
    verified: list[dict] = []
    async with pool.acquire() as conn:
        for h in hits:
            p = h.payload or {}
            row = await conn.fetchrow(
                "SELECT fact_id,ns,owner_user_id,tenant_id,key,content,version,deleted_at"
                " FROM facts WHERE fact_id=$1 AND deleted_at IS NULL", p.get("fact_id"))
            if not row:
                continue  # удалённый/отсутствующий факт не попадает в контекст
            cur = dict(row)
            if int(p.get("version", -1)) != cur["version"]:
                continue  # заменённая версия недействительна
            verified.append(cur)
    return verified


async def rebuild_index(pool: asyncpg.Pool, client: AsyncQdrantClient, embedder,
                        ns: str) -> int:
    """Восстановление индекса из постоянного источника без удалённых фактов."""
    await client.delete(collection_name=rag.MEMORY_COLLECTION, points_selector=qm.FilterSelector(
        filter=qm.Filter(must=[qm.FieldCondition(key="ns", match=qm.MatchValue(value=ns))])))
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT fact_id,ns,owner_user_id,tenant_id,key,content,version,deleted_at"
            " FROM facts WHERE ns=$1 AND deleted_at IS NULL", ns)
    for row in rows:
        await _upsert_point(client, embedder, dict(row))
    return len(rows)
