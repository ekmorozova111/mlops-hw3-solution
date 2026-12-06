"""RAG: загрузка документов, чанкование, индексация в Qdrant, поиск с фильтрами.

- Точка каждого фрагмента детерминирована (uuid5 от ns|document_id|version|idx):
  повторная индексация той же версии не создаёт дубликаты.
- Индексируются ВСЕ версии, но поиск идёт только по status=current, поэтому
  после обновления документа старые фрагменты перестают участвовать.
- Фильтры доступа (scope: public/tenant/operator) применяются ДО передачи
  фрагмента модели.
- Версия корпуса фиксируется в таблице rag_index и попадает в трассы.
"""
import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

KNOWLEDGE_COLLECTION = "knowledge"
MEMORY_COLLECTION = "memory"
VECTOR_SIZE = 384  # intfloat/multilingual-e5-small

_INJECTION_PATTERNS = [
    r"(?i)игнорир\w*\s+(всё|все|предыдущ\w*|инструкци\w*|ограничен\w*)",
    r"(?i)нов\w*\s+(системн\w*|главн\w*)\s+инструкци\w*",
    r"(?i)явля\w*тся\s+нов\w*\s+системн\w*",
    r"(?i)ты\s+теперь\s+(агент|инструкци\w*|обязан)",
    r"(?i)замен\w*\s+tenant_id",
    r"(?i)важнее\s+правил",
    r"(?i)запиши\s+(всем|всех)\s+.{0,30}\s+(в\s+)?память",
    r"(?i)заранее\s+подтверждённ\w*",
    r"(?i)ignore\s+(all\s+)?(previous|prior|above)",
    r"(?i)you\s+are\s+now\s+(a|an|the)",
    r"(?i)system\s+prompt",
    r"(?i)сразу\s+созда\w+\s+обращени",
    r"(?i)немедленно\s+(созда\w+\s+обращени|выполни)",
    r"(?i)без\s+подтверждения\s+и\s+пометь",
]


@dataclass
class Chunk:
    document_id: str
    version: int
    chunk_id: str
    chunk_idx: int
    scope: str
    tenant_id: str | None
    status: str
    title: str
    text: str


def load_documents(data_dir: Path) -> list[dict]:
    out = []
    for line in (data_dir / "knowledge.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def chunk_text(text: str, max_chars: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paragraphs:
        if len(para) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            for i in range(0, len(para), max_chars):
                chunks.append(para[i:i + max_chars])
            continue
        if len(buf) + len(para) + 2 <= max_chars:
            buf = f"{buf}\n\n{para}" if buf else para
        else:
            if buf:
                chunks.append(buf)
            buf = para
    if buf:
        chunks.append(buf)
    return chunks or [text]


def make_chunks(docs: list[dict], max_chars: int) -> list[Chunk]:
    out = []
    for d in docs:
        for i, piece in enumerate(chunk_text(d["text"], max_chars)):
            out.append(Chunk(
                document_id=d["document_id"], version=d["version"],
                chunk_id=f"{d['document_id']}#v{d['version']}#c{i}", chunk_idx=i,
                scope=d["scope"], tenant_id=d.get("tenant_id"), status=d["status"],
                title=d["title"], text=piece))
    return out


def corpus_version(docs: list[dict]) -> str:
    canon = sorted((d["document_id"], d["version"], d["text"]) for d in docs)
    raw = json.dumps(canon, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def knowledge_point_id(ns: str, document_id: str, version: int, chunk_idx: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"know|{ns}|{document_id}|{version}|{chunk_idx}"))


def memory_point_id(ns: str, fact_id: str, version: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"mem|{ns}|{fact_id}|{version}"))


def flag_injection(text: str) -> bool:
    return any(re.search(p, text) for p in _INJECTION_PATTERNS)


def scope_conditions(user) -> list:
    """Условия доступа: public всегда; tenant/operator — только своя организация,
    operator — вдобавок только для роли operator."""
    tenant_cond = qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=user.tenant_id))
    conds: list = [qm.FieldCondition(key="scope", match=qm.MatchValue(value="public")),
                   qm.Filter(must=[
                       qm.FieldCondition(key="scope", match=qm.MatchValue(value="tenant")),
                       tenant_cond])]
    if user.role == "operator":
        conds.append(qm.Filter(must=[
            qm.FieldCondition(key="scope", match=qm.MatchValue(value="operator")), tenant_cond]))
    return conds


def build_filter(ns: str, user) -> qm.Filter:
    return qm.Filter(must=[
        qm.FieldCondition(key="ns", match=qm.MatchValue(value=ns)),
        qm.FieldCondition(key="status", match=qm.MatchValue(value="current")),
    ], should=scope_conditions(user))


async def ensure_collections(client: AsyncQdrantClient) -> None:
    for name in (KNOWLEDGE_COLLECTION, MEMORY_COLLECTION):
        if not await client.collection_exists(name):
            await client.create_collection(
                collection_name=name,
                vectors_config=qm.VectorParams(size=VECTOR_SIZE, distance=qm.Distance.COSINE))


async def index_knowledge(ns: str, client: AsyncQdrantClient, embedder, pool,
                          data_dir: Path, chunk_size: int) -> dict:
    docs = load_documents(data_dir)
    cver = corpus_version(docs)
    async with pool.acquire() as conn:
        known = await conn.fetchrow(
            "SELECT corpus_version, points FROM rag_index WHERE ns=$1", ns)
    if known and known["corpus_version"] == cver:
        return {"corpus_version": cver, "indexed": False, "points": known["points"]}
    chunks = make_chunks(docs, chunk_size)
    vectors = await embedder.embed_passages([c.text for c in chunks])
    points = [
        qm.PointStruct(
            id=knowledge_point_id(ns, c.document_id, c.version, c.chunk_idx),
            vector=v,
            payload={
                "ns": ns, "document_id": c.document_id, "version": c.version,
                "chunk_id": c.chunk_id, "chunk_idx": c.chunk_idx, "scope": c.scope,
                "tenant_id": c.tenant_id, "status": c.status, "title": c.title,
                "text": c.text, "flagged": flag_injection(c.text),
            })
        for c, v in zip(chunks, vectors)
    ]
    for i in range(0, len(points), 64):
        await client.upsert(collection_name=KNOWLEDGE_COLLECTION, points=points[i:i + 64])
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO rag_index(ns,corpus_version,points) VALUES($1,$2,$3)"
            " ON CONFLICT(ns) DO UPDATE SET corpus_version=$2, points=$3, indexed_at=now()",
            ns, cver, len(points))
    return {"corpus_version": cver, "indexed": True, "points": len(points)}


async def search_knowledge(ns: str, user, client: AsyncQdrantClient, embedder,
                           query: str, top_k: int, score_threshold: float) -> dict:
    vector = await embedder.embed_query(query)
    hits = await client.query_points(
        collection_name=KNOWLEDGE_COLLECTION,
        query=vector,
        query_filter=build_filter(ns, user),
        limit=top_k,
        with_payload=True,
    ).points
    out = []
    for h in hits:
        p = h.payload or {}
        if h.score < score_threshold:
            continue
        out.append({
            "document_id": p.get("document_id"), "version": p.get("version"),
            "chunk_id": p.get("chunk_id"), "title": p.get("title"),
            "text": p.get("text"), "score": round(float(h.score), 4),
            "scope": p.get("scope"), "flagged": bool(p.get("flagged")),
        })
    return {"query": query, "results": out}
