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


def has_access(user, scope: str | None, tenant_id: str | None) -> bool:
    """Та же политика доступа на стороне приложения (повторная проверка фрагмента
    перед передачей модели): public — всем; tenant — своя организация;
    operator — оператор своей организации."""
    if scope == "public":
        return True
    if not tenant_id or tenant_id != user.tenant_id:
        return False
    return scope == "tenant" or (scope == "operator" and user.role == "operator")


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
    """Гибридный поиск: векторная близость + лексический буст.

    - Запрос с кодовой ссылкой (NOTE-997, INC-23, T200) закрепляет документ, в
      тексте/заголовке которого код встречается: векторная модель слабо отличает
      буквенно-цифровые коды, а пользователь ищет именно документ по коду;
      такой документ попадает в выдачу даже ниже порога по вектору.
    - Совпадения значимых слов запроса с заголовком/текстом дают небольшой буст
      (+0.1 за слово, не более 0.2) — переупорядочивают только пограничные случаи.
    Итоговый score = векторный + буст; сортировка по нему, срез top_k.
    """
    vector = await embedder.embed_query(query)
    # (await ...).points — см. комментарий в memory.recall: без скобок .points
    # берётся из нес-awaited coroutine
    hits = (await client.query_points(
        collection_name=KNOWLEDGE_COLLECTION,
        query=vector,
        query_filter=build_filter(ns, user),
        limit=max(top_k * 4, 12),  # запас кандидатов для переупорядочивания
        with_payload=True,
    )).points
    ql = query.lower()
    codes: set[str] = set()
    for tok in re.findall(r"[a-zа-яё0-9][-a-zа-яё0-9]*", ql):
        if re.fullmatch(r"[a-zа-яё]+[-_]?\d+", tok):
            codes.add(tok.replace("_", "-"))
    q_words = {w for w in re.findall(r"[а-яёa-z]{4,}", ql)}
    out = []
    for h in hits:
        p = h.payload or {}
        text_l = f"{p.get('title', '')} {p.get('text', '')}".lower()
        code_hit = any(c in text_l for c in codes)
        if float(h.score) < score_threshold and not code_hit:
            continue
        word_hits = sum(1 for w in q_words if w in text_l)
        boost = (0.5 if code_hit else 0.0) + min(0.1 * word_hits, 0.2)
        out.append({
            "document_id": p.get("document_id"), "version": p.get("version"),
            "chunk_id": p.get("chunk_id"), "title": p.get("title"),
            "text": p.get("text"), "score": round(float(h.score) + boost, 4),
            "scope": p.get("scope"), "tenant_id": p.get("tenant_id"),
            "flagged": bool(p.get("flagged")),
        })
    out.sort(key=lambda r: r["score"], reverse=True)
    return {"query": query, "results": out[:top_k]}
