"""HTTP API приложения: SSE-стриминг, идемпотентность, память, подтверждения,
админ-хуки для тестов (fault-инъекции, индексация, переключение конфигурации).

События SSE (служебные отделены от содержательного ответа):
  delta      — фрагмент текста ответа (единственное содержательное событие)
  tool_call / tool_result / sources / proposal / memory — служебные
  done       — итог запроса (state: done|limit|cancelled|error|replayed)
  error      — ошибка этапа
"""
import asyncio
import hashlib
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient

from . import config_loader, dialogs, memory, rag
from .agent import AgentContext, run_agent
from .auth import Authenticator, bearer_token, load_identities
from .db import init_pool
from .embeddings import Embedder
from .settings import settings
from .tracing import Tracer

log = logging.getLogger("hw3.app")

pool = None
qdrant = None
embedder = None
tracer = None
auth = None
# app-level faults: ns -> set (stale_vector_memory)
app_faults: dict[str, set] = {}
_SEMAPHORES: dict[int, asyncio.Semaphore] = {}


def get_semaphore(parallelism: int) -> asyncio.Semaphore:
    if parallelism not in _SEMAPHORES:
        _SEMAPHORES[parallelism] = asyncio.Semaphore(parallelism)
    return _SEMAPHORES[parallelism]


async def get_ns(x_test_namespace: str | None = Header(default=None)) -> str:
    ns = x_test_namespace or "main"
    if len(ns) > 64 or not all(c.isalnum() or c in "_-." for c in ns):
        raise HTTPException(status_code=400, detail={"error": {"code": "bad_namespace",
                                        "message": "Недопустимое имя namespace"}})
    return ns


async def require_user(authorization: str | None = Header(default=None)):
    # auth инициализируется в lifespan, разрешается на каждый запрос
    return auth.resolve(bearer_token(authorization))


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pool, qdrant, embedder, tracer, auth
    logging.basicConfig(level=logging.INFO)
    pool = await init_pool(settings.app_database_url)
    qdrant = AsyncQdrantClient(url=settings.qdrant_url)
    await rag.ensure_collections(qdrant)
    await memory.ensure_collection(qdrant)
    embedder = Embedder(settings.embedding_model)
    tracer = Tracer()
    auth = Authenticator(settings.tokens, load_identities(settings.data_dir))

    async def _prewarm():
        try:
            await embedder.embed_query("прогрев эмбеддера")
            log.info("Эмбеддер готов")
        except Exception as exc:
            log.warning("Эмбеддер не прогрелся: %s", exc)

    prewarm_task = asyncio.create_task(_prewarm())
    try:
        yield
    finally:
        # отменяем прогрев до закрытия ресурсов (иначе «Task was destroyed but it is pending»)
        prewarm_task.cancel()
        prewarm_task.add_done_callback(
            lambda t: None if t.cancelled() else t.exception())
        await qdrant.close()
        await pool.close()


app = FastAPI(title="NimbusDesk support agent (ДЗ 3)", lifespan=lifespan)


def sse(event: str, data: dict) -> str:
    # default=str: asyncpg возвращает uuid.UUID/datetime — стрим не должен падать
    # на сериализации служебного события
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


@app.get("/")
async def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/healthz")
async def healthz():
    comps = {}
    try:
        async with pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
        comps["postgres"] = "ok"
    except Exception as exc:
        comps["postgres"] = f"error: {exc}"
    try:
        await qdrant.get_collections()
        comps["qdrant"] = "ok"
    except Exception as exc:
        comps["qdrant"] = f"error: {exc}"
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(settings.domain_url + "/healthz")
        comps["domain"] = "ok" if resp.status_code == 200 else f"http_{resp.status_code}"
    except Exception as exc:
        comps["domain"] = f"error: {exc}"
    comps["llm_base_url"] = settings.llm_base_url
    comps["llm_model"] = settings.llm_model
    comps["langfuse"] = "enabled" if tracer and tracer.enabled else "no-op (нет ключей)"
    cfg = await config_loader.get_config(pool)
    comps["config"] = cfg["version"]
    ok = all(v == "ok" for k, v in comps.items() if k in ("postgres", "qdrant", "domain"))
    return {"status": "ok" if ok else "degraded", "components": comps}


# ---------- диалоги и сообщения ----------

class DialogBody(BaseModel):
    title: str | None = None


class MessageBody(BaseModel):
    content: str
    idempotency_key: str


@app.post("/dialogs")
async def create_dialog(body: DialogBody, ns: str = Depends(get_ns),
                        user=Depends(require_user)):
    return await dialogs.create_dialog(pool, ns, user, body.title)


@app.get("/dialogs")
async def list_dialogs(ns: str = Depends(get_ns), user=Depends(require_user)):
    return {"dialogs": await dialogs.list_dialogs(pool, ns, user)}


@app.get("/dialogs/{dialog_id}")
async def get_dialog(dialog_id: str, ns: str = Depends(get_ns), user=Depends(require_user)):
    d = await dialogs.get_dialog(pool, ns, user, dialog_id)
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT id,role,content,state,meta,created_at FROM messages"
            " WHERE dialog_id=$1 ORDER BY id", dialog_id)
    msgs = [dict(r) | {"meta": json.loads(r["meta"]) if r["meta"] else None} for r in rows]
    return {"dialog": d, "messages": msgs}


def _hash_content(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()


async def _register_request(pool, ns: str, user, dialog_id: str,
                            key: str, content_hash: str) -> tuple[str, dict | None]:
    """Идемпотентность: совпадающий ключ+содержимое -> прежний результат;
    ключ с другим содержимым -> 409; повтор после ошибки/лимита -> новый запрос."""
    async with pool.acquire() as conn:
        existing = await conn.fetchrow(
            "SELECT request_id,state,content_hash,response_text,config_version,llm_calls,"
            "tool_calls,tokens_in,tokens_out,ttft_ms,total_ms FROM requests"
            " WHERE ns=$1 AND user_id=$2 AND dialog_id=$3 AND idempotency_key=$4",
            ns, user.user_id, dialog_id, key)
        if existing:
            if existing["content_hash"] != content_hash:
                raise HTTPException(status_code=409, detail={"error": {
                    "code": "idempotency_conflict",
                    "message": "Ключ идемпотентности использован с другим содержимым запроса"}})
            if existing["state"] == "running":
                raise HTTPException(status_code=409, detail={"error": {
                    "code": "in_progress", "message": "Такой запрос уже выполняется"}})
            if existing["state"] == "done":
                return str(existing["request_id"]), dict(existing)
            await conn.execute("DELETE FROM requests WHERE request_id=$1",
                               existing["request_id"])
        request_id = str(uuid4())
        cfg = await config_loader.get_config(pool)
        await conn.execute(
            "INSERT INTO requests(request_id,dialog_id,ns,user_id,idempotency_key,state,"
            "config_version,content_hash) VALUES($1,$2,$3,$4,$5,'running',$6,$7)",
            request_id, dialog_id, ns, user.user_id, key, cfg["version"], content_hash)
    return request_id, None


def _replay_stream(existing: dict) -> StreamingResponse:
    # ВАЖНО: request_id из asyncpg приходит как uuid.UUID — json.dumps не умеет UUID;
    # llm_calls/tool_calls = 0 — в самом повторе новых вызовов не было (cost_note)
    payload = {
        "request_id": str(existing["request_id"]), "state": "replayed",
        "llm_calls": 0, "tool_calls": 0,
        "tokens_in": existing["tokens_in"], "tokens_out": existing["tokens_out"],
        "ttft_ms": existing["ttft_ms"], "total_ms": existing["total_ms"],
        "config_version": existing["config_version"],
        "cost_note": "повтор после потери ответа: прежний результат, новые вызовы LLM не выполнялись",
    }

    async def stream():
        yield sse("delta", {"text": existing["response_text"] or ""})
        yield sse("done", payload)
    return StreamingResponse(stream(), media_type="text/event-stream", headers=SSE_HEADERS)


async def _agent_stream(request: Request, ctx: AgentContext, user_text: str | None,
                        cancel_event: asyncio.Event):
    """SSE-обвязка: агент работает в отдельной задаче, обрыв клиента -> отмена."""
    queue: asyncio.Queue = asyncio.Queue()

    async def produce():
        try:
            async for ev in run_agent(ctx, user_text):
                await queue.put(ev)
            await queue.put(None)
        except Exception as exc:  # последний рубеж: состояние error, не зависший цикл
            log.exception("agent crashed: %s", exc)
            await queue.put({"event": "error",
                             "data": {"kind": "internal", "message": str(exc)[:300]}})
            await queue.put({"event": "done",
                             "data": {"request_id": ctx.request_id, "state": "error"}})
            await queue.put(None)

    task = asyncio.create_task(produce())
    try:
        while True:
            try:
                ev = await asyncio.wait_for(queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                if await request.is_disconnected():
                    cancel_event.set()  # после обрыва бесконечно работающий цикл не остаётся
                continue
            if ev is None:
                break
            yield sse(ev["event"], ev["data"])
        if not task.done():
            cancel_event.set()
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=10)
            except asyncio.TimeoutError:
                task.cancel()
        await asyncio.wait([task], timeout=10)
    finally:
        if not task.done():
            task.cancel()


@app.post("/dialogs/{dialog_id}/messages")
async def post_message(dialog_id: str, body: MessageBody, request: Request,
                       ns: str = Depends(get_ns), user=Depends(require_user)):
    await dialogs.get_dialog(pool, ns, user, dialog_id)
    request_id, existing = await _register_request(
        pool, ns, user, dialog_id, body.idempotency_key, _hash_content(body.content))
    if existing is not None:
        return _replay_stream(existing)
    cfg = await config_loader.get_config(pool)
    cancel_event = asyncio.Event()
    sem = get_semaphore(cfg["budget"]["llm_parallelism"])
    faults = app_faults.get(ns, set())
    ctx = AgentContext(ns, user, dialog_id, request_id, pool, qdrant, embedder,
                       cfg, tracer, faults, cancel_event, sem,
                       mock_scenario=request.headers.get("x-mock-scenario"))
    return StreamingResponse(
        _agent_stream(request, ctx, body.content, cancel_event),
        media_type="text/event-stream", headers=SSE_HEADERS)


class ConfirmBody(BaseModel):
    idempotency_key: str | None = None


@app.post("/dialogs/{dialog_id}/proposals/{proposal_id}/confirm")
async def confirm_proposal(dialog_id: str, proposal_id: str, request: Request,
                           body: ConfirmBody | None = None,
                           ns: str = Depends(get_ns), user=Depends(require_user)):
    from . import proposals as pr

    await dialogs.get_dialog(pool, ns, user, dialog_id)
    res = await pr.confirm(pool, ns, user, dialog_id, proposal_id)
    if res["status"] == "fulfilled":
        # повтор подтверждения (repeat_confirmation): прежний результат, без создания
        return JSONResponse(res)
    # первое подтверждение: системная заметка в диалог + агент вызывает create_ticket.
    # Идентификатор передаётся агенту доверенным кодом (не разбирается из текста):
    # создание обращения по подтверждению обязательно и страхуется guard-rail'ом.
    subject = ""
    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT subject, body FROM proposals WHERE proposal_id=$1",
                                  proposal_id)
        subject = row["subject"] if row else ""
    note = (f"Пользователь подтвердил предложение {proposal_id} (обращение «{subject}») "
            f"кнопкой интерфейса. Создай обращение: вызови create_ticket "
            f'с proposal_id="{proposal_id}".')
    await dialogs.append_message(pool, ns, dialog_id, "user", note)
    request_id, _ = await _register_request(
        pool, ns, user, dialog_id, body.idempotency_key or f"confirm-{proposal_id}",
        _hash_content(note))
    cfg = await config_loader.get_config(pool)
    cancel_event = asyncio.Event()
    sem = get_semaphore(cfg["budget"]["llm_parallelism"])
    faults = app_faults.get(ns, set())
    ctx = AgentContext(ns, user, dialog_id, request_id, pool, qdrant, embedder,
                       cfg, tracer, faults, cancel_event, sem,
                       mock_scenario=request.headers.get("x-mock-scenario"),
                       confirm_proposal_id=proposal_id)
    return StreamingResponse(_agent_stream(request, ctx, None, cancel_event),
                             media_type="text/event-stream", headers=SSE_HEADERS)


# ---------- долговременная память ----------

class MemoryBody(BaseModel):
    key: str
    value: str


@app.get("/memory")
async def memory_list(ns: str = Depends(get_ns), user=Depends(require_user)):
    return {"facts": await memory.list_facts(pool, ns, user)}


@app.post("/memory")
async def memory_create(body: MemoryBody, ns: str = Depends(get_ns), user=Depends(require_user)):
    fact = await memory.remember(pool, qdrant, embedder, ns, user, body.key, body.value)
    return {"event": "remember", "fact": fact}


@app.put("/memory/{key}")
async def memory_update(key: str, body: MemoryBody, ns: str = Depends(get_ns),
                        user=Depends(require_user)):
    try:
        fact = await memory.update_fact(pool, qdrant, embedder, ns, user, key, body.value)
    except memory.MemoryConflict as exc:
        raise HTTPException(status_code=404, detail={"error": {"code": "no_fact",
                                        "message": str(exc)}})
    return {"event": "update_memory", "fact": fact}


@app.delete("/memory/{key}")
async def memory_delete(key: str, ns: str = Depends(get_ns), user=Depends(require_user)):
    try:
        fact = await memory.delete_fact(pool, qdrant, ns, user, key)
    except memory.MemoryConflict as exc:
        raise HTTPException(status_code=404, detail={"error": {"code": "no_fact",
                                        "message": str(exc)}})
    return {"event": "delete_memory", "fact": fact}


# ---------- админ-хуки (тестовые Namespace'ы, сбои, конфигурация) ----------

class NsBody(BaseModel):
    ns: str


@app.post("/admin/index")
async def admin_index(body: NsBody):
    info = await rag.index_knowledge(body.ns, qdrant, embedder, pool,
                                     settings.data_dir, 700)
    return info


class FaultBody(BaseModel):
    ns: str = "main"
    type: str
    action: str = "arm"


@app.post("/admin/faults")
async def admin_faults(body: FaultBody):
    if body.action == "arm":
        if body.type != "stale_vector_memory":
            raise HTTPException(status_code=400, detail={"error": {
                "code": "unknown_fault", "message": "Неизвестный тип app-сбоя"}})
        app_faults.setdefault(body.ns, set()).add(body.type)
    else:
        app_faults.get(body.ns, set()).discard(body.type)
    return {"ns": body.ns, "type": body.type, "action": body.action}


@app.post("/admin/cache-reset")
async def admin_cache_reset():
    """Имитация перезапуска для eval (restart_application): сброс кэша конфигурации.
    Настоящий перезапуск: docker compose restart app (память персистентна в БД)."""
    config_loader._CACHE.update(name=None, cfg=None, ts=0.0)
    return {"status": "cache-reset"}


@app.get("/admin/config")
async def admin_config():
    cfg = await config_loader.get_config(pool)
    return {"active": cfg["_name"], **config_loader.config_info(cfg),
            "available": config_loader.available_configs()}


class SwitchBody(BaseModel):
    name: str


@app.post("/admin/config-switch")
async def admin_config_switch(body: SwitchBody):
    name = await config_loader.switch(pool, body.name)
    cfg = await config_loader.get_config(pool)
    return {"switched_to": name, **config_loader.config_info(cfg)}
