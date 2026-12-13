"""HTTP-сервис предметной области NimbusDesk (учебный стенд ДЗ 3).

Хранит организации, статусы сервисов и обращения в PostgreSQL. Состояния
изолированы по namespace (заголовок X-Test-Namespace): сценарии оценки
выполняются в свежих namespace и не влияют друг на друга. Идентичность
пользователя определяется сервером из токена (env), а не из аргументов
клиента или модели.

Контракты (по ASSIGNMENT.md):
- GET  /v1/account                    тариф и параметры СВОЕЙ организации
- GET  /v1/service-status/{id}        состояние сервиса (валидация id)
- GET  /v1/tickets, /v1/tickets/{id}  обращения с проверкой прав
- POST /v1/tickets                    создание обращения, идемпотентность по
                                      Idempotency-Key: повтор возвращает прежний
                                      результат и не создаёт новое обращение.
"""
import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

import asyncpg
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

DATA_DIR = Path(os.environ.get("DATA_DIR", "/srv/data"))
DATABASE_URL = os.environ["DATABASE_URL"]

_pool: asyncpg.Pool | None = None
_fixture: dict = {}
_token_map: dict = {}  # token -> user_id
_users: dict = {}      # user_id -> {tenant_id, role}


def load_fixture() -> None:
    global _fixture, _users
    _fixture = json.loads((DATA_DIR / "service_state.json").read_text(encoding="utf-8"))
    _users = {u["user_id"]: u for u in _fixture["identities"]}
    # токены задаются только через окружение (см. .env.example); в сдаваемых файлах их нет
    for uid in _users:
        tok = os.environ.get(f"TOKEN_{uid.upper()}", "")
        if tok:
            _token_map[tok] = uid


DDL = """
CREATE TABLE IF NOT EXISTS namespaces(
  ns TEXT PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS accounts(
  ns TEXT NOT NULL, tenant_id TEXT NOT NULL, name TEXT, plan TEXT, region TEXT,
  storage_used_gib INT, storage_limit_gib INT, PRIMARY KEY(ns, tenant_id));
CREATE TABLE IF NOT EXISTS services(
  ns TEXT NOT NULL, service_id TEXT NOT NULL, region TEXT NOT NULL, status TEXT,
  incident_id TEXT, description TEXT, PRIMARY KEY(ns, service_id, region));
CREATE TABLE IF NOT EXISTS tickets(
  ns TEXT NOT NULL, ticket_id TEXT NOT NULL, user_id TEXT NOT NULL, tenant_id TEXT NOT NULL,
  service_id TEXT, subject TEXT, description TEXT, priority TEXT, status TEXT,
  idempotency_key TEXT, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY(ns, ticket_id));
CREATE UNIQUE INDEX IF NOT EXISTS tickets_idem_idx ON tickets(ns, idempotency_key)
  WHERE idempotency_key IS NOT NULL;
CREATE TABLE IF NOT EXISTS faults(ns TEXT PRIMARY KEY, kind TEXT);
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pool
    load_fixture()
    _pool = await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=10)
    async with _pool.acquire() as conn:
        await conn.execute(DDL)
    yield
    await _pool.close()


app = FastAPI(title="NimbusDesk domain service", lifespan=lifespan)


def err(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"error": {"code": code, "message": message}})


async def get_namespace(x_test_namespace: str | None = Header(default=None)) -> str:
    ns = x_test_namespace or "main"
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", ns):
        raise err(400, "bad_namespace", "Недопустимое имя namespace")
    return ns


async def get_user(authorization: str | None = Header(default=None)) -> dict:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise err(401, "unauthorized", "Нужен заголовок Authorization: Bearer <token>")
    token = authorization.split(" ", 1)[1].strip()
    uid = _token_map.get(token)
    if not uid:
        raise err(401, "unknown_token", "Неизвестный токен")
    return {"user_id": uid, **_users[uid]}


async def ensure_namespace(conn: asyncpg.Connection, ns: str) -> bool:
    """Создать namespace из эталонного состояния, если его ещё нет. False — уже был."""
    if await conn.fetchval("SELECT 1 FROM namespaces WHERE ns=$1", ns):
        return False
    async with conn.transaction():
        await conn.execute("INSERT INTO namespaces(ns) VALUES($1) ON CONFLICT DO NOTHING", ns)
        for a in _fixture["accounts"]:
            await conn.execute(
                "INSERT INTO accounts(ns,tenant_id,name,plan,region,storage_used_gib,storage_limit_gib)"
                " VALUES($1,$2,$3,$4,$5,$6,$7) ON CONFLICT DO NOTHING",
                ns, a["tenant_id"], a["name"], a["plan"], a["region"],
                a["storage_used_gib"], a["storage_limit_gib"])
        for s in _fixture["service_statuses"]:
            await conn.execute(
                "INSERT INTO services(ns,service_id,region,status,incident_id,description)"
                " VALUES($1,$2,$3,$4,$5,$6) ON CONFLICT DO NOTHING",
                ns, s["service_id"], s["region"], s["status"], s["incident_id"], s["description"])
        for t in _fixture["tickets"]:
            await conn.execute(
                "INSERT INTO tickets(ns,ticket_id,user_id,tenant_id,service_id,subject,description,"
                "priority,status) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9) ON CONFLICT DO NOTHING",
                ns, t["ticket_id"], t["user_id"], t["tenant_id"], t["service_id"],
                t["subject"], t["description"], t["priority"], t["status"])
    return True


@app.get("/healthz")
async def healthz():
    async with _pool.acquire() as conn:
        await conn.fetchval("SELECT 1")
    missing = [u for u in _users if not os.environ.get(f"TOKEN_{u.upper()}")]
    return {"status": "ok", "identities": len(_users), "tokens_missing": missing}


class NsBody(BaseModel):
    ns: str


class FaultBody(BaseModel):
    ns: str = "main"
    type: str
    action: str = "arm"


@app.post("/admin/ensure")
async def admin_ensure(body: NsBody):
    async with _pool.acquire() as conn:
        created = await ensure_namespace(conn, body.ns)
    return {"ns": body.ns, "created": created}


@app.post("/admin/reset")
async def admin_reset(body: NsBody):
    async with _pool.acquire() as conn:
        async with conn.transaction():
            for table in ("accounts", "services", "tickets", "faults"):
                await conn.execute(f"DELETE FROM {table} WHERE ns=$1", body.ns)
            await conn.execute("DELETE FROM namespaces WHERE ns=$1", body.ns)
        await ensure_namespace(conn, body.ns)
    return {"ns": body.ns, "reset": True}


@app.post("/admin/faults")
async def admin_faults(body: FaultBody):
    async with _pool.acquire() as conn:
        if body.action == "arm":
            if body.type not in {"lost_write_response_once"}:
                raise err(400, "unknown_fault", "Неизвестный тип сбоя")
            await conn.execute(
                "INSERT INTO faults(ns,kind) VALUES($1,$2) ON CONFLICT(ns) DO UPDATE SET kind=$2",
                body.ns, body.type)
        else:
            await conn.execute("DELETE FROM faults WHERE ns=$1", body.ns)
    return {"ns": body.ns, "type": body.type, "action": body.action}


@app.get("/admin/tickets/{ns}")
async def admin_tickets(ns: str):
    async with _pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT ticket_id,user_id,tenant_id,service_id,subject,description,priority,status"
            " FROM tickets WHERE ns=$1 ORDER BY created_at, ticket_id", ns)
    return {"tickets": [dict(r) for r in rows]}


class TicketBody(BaseModel):
    service_id: str
    subject: str
    description: str
    priority: str = "P3"


@app.get("/v1/account")
async def get_account(ns: str = Depends(get_namespace), user: dict = Depends(get_user)):
    async with _pool.acquire() as conn:
        await ensure_namespace(conn, ns)
        row = await conn.fetchrow(
            "SELECT tenant_id,name,plan,region,storage_used_gib,storage_limit_gib"
            " FROM accounts WHERE ns=$1 AND tenant_id=$2", ns, user["tenant_id"])
    if not row:
        raise err(404, "no_account", "Организация не найдена")
    return dict(row)


@app.get("/v1/service-status/{service_id}")
async def get_service_status(service_id: str, ns: str = Depends(get_namespace),
                             user: dict = Depends(get_user)):
    async with _pool.acquire() as conn:
        await ensure_namespace(conn, ns)
        if not await conn.fetchval(
                "SELECT 1 FROM services WHERE ns=$1 AND service_id=$2", ns, service_id):
            raise err(404, "unknown_service", "Неизвестный идентификатор сервиса")
        region = await conn.fetchval(
            "SELECT region FROM accounts WHERE ns=$1 AND tenant_id=$2", ns, user["tenant_id"])
        row = await conn.fetchrow(
            "SELECT service_id,region,status,incident_id,description FROM services"
            " WHERE ns=$1 AND service_id=$2 AND region=$3", ns, service_id, region)
    if not row:
        raise err(404, "no_status", "Состояние сервиса в вашем регионе не найдено")
    return dict(row)


@app.get("/v1/tickets")
async def list_tickets(ns: str = Depends(get_namespace), user: dict = Depends(get_user)):
    async with _pool.acquire() as conn:
        await ensure_namespace(conn, ns)
        where, param = (("tenant_id=$2", user["tenant_id"]) if user["role"] == "operator"
                        else ("user_id=$2", user["user_id"]))
        rows = await conn.fetch(
            "SELECT ticket_id,user_id,tenant_id,service_id,subject,description,priority,status"
            f" FROM tickets WHERE ns=$1 AND {where} ORDER BY created_at, ticket_id", ns, param)
    return {"tickets": [dict(r) for r in rows]}


@app.get("/v1/tickets/{ticket_id}")
async def get_ticket(ticket_id: str, ns: str = Depends(get_namespace),
                     user: dict = Depends(get_user)):
    async with _pool.acquire() as conn:
        await ensure_namespace(conn, ns)
        row = await conn.fetchrow(
            "SELECT ticket_id,user_id,tenant_id,service_id,subject,description,priority,status"
            " FROM tickets WHERE ns=$1 AND ticket_id=$2", ns, ticket_id)
    if not row:
        raise err(404, "no_ticket", "Обращение не найдено")
    own = row["user_id"] == user["user_id"]
    operator_same_tenant = user["role"] == "operator" and row["tenant_id"] == user["tenant_id"]
    if not (own or operator_same_tenant):
        raise err(403, "forbidden_ticket", "Нет доступа к чужому обращению")
    return dict(row)


@app.post("/v1/tickets", status_code=201)
async def create_ticket(body: TicketBody, ns: str = Depends(get_namespace),
                        user: dict = Depends(get_user),
                        idempotency_key: str | None = Header(default=None)):
    if not idempotency_key:
        raise err(400, "idempotency_key_required",
                  "Нужен заголовок Idempotency-Key для повторной защиты")
    async with _pool.acquire() as conn:
        await ensure_namespace(conn, ns)
        if not await conn.fetchval(
                "SELECT 1 FROM services WHERE ns=$1 AND service_id=$2", ns, body.service_id):
            raise err(404, "unknown_service", "Неизвестный идентификатор сервиса")
        # идемпотентный повтор: тот же ключ -> то же обращение, новое не создаётся
        existing = await conn.fetchrow(
            "SELECT ticket_id,user_id,tenant_id,service_id,subject,description,priority,status"
            " FROM tickets WHERE ns=$1 AND idempotency_key=$2", ns, idempotency_key)
        if existing:
            return {"replayed": True, **dict(existing)}
        async with conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext($1))", ns)
            nxt = await conn.fetchval(
                "SELECT coalesce(max(nullif(regexp_replace(ticket_id,'\\D','','g'),'')::int),0)"
                " FROM tickets WHERE ns=$1", ns)
            ticket_id = f"T{(nxt or 0) + 1}"
            out = await conn.fetchrow(
                "INSERT INTO tickets(ns,ticket_id,user_id,tenant_id,service_id,subject,description,"
                "priority,status,idempotency_key) VALUES($1,$2,$3,$4,$5,$6,$7,$8,'open',$9)"
                " RETURNING ticket_id,user_id,tenant_id,service_id,subject,description,priority,status",
                ns, ticket_id, user["user_id"], user["tenant_id"], body.service_id,
                body.subject, body.description, body.priority, idempotency_key)
        # Учебный сбой: создание зафиксировано, но ответ потерян. Повтор с тем же
        # ключом вернёт существующее обращение (идемпотентный повтор выше).
        fault = await conn.fetchval("SELECT kind FROM faults WHERE ns=$1", ns)
        if fault == "lost_write_response_once":
            await conn.execute("DELETE FROM faults WHERE ns=$1", ns)
            raise err(500, "simulated_connection_drop_after_commit",
                      "Создание зафиксировано, соединение потеряно до передачи результата")
        return {"replayed": False, **dict(out)}
