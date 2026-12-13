"""Двухфазное создание обращения: предложение -> отдельное техническое подтверждение.

- Подтверждение связывается с пользователем, содержимым и идентификатором
  предложения; свободное «да» в тексте подтверждением не считается.
- Изменение содержимого делает прежнее предложение superseded: его подтверждение
  отклоняется, требуется новое подтверждение.
- create_ticket (решение модели) исполняется только для confirmed-предложения;
  ключ идемпотентности = proposal_id, поэтому повтор после потери ответа
  возвращает прежнее обращение и не создаёт новое.
"""
import json
import logging
from uuid import uuid4

from fastapi import HTTPException

from . import domain_client

log = logging.getLogger("hw3.proposals")


async def create(pool, ns: str, user, dialog_id: str, args: dict) -> dict:
    proposal_id = str(uuid4())
    async with pool.acquire() as conn:
        async with conn.transaction():
            # изменение предложения отменяет прежние: любое НОВОЕ предложение
            # делает все предыдущие в диалоге устаревшими (confirm старого = 409 stale)
            await conn.execute(
                "UPDATE proposals SET status='superseded'"
                " WHERE dialog_id=$1 AND status <> 'superseded'", dialog_id)
            row = await conn.fetchrow(
                "INSERT INTO proposals(proposal_id,dialog_id,ns,user_id,service_id,subject,body)"
                " VALUES($1,$2,$3,$4,$5,$6,$7) RETURNING proposal_id,service_id,subject,body,status",
                proposal_id, dialog_id, ns, user.user_id, args.get("service_id"),
                args["subject"], args["description"])
    # proposal_id из RETURNING приходит как uuid.UUID (колонка UUID в схеме) —
    # приводим к str, иначе json.dumps в SSE/истории падает
    # ("Object of type UUID is not JSON serializable")
    return {**dict(row), "proposal_id": str(row["proposal_id"])}


async def confirm(pool, ns: str, user, dialog_id: str, proposal_id: str,
                  client_key: str | None = None) -> dict:
    """Техническое подтверждение (кнопка интерфейса). Возвращает действие для UI."""
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT proposal_id,dialog_id,ns,user_id,service_id,subject,body,status,ticket_id"
            " FROM proposals WHERE proposal_id=$1", proposal_id)
        if not row or row["ns"] != ns or row["user_id"] != user.user_id \
                or str(row["dialog_id"]) != dialog_id:
            raise HTTPException(status_code=404, detail={"error": {"code": "no_proposal",
                                    "message": "Предложение не найдено (или чужое)"}})
        if row["status"] == "superseded":
            raise HTTPException(status_code=409, detail={"error": {"code": "proposal_stale",
                                    "message": "Предложение устарело: текст обращения был "
                                               "изменён. Подтвердите актуальное предложение."}})
        if row["status"] == "fulfilled":
            # повтор подтверждения после потери ответа: прежний результат, без создания
            return {"proposal_id": proposal_id, "status": "fulfilled",
                    "ticket_id": row["ticket_id"], "replayed": True}
        await conn.execute(
            "UPDATE proposals SET status='confirmed', confirmed_at=now() WHERE proposal_id=$1",
            proposal_id)
    return {"proposal_id": proposal_id, "status": "confirmed", "replayed": False}


async def fulfill(pool, ns: str, user, dialog_id: str, proposal_id: str) -> dict:
    """Исполнение подтверждённого предложения: create_ticket с ключом=proposal_id."""
    if not proposal_id:
        return {"tool": "create_ticket", "ok": False,
                "error": {"code": "proposal_required",
                          "message": "Нужен proposal_id подтверждённого предложения. "
                                     "Подтверждение выполняется кнопкой в интерфейсе."}}
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT proposal_id,dialog_id,ns,user_id,service_id,subject,body,status,ticket_id"
            " FROM proposals WHERE proposal_id=$1", proposal_id)
    if not row or row["ns"] != ns or row["user_id"] != user.user_id \
            or str(row["dialog_id"]) != dialog_id:
        return {"tool": "create_ticket", "ok": False,
                "error": {"code": "no_proposal", "message": "Предложение не найдено"}}
    if row["status"] == "fulfilled":
        return {"tool": "create_ticket", "ok": True, "ticket_id": row["ticket_id"],
                "replayed": True,
                "message": "Обращение уже создано ранее по этому подтверждению."}
    if row["status"] != "confirmed":
        return {"tool": "create_ticket", "ok": False,
                "error": {"code": "not_confirmed",
                          "message": f"Предложение в статусе {row['status']}: требуется "
                                     "отдельное подтверждение пользователя в интерфейсе."}}
    body = {"service_id": row["service_id"] or "upload", "subject": row["subject"],
            "description": row["body"], "priority": "P3"}
    try:
        out = await domain_client.domain_post(
            ns, user, "/v1/tickets", body, idempotency_key=proposal_id)
    except domain_client.DomainError as exc:
        # потеря ответа после фиксации: модель получает контролируемую ошибку,
        # повтор с тем же proposal_id вернёт то же обращение (ключ идемпотентности)
        log.warning("create_ticket domain error: %s %s", exc.code, exc.message)
        return {"tool": "create_ticket", "ok": False,
                "error": {"code": exc.code, "message": exc.message + " Повторите вызов "
                          "create_ticket с тем же proposal_id после подтверждения."}}
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE proposals SET status='fulfilled', ticket_id=$2 WHERE proposal_id=$1",
            proposal_id, out["ticket_id"])
    return {"tool": "create_ticket", "ok": True, "ticket_id": out["ticket_id"],
            "replayed": out.get("replayed", False), "status": out.get("status", "open")}
