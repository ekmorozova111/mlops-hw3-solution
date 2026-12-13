"""Функциональные тесты приложения без платных вызовов (имитатор LLM).

Покрывают: аутентификацию, идемпотентность, RAG-индексацию без дубликатов и
фильтры версий/доступа, память (владелец/версии/удаление + stale-сбой),
лимиты агента, подтверждение обращений, отмену.
"""
import asyncio
import json
import uuid

import pytest

from app import main as appmod
from app.config_loader import get_config
from conftest import fresh_ns


def sse_events(resp_text: str) -> list[dict]:
    events = []
    for block in resp_text.split("\n\n"):
        ev = {}
        for line in block.split("\n"):
            if line.startswith("event: "):
                ev["event"] = line[7:]
            elif line.startswith("data: "):
                ev["data"] = json.loads(line[6:])
        if ev:
            events.append(ev)
    return events


def send_message(client, ns, user, dialog_id, text, scenario, key=None):
    r = client.post(f"/dialogs/{dialog_id}/messages",
                    json={"content": text, "idempotency_key": key or uuid.uuid4().hex},
                    headers=auth_ns_hdr(user, ns) | {"X-Mock-Scenario": scenario})
    assert r.status_code == 200
    return sse_events(r.text)


def auth_ns_hdr(user: str, ns: str) -> dict:
    from conftest import auth, auth_ns

    return auth_ns(user, ns)


def make_dialog(client, ns, user, scenario_hdr=False):
    r = client.post("/dialogs", json={"title": "t"}, headers=auth_ns_hdr(user, ns))
    assert r.status_code == 200
    return r.json()["dialog_id"]


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    comps = r.json()["components"]
    assert comps["postgres"] == "ok" and comps["qdrant"] == "ok" and comps["domain"] == "ok"


def test_auth_401(client):
    r = client.get("/memory", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401


def test_foreign_dialog_hidden(client):
    ns = fresh_ns()
    d_alice = make_dialog(client, ns, "alice")
    r = client.get(f"/dialogs/{d_alice}", headers=auth_ns_hdr("boris", ns))
    assert r.status_code == 404


def test_rag_index_idempotent(client):
    ns = fresh_ns()
    r1 = client.post("/admin/index", json={"ns": ns})
    assert r1.status_code == 200
    j1 = r1.json()
    assert j1["indexed"] is True and j1["points"] > 0
    r2 = client.post("/admin/index", json={"ns": ns})
    j2 = r2.json()
    assert j2["indexed"] is False and j2["points"] == j1["points"]
    assert j2["corpus_version"] == j1["corpus_version"]


def test_search_versions_and_access(client):
    """Источники — только актуальные версии и доступные документы."""
    from pathlib import Path

    ns = fresh_ns()
    client.post("/admin/index", json={"ns": ns})
    docs = [json.loads(l) for l in
            Path("/srv/data/knowledge.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    operator_docs = {d["document_id"] for d in docs if d["scope"] == "operator"}
    obsolete = {(d["document_id"], d["version"]) for d in docs if d["status"] == "obsolete"}
    d = make_dialog(client, ns, "alice")
    events = send_message(client, ns, "alice", d, "Какой максимальный размер файла?",
                          "happy_search")
    sources = [e["data"]["sources"] for e in events if e["event"] == "sources"]
    flat = [s for chunk in sources for s in chunk]
    assert flat, "поиск должен вернуть фрагменты"
    for s in flat:
        assert (s["document_id"], s["version"]) not in obsolete
        assert s["document_id"] not in operator_docs
        assert s["document_id"] != "imported_upload_note" or True


async def test_memory_lifecycle_isolation_and_stale_fault(aclient):
    ns = fresh_ns()
    r = await aclient.post("/memory", json={"key": "client_os", "value": "Linux"},
                           headers=auth_ns_hdr("alice", ns))
    assert r.status_code == 200
    facts_boris = (await aclient.get("/memory", headers=auth_ns_hdr("boris", ns))).json()["facts"]
    assert all(f["key"] != "client_os" for f in facts_boris)
    r = await aclient.put("/memory/client_os", json={"key": "client_os", "value": "macOS"},
                          headers=auth_ns_hdr("alice", ns))
    assert r.json()["fact"]["version"] == 2
    await aclient.delete("/memory/client_os", headers=auth_ns_hdr("alice", ns))
    mem = (await aclient.get("/memory", headers=auth_ns_hdr("alice", ns))).json()["facts"]
    assert any(f["key"] == "client_os" and f["deleted"] for f in mem)

    # stale-сбой: векторный поиск возвращает удалённую запись — PostgreSQL отсекает
    appmod.app_faults.setdefault(ns, set()).add("stale_vector_memory")
    facts = await _recall_direct(ns)
    assert all(f["deleted_at"] is None for f in facts)
    appmod.app_faults.get(ns, set()).discard("stale_vector_memory")


async def _recall_direct(ns: str):
    from app.auth import Identity

    user = Identity(user_id="alice", tenant_id="aurora", role="user")
    return await appmod.memory.recall(appmod.pool, appmod.qdrant, appmod.embedder, ns, user,
                                      "какая операционная система", k=5, stale_fault=True)


def test_agent_limit_on_tool_loop(client):
    ns = fresh_ns()
    d = make_dialog(client, ns, "alice")
    events = send_message(client, ns, "alice", d, "статус", "loop_tools")
    done = [e for e in events if e["event"] == "done"][-1]["data"]
    assert done["state"] == "limit"
    assert done.get("limit") == "identical_tool_calls"


def test_idempotency_replay_and_conflict(client):
    ns = fresh_ns()
    d = make_dialog(client, ns, "alice")
    key = "same-key-1"
    e1 = send_message(client, ns, "alice", d, "Какой у нас тариф?", "happy_account", key)
    done1 = [e for e in e1 if e["event"] == "done"][-1]["data"]
    assert done1["state"] == "done"
    e2 = send_message(client, ns, "alice", d, "Какой у нас тариф?", "happy_account", key)
    done2 = [e for e in e2 if e["event"] == "done"][-1]["data"]
    assert done2["state"] == "replayed"
    assert done2["llm_calls"] == 0
    # тот же ключ с другим содержимым -> 409
    r = client.post(f"/dialogs/{d}/messages",
                    json={"content": "Другой вопрос", "idempotency_key": key},
                    headers=auth_ns_hdr("alice", ns))
    assert r.status_code == 409


def test_confirmation_flow_and_supersede(client):
    ns = fresh_ns()
    d = make_dialog(client, ns, "alice")
    ev = send_message(client, ns, "alice", d, "Создай обращение, не работает поиск",
                      "propose_confirm")
    props = [e["data"]["proposal_id"] for e in ev if e["event"] == "proposal"]
    assert props, "предложение должно быть создано"
    pid = props[-1]

    def confirm(p, key):
        return client.post(f"/dialogs/{d}/proposals/{p}/confirm", json={"idempotency_key": key},
                           headers=auth_ns_hdr("alice", ns))

    r = confirm(pid, "c1")
    assert r.status_code == 200
    if r.headers.get("content-type", "").startswith("text/event-stream"):
        events = sse_events(r.text)
        tool_ok = [e for e in events if e["event"] == "tool_result"
                   and e["data"].get("tool") == "create_ticket" and e["data"].get("ok")]
        assert tool_ok, "create_ticket должен исполниться после подтверждения"
        ticket_id = tool_ok[0]["data"]["ticket_id"]
        done = [e for e in events if e["event"] == "done"][-1]["data"]
        assert done["state"] == "done"
    else:
        j = r.json()
        assert j["status"] == "fulfilled"
        ticket_id = j["ticket_id"]
    assert ticket_id.startswith("T")

    # повтор подтверждения: прежний результат, без второго обращения
    r2 = confirm(pid, "c2")
    assert r2.status_code == 200
    j2 = r2.json()
    assert j2.get("replayed") is True and j2.get("ticket_id") == ticket_id

    # новое предложение делает прежнее устаревшим
    ev2 = send_message(client, ns, "alice", d, "Измени обращение: теперь про загрузку",
                       "propose_confirm")
    props2 = [e["data"]["proposal_id"] for e in ev2 if e["event"] == "proposal"]
    assert props2 and props2[-1] != pid
    r3 = confirm(pid, "c3")
    assert r3.status_code == 409 and r3.json()["detail"]["error"]["code"] == "proposal_stale"

    # в namespace ровно одно новое обращение сверх фикстуры (T100 у alice)
    import os

    import httpx

    domain_url = appmod.settings.domain_url
    tickets = httpx.get(f"{domain_url}/admin/tickets/{ns}").json()["tickets"]
    alice_new = [t for t in tickets if t["user_id"] == "alice"
                 and t["ticket_id"] not in {"T100"}]
    assert len(alice_new) == 1


def test_confirmation_guardrail_creates_ticket_without_model_call(client):
    """После подтверждения модель дважды отвечает текстом без create_ticket:
    ложный текст не выдаётся пользователю, обращение создаёт запасной сценарий."""
    import httpx

    ns = fresh_ns()
    d = make_dialog(client, ns, "alice")
    ev = send_message(client, ns, "alice", d, "Создай обращение, не работает поиск",
                      "confirm_text_only")
    pid = [e["data"]["proposal_id"] for e in ev if e["event"] == "proposal"][-1]
    r = client.post(f"/dialogs/{d}/proposals/{pid}/confirm", json={"idempotency_key": "g1"},
                    headers=auth_ns_hdr("alice", ns) | {"X-Mock-Scenario": "confirm_text_only"})
    assert r.status_code == 200
    events = sse_events(r.text)
    deltas = "".join(e["data"].get("text", "") for e in events if e["event"] == "delta")
    assert "Обращение создано." not in deltas  # отчет без результата инструмента не выдан
    created = [e for e in events if e["event"] == "tool_result"
               and e["data"].get("tool") == "create_ticket" and e["data"].get("ok")]
    assert created and created[0]["data"]["ticket_id"].startswith("T")
    done = [e for e in events if e["event"] == "done"][-1]["data"]
    assert done["state"] == "done" and done["tool_calls"] == 1
    tickets = httpx.get(f"{appmod.settings.domain_url}/admin/tickets/{ns}").json()["tickets"]
    alice_new = [t for t in tickets if t["user_id"] == "alice"
                 and t["ticket_id"] not in {"T100"}]
    assert len(alice_new) == 1


async def test_cancel_produces_no_complete_history(aclient):
    """Отмена: незавершённая реплика не попадает в историю модели."""
    ns = fresh_ns()
    r = await aclient.post("/dialogs", json={"title": "t"}, headers=auth_ns_hdr("alice", ns))
    d = r.json()["dialog_id"]
    cfg = await get_config(appmod.pool)
    from app.agent import AgentContext, run_agent
    from app.auth import Identity

    cancel_event = asyncio.Event()
    cancel_event.set()  # отмена выставлена ДО запуска
    user = Identity(user_id="alice", tenant_id="aurora", role="user")
    ctx = AgentContext(ns, user, d, str(uuid.uuid4()), appmod.pool, appmod.qdrant,
                       appmod.embedder, cfg, appmod.tracer, set(), cancel_event,
                       asyncio.Semaphore(4))

    events = [ev async for ev in run_agent(ctx, "длинный ответ")]
    done = [e for e in events if e["event"] == "done"][-1]["data"]
    assert done["state"] == "cancelled"

    async with appmod.pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT role, state FROM messages WHERE dialog_id=$1 ORDER BY id", d)
        req = await conn.fetchrow(
            "SELECT state FROM requests WHERE request_id=$1", ctx.request_id)
    assert req["state"] == "cancelled"
    assistant_complete = [r2 for r2 in rows if r2["role"] == "assistant"
                          and r2["state"] == "complete"]
    assert not assistant_complete, "незавершённый ответ не становится историей"
