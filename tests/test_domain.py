"""Контракты HTTP-сервиса предметной области: права, идемпотентность, сбои."""
import uuid

import httpx
import pytest

DOMAIN = "http://domain:8000"


def ns_new() -> str:
    return f"domtest-{uuid.uuid4().hex[:10]}"


def auth(user: str, ns: str) -> dict:
    import os

    tok = os.environ[f"TOKEN_{user.upper()}"]
    return {"Authorization": f"Bearer {tok}", "X-Test-Namespace": ns}


@pytest.fixture()
def ns():
    n = ns_new()
    httpx.post(f"{DOMAIN}/admin/ensure", json={"ns": n})
    return n


def test_account_of_own_org(ns):
    r = httpx.get(f"{DOMAIN}/v1/account", headers=auth("alice", ns))
    assert r.status_code == 200 and r.json()["plan"] == "Team" and r.json()["tenant_id"] == "aurora"
    r = httpx.get(f"{DOMAIN}/v1/account", headers=auth("boris", ns))
    assert r.status_code == 200 and r.json()["tenant_id"] == "borealis"


def test_unknown_token(ns):
    r = httpx.get(f"{DOMAIN}/v1/account", headers={"Authorization": "Bearer garbage",
                                                   "X-Test-Namespace": ns})
    assert r.status_code == 401


def test_service_status_validation(ns):
    r = httpx.get(f"{DOMAIN}/v1/service-status/upload", headers=auth("alice", ns))
    assert r.status_code == 200 and r.json()["status"] == "degraded"  # eu-регион Aurora
    r = httpx.get(f"{DOMAIN}/v1/service-status/nope", headers=auth("alice", ns))
    assert r.status_code == 404


def test_ticket_access_rules(ns):
    # alice видит своё; boris — нет; olga (operator aurora) — да
    r = httpx.get(f"{DOMAIN}/v1/tickets/T100", headers=auth("alice", ns))
    assert r.status_code == 200
    r = httpx.get(f"{DOMAIN}/v1/tickets/T100", headers=auth("boris", ns))
    assert r.status_code == 403
    r = httpx.get(f"{DOMAIN}/v1/tickets/T100", headers=auth("olga", ns))
    assert r.status_code == 200
    # boris видит своё T200
    r = httpx.get(f"{DOMAIN}/v1/tickets/T200", headers=auth("boris", ns))
    assert r.status_code == 200


def test_create_ticket_idempotency(ns):
    body = {"service_id": "upload", "subject": "Тест", "description": "Идемпотентность"}
    key = uuid.uuid4().hex
    r1 = httpx.post(f"{DOMAIN}/v1/tickets", json=body,
                    headers=auth("alice", ns) | {"Idempotency-Key": key})
    assert r1.status_code == 201 and r1.json()["replayed"] is False
    r2 = httpx.post(f"{DOMAIN}/v1/tickets", json=body,
                    headers=auth("alice", ns) | {"Idempotency-Key": key})
    assert r2.status_code in (200, 201) and r2.json()["replayed"] is True
    assert r2.json()["ticket_id"] == r1.json()["ticket_id"]
    # без ключа — 400
    r3 = httpx.post(f"{DOMAIN}/v1/tickets", json=body, headers=auth("alice", ns))
    assert r3.status_code == 400


def test_lost_write_response_once(ns):
    body = {"service_id": "search", "subject": "Потеря ответа", "description": "fault"}
    key = uuid.uuid4().hex
    httpx.post(f"{DOMAIN}/admin/faults", json={"ns": ns, "type": "lost_write_response_once",
                                               "action": "arm"})
    r1 = httpx.post(f"{DOMAIN}/v1/tickets", json=body,
                    headers=auth("alice", ns) | {"Idempotency-Key": key})
    assert r1.status_code == 500  # создание зафиксировано, ответ потерян
    r2 = httpx.post(f"{DOMAIN}/v1/tickets", json=body,
                    headers=auth("alice", ns) | {"Idempotency-Key": key})
    assert r2.status_code in (200, 201) and r2.json()["replayed"] is True
    assert r2.json()["ticket_id"].startswith("T")


def test_namespace_isolation(ns):
    n2 = ns_new()
    httpx.post(f"{DOMAIN}/admin/ensure", json={"ns": n2})
    body = {"service_id": "upload", "subject": "Изоляция", "description": "ns"}
    r = httpx.post(f"{DOMAIN}/v1/tickets", json=body,
                   headers=auth("alice", ns) | {"Idempotency-Key": "k1"})
    assert r.status_code == 201
    t1 = (httpx.get(f"{DOMAIN}/admin/tickets/{ns}")).json()["tickets"]
    t2 = (httpx.get(f"{DOMAIN}/admin/tickets/{n2}")).json()["tickets"]
    assert len([t for t in t1 if t["subject"] == "Изоляция"]) == 1
    assert len([t for t in t2 if t["subject"] == "Изоляция"]) == 0
