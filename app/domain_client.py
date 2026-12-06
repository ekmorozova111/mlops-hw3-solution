"""Вызовы HTTP-сервиса предметной области в доверенном контексте.

Токен пользователя и namespace подставляются сервером; модель не может
изменить ни того, ни другого. namespace обеспечивает изоляцию сценариев.
"""
import logging

import httpx

from .settings import settings

log = logging.getLogger("hw3.domain")


def domain_headers(ns: str, user) -> dict:
    token = next((tok for tok, uid in settings.tokens.items() if uid == user.user_id), "")
    return {"Authorization": f"Bearer {token}", "X-Test-Namespace": ns}


class DomainError(Exception):
    def __init__(self, status: int, code: str, message: str, path: str) -> None:
        super().__init__(f"{code}: {message}")
        self.status = status
        self.code = code
        self.message = message
        self.path = path


def _error_from(resp: httpx.Response, path: str) -> DomainError:
    try:
        detail = resp.json().get("detail", {})
        err = detail.get("error") or {"code": f"http_{resp.status_code}", "message": str(detail)[:200]}
    except ValueError:
        err = {"code": f"http_{resp.status_code}", "message": resp.text[:200]}
    return DomainError(resp.status_code, err.get("code", "http_error"),
                       err.get("message", ""), path)


async def domain_get(ns: str, user, path: str, timeout: float = 10.0) -> dict:
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.get(settings.domain_url + path, headers=domain_headers(ns, user))
    if resp.status_code >= 400:
        raise _error_from(resp, path)
    return resp.json()


async def domain_post(ns: str, user, path: str, body: dict, idempotency_key: str | None = None,
                      timeout: float = 10.0) -> dict:
    headers = domain_headers(ns, user)
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(settings.domain_url + path, json=body, headers=headers)
    if resp.status_code >= 400:
        raise _error_from(resp, path)
    return resp.json()


async def admin_post(path: str, body: dict) -> dict:
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(settings.domain_url + path, json=body)
    if resp.status_code >= 400:
        raise _error_from(resp, path)
    return resp.json()
