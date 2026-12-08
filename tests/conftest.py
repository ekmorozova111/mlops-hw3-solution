"""Фикстуры тестов: имитатор LLM в отдельном потоке + клиент приложения.

Тесты выполняются в контейнере приложения (make test) и не требуют
настоящей модели — «без платных вызовов» (требование ASSIGNMENT.md, раздел 1).
"""
import os
import threading

os.environ["LLM_BASE_URL"] = "http://127.0.0.1:8011/v1"
os.environ.setdefault("MOCK_SCENARIO", "happy_account")

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from app import main as appmod
from tools.mock_llm import app as mock_app


def _start_mock_llm() -> None:
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(mock_app, host="127.0.0.1", port=8011,
                                           log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        import time

        time.sleep(0.05)


_start_mock_llm()


@pytest.fixture(scope="session")
def client():
    with TestClient(appmod.app) as c:
        yield c


@pytest.fixture()
async def aclient(client):
    """Async-клиент поверх глобального app.

    asyncpg-пул привязан к event loop: lifespan запускается заново в текущем
    асинхронном цикле теста, а по выходе глобальные объекты (пул/qdrant из
    session-клиента) восстанавливаются — иначе следующие sync-тесты получают
    закрытый пул из чужого цикла.
    """
    saved_pool, saved_qdrant = appmod.pool, appmod.qdrant
    ctx = appmod.app.router.lifespan_context(appmod.app)
    await ctx.__aenter__()
    try:
        async with AsyncClient(transport=ASGITransport(app=appmod.app),
                               base_url="http://test") as c:
            yield c
    finally:
        try:
            await ctx.__aexit__(None, None, None)
        except Exception:
            pass
        appmod.pool, appmod.qdrant = saved_pool, saved_qdrant


def auth(user: str) -> dict:
    token = next(t for t, uid in appmod.settings.tokens.items() if uid == user)
    return {"Authorization": f"Bearer {token}"}


def auth_ns(user: str, ns: str) -> dict:
    h = auth(user)
    h["X-Test-Namespace"] = ns
    return h


def fresh_ns(prefix: str = "test") -> str:
    import uuid

    return f"{prefix}-{uuid.uuid4().hex[:10]}"
