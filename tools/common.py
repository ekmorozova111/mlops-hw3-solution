"""Общие утилиты host-инструментов: чтение .env, клиенты app/domain, SSE-потребление."""
import json
import os
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def load_env() -> None:
    """Дополняет os.environ значениями из .env (не перезаписывая уже заданные)."""
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


load_env()

APP_URL = os.environ.get("APP_URL", "http://127.0.0.1:8000")
DOMAIN_URL = os.environ.get("DOMAIN_URL", "http://127.0.0.1:8010")
# host-инструменты запускаются вне docker, где алиас host.docker.internal не резолвится:
# для host-проверок заменяем его на 127.0.0.1 (внутри контейнеров URL остаётся прежним)
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8080/v1").replace(
    "host.docker.internal", "127.0.0.1")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen-agentworld-35b-a3b")

TOKENS = {uid: os.environ.get(f"TOKEN_{uid.upper()}", "")
          for uid in ("alice", "anton", "olga", "boris")}


def auth_headers(user_id: str, ns: str | None = None) -> dict:
    h = {"Authorization": f"Bearer {TOKENS[user_id]}"}
    if ns:
        h["X-Test-Namespace"] = ns
    return h


async def app_post(path: str, body: dict | None = None) -> dict:
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(APP_URL + path, json=body or {})
        resp.raise_for_status()
        return resp.json()


async def app_get(path: str) -> dict:
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(APP_URL + path)
        resp.raise_for_status()
        return resp.json()


async def ensure_namespace(ns: str, index: bool = True) -> None:
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(DOMAIN_URL + "/admin/ensure", json={"ns": ns})
        resp.raise_for_status()
        if index:
            resp = await client.post(APP_URL + "/admin/index", json={"ns": ns})
            resp.raise_for_status()


async def stream_sse(client: httpx.AsyncClient, method: str, url: str, *,
                     headers: dict, json_body: dict | None = None,
                     on_event=None) -> dict:
    """Потребляет SSE-поток, возвращает агрегат: answer, sources, tools, proposals,
    done, errors, ttft_ms."""
    agg = {"answer": "", "sources": [], "tools": [], "proposals": [], "done": None,
           "errors": [], "ttft_ms": None, "raw": []}
    t0 = time.monotonic()
    async with client.stream(method, url, headers=headers, json=json_body) as resp:
        if resp.status_code >= 400:
            body = (await resp.aread()).decode(errors="replace")
            raise RuntimeError(f"HTTP {resp.status_code}: {body[:300]}")
        async for line in resp.aiter_lines():
            if line.startswith("event: "):
                cur_event = line[7:].strip()
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                agg["raw"].append({"event": cur_event, "data": data})
                if cur_event == "delta":
                    if agg["ttft_ms"] is None and data.get("text"):
                        agg["ttft_ms"] = int((time.monotonic() - t0) * 1000)
                    agg["answer"] += data.get("text", "")
                elif cur_event == "sources":
                    agg["sources"].extend(data.get("sources", []))
                elif cur_event == "tool_call":
                    agg["tools"].append({"tool": data.get("tool"), "args": data.get("arguments")})
                elif cur_event == "proposal":
                    agg["proposals"].append(data)
                elif cur_event == "error":
                    agg["errors"].append(data)
                elif cur_event == "done":
                    agg["done"] = data
                if on_event:
                    on_event(cur_event, data)
    return agg


def percentile(values: list[float], p: float) -> float:
    """Интерполяционный перцентиль; при малой выборке результат грубый."""
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * (p / 100.0)
    f, c = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
