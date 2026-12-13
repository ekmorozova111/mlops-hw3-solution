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

# Reasoning-модель отдаёт скрытые размышления в delta.reasoning_content: это не ответ,
# но они расходуют max_tokens (проба/судья получали пустой вывод). llama-server
# отключает их флагом шаблона chat_template_kwargs.enable_thinking=false (как
# app/llm.py: config model.disable_thinking); иные провайдеры убирают поле после HTTP 400.
LLM_ENABLE_THINKING = os.environ.get("LLM_ENABLE_THINKING", "0").lower() in (
    "1", "true", "yes", "on")
_THINK_BIAS: dict = {"ts": 0.0, "payload": {}}


def llm_template_kwargs() -> dict:
    return {} if LLM_ENABLE_THINKING else {"chat_template_kwargs": {"enable_thinking": False}}


def llm_headers() -> dict:
    return {"Authorization": f"Bearer {LLM_API_KEY}"} if LLM_API_KEY else {}


def llm_think_bias() -> dict:
    """logit_bias против токена <think> (llama-server: POST /tokenize).

    С enable_thinking=false модель всё же может начать ответ с текстового
    <think> и потратить весь max_tokens на «размышления» (как в app/llm.py).
    Идентификатор токена кэшируется; без расширения запрет не применяется."""
    global _THINK_BIAS
    if _THINK_BIAS["ts"] and time.time() - _THINK_BIAS["ts"] < 600:
        return _THINK_BIAS["payload"]
    payload: dict = {}
    base = LLM_BASE_URL.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    try:
        r = httpx.post(base + "/tokenize", json={"content": "<think>"},
                       headers=llm_headers(), timeout=5.0)
        tokens: list = []
        if r.status_code == 200:
            tokens = r.json().get("tokens") or []
        if len(tokens) == 1:
            payload = {"logit_bias": {str(tokens[0]): -100}}
    except Exception as exc:
        print(f"предупреждение: logit_bias против <think> недоступен: {exc}")
    _THINK_BIAS = {"ts": time.time(), "payload": payload}
    return payload


async def llm_chat(payload: dict, timeout_s: float = 120.0) -> httpx.Response:
    """POST /chat/completions (без стрима) с флагом шаблона диалога. Провайдер,
    не знающий необязательные расширения (chat_template_kwargs, logit_bias,
    response_format), отвечает 400 — тогда повтор без отклонённого поля."""
    payload = {**payload, **llm_template_kwargs()}
    if "chat_template_kwargs" in payload:
        payload.update(llm_think_bias())
    async with httpx.AsyncClient(timeout=timeout_s) as client:
        r = await client.post(LLM_BASE_URL + "/chat/completions", json=payload,
                              headers=llm_headers())
        for ext in ("chat_template_kwargs", "logit_bias", "response_format"):
            if r.status_code == 400 and ext in payload:
                payload.pop(ext)
                r = await client.post(LLM_BASE_URL + "/chat/completions", json=payload,
                                      headers=llm_headers())
    return r


async def llm_probe(timeout_s: float = 45.0) -> tuple[bool, str]:
    """Проверка РЕАЛЬНОЙ генерации LLM (а не только /models).

    llama-server может отвечать на /models и /health, но падать на каждом
    /chat/completions (GPU-сбой, незавершённая загрузка модели, повреждённый
    кэш) — тогда eval превращается в 48 таймаутов. Мини-запрос на 8 токенов
    отличает «порт открыт» от «модель генерирует» за секунды."""
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": "Ответь одним словом: пинг"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": False,
    }
    try:
        r = await llm_chat(payload, timeout_s=timeout_s)
        if r.status_code >= 400:
            body = r.text[:200].replace("\n", " ")
            return False, f"HTTP {r.status_code} от {LLM_BASE_URL}/chat/completions: {body}"
        data = r.json()
        content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
        usage = data.get("usage") or {}
        if not content.strip():
            return False, (f"HTTP 200, но вывод пуст (токены: "
                           f"{usage.get('prompt_tokens', '?')}/{usage.get('completion_tokens', '?')}) "
                           f"— модель не выдаёт ответ")
        return True, (f"генерация работает: {content.strip()[:60]!r} "
                      f"(токены: {usage.get('prompt_tokens', '?')}/"
                      f"{usage.get('completion_tokens', '?')})")
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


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
