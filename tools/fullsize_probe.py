"""Проба РАЗМЕРА запроса изнутри контейнера: малый vs большой POST к llama-server."""
import asyncio
import json
import sys
import time

sys.path.insert(0, "/srv")

import httpx

from app.settings import settings


def messages_for(approx_tokens: int) -> list:
    unit = ("Правила банка: возврат 14 дней, блокировка карты при 3 неверных PIN, "
            "переводы до 100000 в сутки. ")
    filler = unit * max(1, approx_tokens // 20)
    return [{"role": "system", "content": filler[: approx_tokens * 4]},
            {"role": "user", "content": "Ответь одним словом: пинг"}]


TOOLS = [
    {"type": "function", "function": {"name": "get_account",
        "description": "Получить данные счёта клиента",
        "parameters": {"type": "object",
                       "properties": {"account_id": {"type": "string"}},
                       "required": ["account_id"]}}},
    {"type": "function", "function": {"name": "search_knowledge",
        "description": "Поиск по базе знаний",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
]


async def probe(approx_tokens: int) -> None:
    payload = {
        "model": settings.llm_model,
        "messages": messages_for(approx_tokens),
        "tools": TOOLS,
        "tool_choice": "auto",
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.2, "top_p": 0.9,
        "max_tokens": 256,
    }
    headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
    t0 = time.monotonic()
    content, reasoning, usage, ttft, n = "", "", {}, None, 0
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(
                connect=10, read=60, write=30, pool=10)) as c:
            async with c.stream("POST", f"{settings.llm_base_url}/chat/completions",
                                json=payload, headers=headers) as r:
                print(f"  HTTP {r.status_code}")
                if r.status_code >= 400:
                    await r.aread()
                    print("  тело:", r.text[:300])
                    return
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    d = line[5:].strip()
                    if d == "[DONE]":
                        break
                    n += 1
                    ch = json.loads(d)
                    delta = (ch.get("choices") or [{}])[0].get("delta") or {}
                    piece = delta.get("content") or ""
                    if piece:
                        if ttft is None:
                            ttft = time.monotonic() - t0
                        content += piece
                    reasoning += delta.get("reasoning_content") or ""
                    if ch.get("usage"):
                        usage = ch["usage"]
        took = time.monotonic() - t0
        print(f"  ок за {took:.1f}s: чанков={n}, "
              f"ttft_контента={round(ttft, 2) if ttft else '—'}s, "
              f"контент={len(content)} симв. ('{content[:40]}'), "
              f"reasoning={len(reasoning)} симв., usage={usage}")
    except Exception as exc:
        print(f"  ПРОВАЛ за {time.monotonic() - t0:.1f}s: "
              f"{type(exc).__name__}: {str(exc)[:300]}")


async def main() -> None:
    print(f"URL={settings.llm_base_url!r}, model={settings.llm_model!r}")
    for size in (200, 2000, 5000, 10000):
        print(f"[проба ~{size} входных токенов]")
        await probe(size)


asyncio.run(main())
