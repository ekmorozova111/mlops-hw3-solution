"""Клиент llama-server (OpenAI-совместимый /v1/chat/completions, стрим + tools).

- Повторы ограничены (429/5xx/таймаут/сеть) с общей длительностью запроса;
- бюджет входа проверяется ДО запроса, выход ограничивается max_tokens;
- TTFT вызова — время до первого содержательного фрагмента (не служебного);
- usage берётся из финального чанка (stream_options.include_usage).
"""
import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from .settings import settings

log = logging.getLogger("hw3.llm")


class LLMError(Exception):
    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind  # rate_limit | server | timeout | connection | bad_request


def est_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def estimate_input_tokens(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        total += est_tokens(m.get("content") or "")
        for tc in m.get("tool_calls") or []:
            total += est_tokens(tc["function"]["arguments"])
    return total


@dataclass
class CallStats:
    ttft_ms: int | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    retries: int = 0


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


async def chat_stream(messages: list[dict], tools: list[dict], cfg: dict,
                      deadline_monotonic: float, semaphore: asyncio.Semaphore,
                      gen, stats: CallStats, cancel_event: asyncio.Event) -> AsyncIterator[dict]:
    """Асинхронный генератор событий вызова модели: {"type":"delta",...}, затем
    {"type":"final", content, calls, usage}. Бюджет входа проверяется до запроса."""
    budget = cfg["budget"]
    timeouts = cfg["timeouts"]
    retries = cfg["retries"]

    est_in = estimate_input_tokens(messages)
    if est_in > budget["max_input_tokens"]:
        raise LLMError("bad_request",
                       f"Бюджет входа превышен: {est_in} > {budget['max_input_tokens']} токенов (до запроса)")

    payload = {
        "model": settings.llm_model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": cfg["model"]["temperature"],
        "top_p": cfg["model"]["top_p"],
        "max_tokens": budget["max_output_tokens"],
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    async with semaphore:
        last_err: LLMError | None = None
        for attempt in range(1, retries["max_attempts"] + 1):
            try:
                async for ev in _attempt(payload, read_timeout(timeouts, deadline_monotonic),
                                         deadline_monotonic, gen, stats, cancel_event):
                    yield ev
                return  # успешная попытка
            except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.WriteTimeout) as exc:
                last_err = LLMError("timeout", f"Таймаут LLM: {exc}")
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError) as exc:
                last_err = LLMError("connection", f"Сетевая ошибка LLM: {exc}")
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                text = exc.response.text[:200] if exc.response is not None else ""
                if code == 429:
                    last_err = LLMError("rate_limit", f"429 от провайдера: {text}")
                elif code >= 500:
                    last_err = LLMError("server", f"5xx от провайдера: {text}")
                else:
                    raise LLMError("bad_request", f"HTTP {code}: {text}")
            stats.retries += 1
            gen.update(retry=attempt, last_error=str(last_err))
            if time.monotonic() >= deadline_monotonic:
                break
            await asyncio.sleep(retries["backoff_seconds"] * attempt)
        raise last_err or LLMError("server", "Неизвестная ошибка LLM")


def read_timeout(timeouts: dict, deadline_monotonic: float) -> float:
    remaining = deadline_monotonic - time.monotonic()
    return max(1.0, min(timeouts["llm_read_seconds"], remaining))


async def _attempt(payload: dict, read_to: float, deadline_monotonic: float,
                   gen, stats: CallStats, cancel_event: asyncio.Event) -> AsyncIterator[dict]:
    headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
    t0 = time.monotonic()
    content_parts: list[str] = []
    tool_acc: dict[int, dict] = {}
    usage: dict = {}
    finish_reason = None
    first_fragment_logged = False

    async with httpx.AsyncClient(timeout=httpx.Timeout(
            connect=min(10.0, max(1.0, deadline_monotonic - t0)), read=read_to,
            write=30.0, pool=10.0)) as client:
        async with client.stream("POST", f"{settings.llm_base_url}/chat/completions",
                                 json=payload, headers=headers) as resp:
            if resp.status_code >= 400:
                await resp.aread()
                resp.raise_for_status()
            async for line in resp.aiter_lines():
                if cancel_event.is_set():
                    raise asyncio.CancelledError
                if time.monotonic() >= deadline_monotonic:
                    raise LLMError("timeout", "Общий срок запроса истёк внутри стрима")
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", 0)
                        slot = tool_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] = fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
                    piece = delta.get("content") or ""
                    if piece:
                        if not first_fragment_logged:
                            stats.first_fragment_ms = int((time.monotonic() - t0) * 1000)
                            first_fragment_logged = True
                        content_parts.append(piece)
                        if stats.ttft_ms is None:
                            stats.ttft_ms = int((time.monotonic() - t0) * 1000)
                        yield {"type": "delta", "text": piece}
                    if choices[0].get("finish_reason"):
                        finish_reason = choices[0]["finish_reason"]
                if chunk.get("usage"):
                    usage = {"input": chunk["usage"].get("prompt_tokens", 0),
                             "output": chunk["usage"].get("completion_tokens", 0),
                             "total": chunk["usage"].get("total_tokens", 0)}

    if usage:
        stats.input_tokens += usage["input"]
        stats.output_tokens += usage["output"]
    calls = [ToolCall(id=slot["id"] or f"call_{i}", name=slot["name"], arguments=slot["arguments"])
             for i, slot in sorted(tool_acc.items())]
    if finish_reason == "tool_calls" and not calls:
        raise LLMError("server", "Модель объявила tool_calls, но аргументы пусты")
    try:
        gen.end(output={"content": "".join(content_parts)[:800],
                        "tool_calls": [{"name": c.name, "arguments": c.arguments[:300]}
                                       for c in calls]},
                usage=usage or {"input": estimate_input_tokens(payload["messages"]),
                                "output": est_tokens("".join(content_parts))},
                metadata={"ttft_ms": stats.first_fragment_ms, "finish_reason": finish_reason})
    except Exception as exc:  # трассировка не ломает запрос
        log.warning("trace generation end failed: %s", exc)
    yield {"type": "final", "content": "".join(content_parts), "calls": calls, "usage": usage}
