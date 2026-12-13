"""Клиент llama-server (OpenAI-совместимый /v1/chat/completions, стрим + tools).

- Повторы ограничены (429/5xx/таймаут/сеть) с общей длительностью запроса;
- бюджет входа проверяется ДО запроса, выход ограничивается max_tokens;
- TTFT вызова — время до первого содержательного фрагмента (не служебного);
- usage берётся из финального чанка (stream_options.include_usage);
- reasoning-модель: скрытые размышления (reasoning_content) не выдаются
  пользователю, не образуют TTFT и отключаются флагом шаблона
  model.disable_thinking (иначе они съедают бюджет max_tokens: ответ
  оказывается пустым или обрезанным). С выключенным флагом модель всё же
  может начать ответ с текстового <think> — такой токен запрещается
  (logit_bias), а блок <think>…</think> в начале ответа не выдаётся наружу.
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

# необязательные расширения провайдера: при HTTP 400 убираются по одному
_THINKING_KWARG = "chat_template_kwargs"
_LOGIT_BIAS = "logit_bias"
_THINK_OPEN, _THINK_CLOSE = "<think>", "</think>"
_THINK_BIAS_TTL_S = 600.0
_think_bias: dict = {"ts": 0.0, "payload": {}}


class LLMError(Exception):
    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind  # rate_limit | server | timeout | connection | bad_request | truncated


def _auth_headers() -> dict:
    return {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}


def template_kwargs(cfg: dict) -> dict:
    """Параметры jinja-шаблона диалога (расширение llama-server
    chat_template_kwargs -> enable_thinking=false). Для провайдеров без этого
    расширения поле убирается после первого HTTP 400 (см. chat_stream)."""
    if not cfg["model"].get("disable_thinking", False):
        return {}
    return {_THINKING_KWARG: {"enable_thinking": False}}


async def think_bias() -> dict:
    """logit_bias против токена <think> (расширение llama-server: /tokenize).

    С enable_thinking=false модель иногда всё равно начинает ответ с текстового
    <think>; сервер не разбирает его как reasoning, и все max_tokens уходят на
    «размышления» (ответ пуст). Идентификатор токена запрашивается у сервера и
    кэшируется; если расширение недоступно — запрет не применяется."""
    if time.monotonic() - _think_bias["ts"] < _THINK_BIAS_TTL_S:
        return _think_bias["payload"]
    payload: dict = {}
    base = settings.llm_base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.post(base + "/tokenize", json={"content": _THINK_OPEN},
                                  headers=_auth_headers())
        tokens: list = []
        if r.status_code == 200:
            tokens = r.json().get("tokens") or []
        if len(tokens) == 1:  # одиночный специальный токен — запрет точный
            payload = {_LOGIT_BIAS: {str(tokens[0]): -100}}
    except Exception as exc:
        log.warning("logit_bias против <think> недоступен: %s", exc)
    _think_bias.update(ts=time.monotonic(), payload=payload)
    return payload


class ThinkFilter:
    """Не выпускает наружу блок <think>…</think> в НАЧАЛЕ ответа модели.

    feed() возвращает только текст ответа; пока начало не определено (возможен
    разрыв тега между фрагментами) — удерживает несколько символов."""

    def __init__(self) -> None:
        self.state = "maybe"  # maybe -> plain | think -> done
        self.buf = ""

    def feed(self, text: str) -> str:
        self.buf += text
        if self.state == "done":
            out, self.buf = self.buf, ""
            return out
        if self.state == "plain":
            out, self.buf = self.buf, ""
            return out
        if self.state == "maybe":
            stripped = self.buf.lstrip()
            if not stripped or (_THINK_OPEN.startswith(stripped) and len(stripped) < len(_THINK_OPEN)):
                return ""  # только пробелы или возможное начало тега — ждём
            if stripped.startswith(_THINK_OPEN):
                self.state = "think"
                self.buf = self.buf[self.buf.index(_THINK_OPEN) + len(_THINK_OPEN):]
            else:
                self.state = "plain"
                out, self.buf = self.buf, ""
                return out
        idx = self.buf.find(_THINK_CLOSE)
        if idx < 0:
            return ""  # внутри размышлений
        self.state, self.buf = "done", self.buf[idx + len(_THINK_CLOSE):].lstrip()
        out, self.buf = self.buf, ""
        return out

    def flush(self) -> str:
        """Конец стрима: выдать удержанное (пробелы), если это не размышления."""
        out = ""
        if self.state == "maybe":
            self.state = "plain"
            out, self.buf = self.buf, ""
        return out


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
    first_fragment_ms: int | None = None  # первый НЕпустой контент-фрагмент; None для tool-only вызовов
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
                      gen, stats: CallStats, cancel_event: asyncio.Event,
                      mock_scenario: str | None = None) -> AsyncIterator[dict]:
    """Асинхронный генератор событий вызова модели: {"type":"delta",...}, затем
    {"type":"final", content, calls, usage}. Бюджет входа проверяется до запроса.

    mock_scenario — служебный заголовок для имитатора LLM (X-Mock-Scenario);
    реальный провайдер его игнорирует."""
    budget = cfg["budget"]
    timeouts = cfg["timeouts"]
    retries = cfg["retries"]

    est_in = estimate_input_tokens(messages)
    if est_in > budget["max_input_tokens"]:
        raise LLMError("bad_request",
                       f"Бюджет входа превышен: {est_in} > {budget['max_input_tokens']} токенов (до запроса)")

    # в начале chat_stream, до формирования payload:
    system_msgs = [m for m in messages if m.get("role") == "system"]
    other_msgs  = [m for m in messages if m.get("role") != "system"]
    messages = system_msgs + other_msgs

    payload = {
        "model": settings.llm_model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": cfg["model"]["temperature"],
        "top_p": cfg["model"]["top_p"],
        "max_tokens": budget["max_output_tokens"],
    }
    payload.update(template_kwargs(cfg))
    if _THINKING_KWARG in payload:
        payload.update(await think_bias())
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    async with semaphore:
        last_err: LLMError | None = None
        attempt = 0
        while attempt < retries["max_attempts"]:
            attempt += 1
            try:
                async for ev in _attempt(payload, read_timeout(timeouts, deadline_monotonic),
                                         deadline_monotonic, gen, stats, cancel_event,
                                         extra_headers={"X-Mock-Scenario": mock_scenario}
                                         if mock_scenario else None):
                    yield ev
                return  # успешная попытка
            except LLMError as exc:
                if exc.kind != "truncated" or time.monotonic() >= deadline_monotonic:
                    raise
                # вывод ушёл целиком в размышления, пользователь ничего не получил —
                # повтор безопасен (частичный текст не склеивается с новым)
                last_err = exc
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
                elif code == 400 and any(k in payload for k in (_THINKING_KWARG, _LOGIT_BIAS)):
                    # провайдер не знает расширения llama-server — повтор без него
                    dropped = [k for k in (_THINKING_KWARG, _LOGIT_BIAS) if k in payload]
                    for k in dropped:
                        payload.pop(k)
                    log.warning("провайдер отклонил %s (HTTP 400): %s", ", ".join(dropped), text)
                    attempt -= 1
                    continue
                else:
                    raise LLMError("bad_request", f"HTTP {code}: {text}")
            if time.monotonic() >= deadline_monotonic:
                break
            stats.retries += 1
            gen.update(retry=attempt, last_error=str(last_err))
            await asyncio.sleep(retries["backoff_seconds"] * attempt)
        raise last_err or LLMError("server", "Неизвестная ошибка LLM")


def read_timeout(timeouts: dict, deadline_monotonic: float) -> float:
    remaining = deadline_monotonic - time.monotonic()
    return max(1.0, min(timeouts["llm_read_seconds"], remaining))


async def _attempt(payload: dict, read_to: float, deadline_monotonic: float,
                   gen, stats: CallStats, cancel_event: asyncio.Event,
                   extra_headers: dict | None = None) -> AsyncIterator[dict]:
    headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
    if extra_headers:
        headers.update(extra_headers)
    t0 = time.monotonic()
    content_parts: list[str] = []
    tool_acc: dict[int, dict] = {}
    usage: dict = {}
    finish_reason = None
    first_fragment_logged = False
    reasoning_chars = 0  # скрытые размышления: считаются, но не выдаются наружу
    think_filter = ThinkFilter()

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
                    raise asyncio.CancelledError()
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
                    # reasoning_content — внутренние размышления модели: это не ответ
                    # пользователю (не delta, не TTFT), в трассу — только объём
                    reasoning_chars += len(delta.get("reasoning_content") or "")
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
                    piece = think_filter.feed(delta.get("content") or "")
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
    tail = think_filter.flush()
    if tail:
        content_parts.append(tail)
    calls = [ToolCall(id=slot["id"] or f"call_{i}", name=slot["name"], arguments=slot["arguments"])
             for i, slot in sorted(tool_acc.items())]
    if finish_reason == "tool_calls" and not calls:
        raise LLMError("server", "Модель объявила tool_calls, но аргументы пусты")
    content = "".join(content_parts)
    truncated = finish_reason == "length" and bool(content.strip())
    try:
        gen.end(output={"content": content[:800],
                        "tool_calls": [{"name": c.name, "arguments": c.arguments[:300]}
                                       for c in calls]},
                usage=usage or {"input": estimate_input_tokens(payload["messages"]),
                                "output": est_tokens(content)},
                metadata={"ttft_ms": stats.first_fragment_ms, "finish_reason": finish_reason,
                          "reasoning_chars": reasoning_chars
                          + (len(think_filter.buf) if think_filter.state == "think" else 0),
                          "truncated": truncated})
    except Exception as exc:  # трассировка не ломает запрос
        log.warning("trace generation end failed: %s", exc)
    if not content.strip() and not calls:
        # весь бюджет вывода ушёл на размышления — пустой ответ не выдаётся как готовый
        raise LLMError("truncated",
                       f"Ответ модели пуст (finish_reason={finish_reason}, бюджет вывода "
                       f"{payload['max_tokens']} токенов, размышления: {reasoning_chars} симв.)")
    yield {"type": "final", "content": content, "calls": calls, "usage": usage,
           "truncated": truncated}
