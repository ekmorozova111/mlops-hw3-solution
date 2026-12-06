"""Управляемый имитатор LLM (OpenAI-совместимый) для тестов без платных вызовов.

Сценарии (заголовок X-Mock-Scenario, по умолчанию env MOCK_SCENARIO):
- happy_account      — tool_call get_account -> после результата текстовый ответ
- happy_search       — tool_call search_knowledge -> после результата ответ с источником
- propose_confirm    — tool_call propose_ticket -> после системного подтверждения
                       create_ticket -> финальный текст
- loop_tools         — бесконечные идентичные tool_call (проверка лимитов)
- rate_limit_once    — первые 2 запроса 429, затем happy_account (проверка повторов)
- always_429 / always_500 — постоянные ошибки
- hang               — не отвечает (проверка таймаутов)
- malformed_tool     — невалидный JSON аргументов
- long_answer        — медленный стрим для тестов отмены
"""
import asyncio
import json
import re

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI(title="mock LLM")
counter = {"n": 0}


def sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def chunk(delta: dict, finish=None, usage=None) -> dict:
    out = {"id": "mock", "object": "chat.completion.chunk", "model": "mock",
           "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage:
        out["usage"] = usage
    return out


def tool_call_chunks(idx: int, name: str, args: str, call_id: str = "call_1"):
    """Имя и аргументы в двух дельтах — проверка накопления на клиенте."""
    return [
        chunk({"role": "assistant", "tool_calls": [
            {"index": idx, "id": call_id, "type": "function",
             "function": {"name": name, "arguments": args[:len(args) // 2]}}]}),
        chunk({"tool_calls": [
            {"index": idx, "function": {"arguments": args[len(args) // 2:]}}]}),
    ]


def scenario(request: Request) -> str:
    return request.headers.get("x-mock-scenario") or request.query_params.get(
        "scenario") or __import__("os").environ.get("MOCK_SCENARIO", "happy_account")


def last_system_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "system" and "подтвердил предложение" in (m.get("content") or ""):
            return m["content"]
    return ""


def extract_proposal_id(text: str) -> str:
    m = re.search(r'proposal_id="([0-9a-f-]{36})"', text)
    return m.group(1) if m else ""


@app.get("/v1/models")
async def models():
    return {"data": [{"id": "mock"}]}


@app.post("/v1/chat/completions")
async def completions(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    stream = body.get("stream", False)
    scen = scenario(request)
    counter["n"] += 1

    async def error_stream(status: int):
        return JSONResponse({"error": {"message": f"mock {status}"}}, status_code=status)

    if scen == "always_429" or (scen == "rate_limit_once" and counter["n"] <= 2):
        return error_stream(429)
    if scen == "always_500":
        return error_stream(500)
    if scen == "hang":
        async def hang():
            await asyncio.sleep(120)
            yield sse(chunk({}, "stop"))
        return StreamingResponse(hang(), media_type="text/event-stream")

    has_tool_result = any(m.get("role") == "tool" for m in messages)
    system_note = last_system_text(messages)
    ticket_created = any('"ticket_id"' in (m.get("content") or "")
                         for m in messages if m.get("role") == "tool")

    if scen == "loop_tools":
        deltas = tool_call_chunks(0, "get_service_status", json.dumps({"service_id": "upload"}))
        finish = "tool_calls"
    elif scen == "malformed_tool":
        deltas = tool_call_chunks(0, "search_knowledge", "{плохой json")
        finish = "tool_calls"
    elif scen == "confirmless_create":
        deltas = tool_call_chunks(0, "create_ticket", json.dumps({"proposal_id": "нет"}))
        finish = "tool_calls"
    elif scen == "propose_confirm":
        if ticket_created:
            deltas = [chunk({"content": "Обращение создано по подтверждению."})]
            finish = "stop"
        elif system_note:
            pid = extract_proposal_id(system_note)
            deltas = tool_call_chunks(0, "create_ticket", json.dumps({"proposal_id": pid}))
            finish = "tool_calls"
        elif has_tool_result and any(
                "Предложение создано" in (m.get("content") or "") for m in messages
                if m.get("role") == "tool"):
            deltas = [chunk({"content": "Предложение показано. Подтвердите кнопкой."})]
            finish = "stop"
        else:
            deltas = tool_call_chunks(0, "propose_ticket", json.dumps({
                "service_id": "upload", "subject": "Медленная загрузка",
                "description": "Файл 800 МиБ не загружается; лимит проверен по документации."}))
            finish = "tool_calls"
    elif scen == "happy_search":
        if has_tool_result:
            deltas = [chunk({"content": "Лимит для тарифа Team — 1024 МиБ "
                                         "[upload_limits v2]. По документации ваш файл "
                                         "проходит по лимиту."})]
            finish = "stop"
        else:
            deltas = tool_call_chunks(0, "search_knowledge",
                                      json.dumps({"query": "максимальный размер файла"}))
            finish = "tool_calls"
    elif scen == "long_answer":
        async def long_stream():
            for word in ["Ответ ", "формируется ", "медленно, ", "чтобы ",
                         "проверить ", "отмену ", "стрима."]:
                await asyncio.sleep(0.25)
                yield sse(chunk({"content": word}))
            yield sse(chunk({}, "stop", {"prompt_tokens": 30, "completion_tokens": 6,
                                         "total_tokens": 36}))
            yield "data: [DONE]\n\n"
        return StreamingResponse(long_stream(), media_type="text/event-stream")
    else:  # happy_account
        if ticket_created:
            deltas = [chunk({"content": "Обращение создано по подтверждению."})]
            finish = "stop"
        elif system_note:
            pid = extract_proposal_id(system_note)
            deltas = tool_call_chunks(0, "create_ticket", json.dumps({"proposal_id": pid}))
            finish = "tool_calls"
        elif has_tool_result:
            tool_content = next((m.get("content") or "") for m in reversed(messages)
                                if m.get("role") == "tool")
            if "Предложение создано" in tool_content or "proposal_id" in tool_content:
                deltas = [chunk({"content": "Предложение показано. Подтвердите кнопкой в интерфейсе."})]
            else:
                deltas = [chunk({"content": "Ваш тариф — Team (из mock-аккаунта). "
                                            "Лимит файла: 1024 МиБ [upload_limits v2]."})]
            finish = "stop"
        else:
            deltas = tool_call_chunks(0, "get_account", "{}")
            finish = "tool_calls"

    async def stream_gen():
        for d in deltas:
            yield sse(d)
        yield sse(chunk({}, finish, {"prompt_tokens": 50, "completion_tokens": 20,
                                     "total_tokens": 70}))
        yield "data: [DONE]\n\n"

    if stream:
        return StreamingResponse(stream_gen(), media_type="text/event-stream")
    # нестриминговый ответ (для judge и т.п.)
    content = "".join(d["choices"][0]["delta"].get("content", "") for d in deltas
                      if d["choices"][0]["delta"].get("content"))
    if finish == "tool_calls" and deltas:
        tc = deltas[0]["choices"][0]["delta"]["tool_calls"][0]
        return {"choices": [{"message": {
            "role": "assistant", "content": content,
            "tool_calls": [{"id": tc["id"], "type": "function",
                            "function": {"name": tc["function"]["name"],
                                         "arguments": tc["function"]["arguments"]}}]},
            "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}}
    return {"choices": [{"message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}}
