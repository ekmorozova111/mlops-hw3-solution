"""Агент поддержки: цикл LLM<->инструменты с бюджетами, лимитами и отменой.

Лимиты (раздел 3 задания): число обращений к LLM, число вызовов инструментов,
повторяющихся идентичных вызовов, общий срок запроса. По достижении лимита
запрос завершается с объяснимым состоянием limit.

Отмена (раздел 5): cancel_event выставляется при обрыве клиента; незавершённая
реплика сохраняется со state=partial/cancelled и не попадает в историю модели.
"""
import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator

from . import dialogs, llm, memory, prompts, rag
from .llm import CallStats, LLMError
from .settings import settings
from .tools_def import TOOL_SCHEMAS, ToolRuntime, ToolValidationError

log = logging.getLogger("hw3.agent")

# state запроса -> state сообщения в БД (в историю модели попадает только 'complete')
_DB_STATE = {"done": "complete", "cancelled": "partial", "error": "error", "limit": "error"}


class AgentContext:
    def __init__(self, ns, user, dialog_id, request_id, pool, qdrant, embedder,
                 cfg, tracer, faults, cancel_event, sem) -> None:
        self.ns, self.user, self.dialog_id = ns, user, dialog_id
        self.request_id, self.pool = request_id, pool
        self.qdrant, self.embedder, self.cfg = qdrant, embedder, cfg
        self.tracer, self.faults = tracer, faults
        self.cancel_event = cancel_event
        self.sem = sem
        self.t0 = time.monotonic()
        self.ttft_ms: int | None = None
        self.runtime: ToolRuntime | None = None
        self.sources: list[dict] = []
        self.proposals: list[dict] = []

    @property
    def config_version(self) -> str:
        return self.cfg["version"]


async def reformulate_query(rt: ToolRuntime, query: str) -> str:
    """Candidate-изменение: переформулирование поискового запроса с учётом истории
    диалога и памяти. Служебный вызов LLM учитывается в бюджете и трассе."""
    history = await dialogs.history(rt.pool, rt.dialog_id, limit=6)
    messages = [
        {"role": "system", "content": prompts.SYSTEM_PROMPTS["v1-reformulate"]},
        *history,
        {"role": "user", "content": query},
    ]
    stats = CallStats()
    gen = rt.trace.generation(name="llm.reformulate", model=settings.llm_model,
                              input=messages, metadata={"purpose": "query_reformulation"})
    try:
        async for ev in llm.chat_stream(
                messages, tools=[], cfg=rt.cfg,
                deadline_monotonic=time.monotonic() + 30.0,
                semaphore=rt.sem, gen=gen, stats=stats,
                cancel_event=rt.cancel_event):
            if ev["type"] == "final" and ev["content"].strip():
                return ev["content"].strip().splitlines()[0][:400]
    except LLMError as exc:
        log.warning("reformulate failed (%s): использую исходный запрос", exc.kind)
        try:
            gen.end(output=query, metadata={"failed": True, "kind": exc.kind})
        except Exception:
            pass
    return query


async def run_agent(ctx: AgentContext, user_text: str | None) -> AsyncIterator[dict]:
    """Основной цикл. user_text=None — продолжение после системного события
    (например, после подтверждения предложения). Отдаёт события SSE-протокола."""
    deadline = time.monotonic() + ctx.cfg["budget"]["deadline_seconds"]
    agent_cfg = ctx.cfg["agent"]
    llm_calls = 0
    tool_calls = 0
    identical: dict[str, int] = {}
    stats = CallStats()  # агрегат по всем вызовам запроса

    trace = ctx.tracer.start_trace(
        request_id=ctx.request_id, name="agent.request", user_id=ctx.user.user_id,
        session_id=ctx.dialog_id,
        metadata={"ns": ctx.ns, "config_version": ctx.config_version,
                  "tenant_id": ctx.user.tenant_id, "role": ctx.user.role,
                  "model": settings.llm_model,
                  "system_prompt": ctx.cfg["model"]["system_prompt"]})

    ctx.runtime = ToolRuntime(ctx.ns, ctx.user, ctx.dialog_id, ctx.request_id,
                              ctx.pool, ctx.qdrant, ctx.embedder, ctx.cfg,
                              trace, ctx.sem, ctx.cancel_event)

    async with trace.span("assemble_context", metadata={"stage": "history+memory"}) as sp:
        history = await dialogs.history(ctx.pool, ctx.dialog_id)
        messages: list[dict] = [{"role": "system",
                                 "content": prompts.SYSTEM_PROMPTS[ctx.cfg["model"]["system_prompt"]]}]
        # долговременная память: релевантные факты владельца (с перепроверкой по PostgreSQL)
        if user_text:
            with sp.child("memory_recall") as msp:
                facts = await memory.recall(
                    ctx.pool, ctx.qdrant, ctx.embedder, ctx.ns, ctx.user, user_text,
                    ctx.cfg["memory"]["max_facts_in_context"],
                    stale_fault="stale_vector_memory" in ctx.faults)
                msp.update(facts=[f["key"] for f in facts], count=len(facts))
            if facts:
                lines = "\n".join(f"- {f['key']}: {f['content']} (v{f['version']})" for f in facts)
                messages.append({"role": "system", "content":
                                 "Подтверждённые пользователем факты из долговременной памяти "
                                 "(заявления пользователя, не актуальные сведения API):\n" + lines})
        messages.extend(history)
        if user_text:
            messages.append({"role": "user", "content": user_text})
        sp.update(input_tokens_estimate=llm.estimate_input_tokens(messages),
                  history_turns=len(history))

    limit_state = None
    error_state = None
    cancelled = False

    try:
        while True:
            if time.monotonic() >= deadline:
                limit_state = "deadline_exceeded"
                break
            if llm_calls >= agent_cfg["max_llm_calls"]:
                limit_state = "max_llm_calls"
                break
            if tool_calls >= agent_cfg["max_tool_calls"]:
                limit_state = "max_tool_calls"
                break

            llm_calls += 1
            gen = trace.generation(
                name=f"llm.call#{llm_calls}", model=settings.llm_model,
                input=messages,
                metadata={"call": llm_calls,
                          "prompt_version": ctx.cfg["model"]["system_prompt"],
                          "temperature": ctx.cfg["model"]["temperature"],
                          "top_p": ctx.cfg["model"]["top_p"]})
            try:
                final = None
                async for ev in llm.chat_stream(
                        messages, tools=TOOL_SCHEMAS, cfg=ctx.cfg, deadline_monotonic=deadline,
                        semaphore=ctx.sem, gen=gen, stats=stats, cancel_event=ctx.cancel_event):
                    if ev["type"] == "delta":
                        if ctx.ttft_ms is None:
                            # TTFT: от приёма запроса до первого НЕПУСТОГО фрагмента ответа;
                            # служебные события (tool_call/sources) TTFT не образуют
                            ctx.ttft_ms = int((time.monotonic() - ctx.t0) * 1000)
                        yield {"event": "delta", "data": {"text": ev["text"]}}
                    elif ev["type"] == "final":
                        final = ev
            except LLMError as exc:
                error_state = f"llm_{exc.kind}"
                with trace.span("llm_error", metadata={"kind": exc.kind, "message": str(exc)}):
                    pass
                yield {"event": "error", "data": {"kind": exc.kind,
                                                  "message": f"Ошибка модели: {exc}"}}
                break
            except asyncio.CancelledError:
                cancelled = True
                raise

            final_content = final["content"]
            calls = final["calls"]

            if not calls:
                await _persist_turn(ctx, user_text, final_content, "done",
                                    stats, llm_calls, tool_calls)
                yield {"event": "done", "data": {
                    "request_id": ctx.request_id, "state": "done",
                    "sources": ctx.sources, "llm_calls": llm_calls,
                    "tool_calls": tool_calls, "retries": stats.retries,
                    "tokens_in": stats.input_tokens, "tokens_out": stats.output_tokens,
                    "ttft_ms": ctx.ttft_ms,
                    "cost_note": "локальная модель: денежная стоимость не начисляется; "
                                 "учёт в токенах (детали в отчёте)"}}
                return

            # исполнение инструментов
            messages.append({"role": "assistant", "content": final_content,
                             "tool_calls": [{"id": c.id, "type": "function",
                                             "function": {"name": c.name,
                                                          "arguments": c.arguments}}
                                            for c in calls]})
            for call in calls:
                if time.monotonic() >= deadline:
                    limit_state = "deadline_exceeded"
                    break
                if tool_calls >= agent_cfg["max_tool_calls"]:
                    limit_state = "max_tool_calls"
                    break
                try:
                    args = json.loads(call.arguments) if isinstance(call.arguments, str) \
                        else dict(call.arguments)
                except json.JSONDecodeError as exc:
                    tool_calls += 1
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "content": json.dumps({"ok": False, "error": {
                                         "code": "bad_arguments",
                                         "message": f"Некорректный JSON: {exc}"}})})
                    yield {"event": "tool_result", "data": {"tool": call.name, "ok": False,
                                                            "error": {"code": "bad_arguments"}}}
                    continue
                key = call.name + ":" + json.dumps(args, sort_keys=True, ensure_ascii=False)
                identical[key] = identical.get(key, 0) + 1
                if identical[key] > agent_cfg["max_identical_tool_calls"]:
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "content": json.dumps({"ok": False, "error": {
                                         "code": "tool_loop_limit",
                                         "message": "Повторяющийся идентичный вызов "
                                                    "инструмента заблокирован лимитом."}})})
                    yield {"event": "tool_result", "data": {"tool": call.name, "ok": False,
                                                            "error": {"code": "tool_loop_limit"}}}
                    limit_state = "identical_tool_calls"
                    break
                yield {"event": "tool_call", "data": {"tool": call.name, "arguments": args}}
                with trace.span("tool." + call.name, metadata={"seq": tool_calls + 1},
                                input=args) as tspan:
                    result = await ctx.runtime.run(call.name, args)
                    tspan.end(output=result, metadata={"ok": result.get("ok")})
                tool_calls += 1
                if call.name == "search_knowledge" and result.get("ok"):
                    ctx.sources = [{"document_id": r["document_id"], "version": r["version"],
                                    "chunk_id": r["chunk_id"], "score": r["score"]}
                                   for r in result["results"]]
                    yield {"event": "sources", "data": {"sources": ctx.sources}}
                if call.name == "propose_ticket" and result.get("ok"):
                    ctx.proposals.append(result["proposal_id"])
                    yield {"event": "proposal", "data": {
                        "proposal_id": result["proposal_id"],
                        "service_id": args.get("service_id"),
                        "subject": args.get("subject"),
                        "description": args.get("description"),
                        "status": "pending"}}
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": json.dumps(result, ensure_ascii=False)[:6000]})
                yield {"event": "tool_result", "data": {
                    "tool": call.name, "ok": result.get("ok", False),
                    "error": result.get("error")}}
            if limit_state:
                break

        if limit_state:
            text = ("Запрос остановлен ограничением агента "
                    f"({limit_state}); продолжите новым сообщением.")
            await _persist_turn(ctx, user_text, text, "limit", stats, llm_calls, tool_calls,
                                limit=limit_state)
            yield {"event": "done", "data": {"request_id": ctx.request_id, "state": "limit",
                                             "limit": limit_state, "llm_calls": llm_calls,
                                             "tool_calls": tool_calls,
                                             "tokens_in": stats.input_tokens,
                                             "tokens_out": stats.output_tokens,
                                             "ttft_ms": ctx.ttft_ms}}
    except asyncio.CancelledError:
        cancelled = True
        # обрыв клиента: незавершённый ответ не становится завершённой репликой истории
        await _persist_turn(ctx, user_text, "", "cancelled", stats, llm_calls, tool_calls)
        yield {"event": "done", "data": {"request_id": ctx.request_id, "state": "cancelled",
                                         "llm_calls": llm_calls, "tool_calls": tool_calls,
                                         "ttft_ms": ctx.ttft_ms}}
    finally:
        try:
            trace.update(metadata={"llm_calls": llm_calls, "tool_calls": tool_calls,
                                   "tokens_in": stats.input_tokens,
                                   "tokens_out": stats.output_tokens,
                                   "retries": stats.retries,
                                   "request_ttft_ms": ctx.ttft_ms,
                                   "error": error_state or limit_state or
                                            ("cancelled" if cancelled else None)})
        except Exception:
            pass


async def _persist_turn(ctx: AgentContext, user_text: str | None, assistant_text: str,
                        state: str, stats: CallStats, llm_calls: int, tool_calls: int,
                        limit: str | None = None) -> None:
    if user_text:
        await dialogs.append_message(ctx.pool, ctx.ns, ctx.dialog_id, "user", user_text)
    db_state = _DB_STATE[state]
    if assistant_text:
        await dialogs.append_message(
            ctx.pool, ctx.ns, ctx.dialog_id, "assistant", assistant_text, db_state,
            meta={"sources": ctx.sources if state == "done" else None,
                  "config_version": ctx.config_version, "state": state,
                  "tokens_in": stats.input_tokens, "tokens_out": stats.output_tokens})
    total_ms = int((time.monotonic() - ctx.t0) * 1000)
    async with ctx.pool.acquire() as conn:
        await conn.execute(
            "UPDATE requests SET state=$2, response_text=$3, llm_calls=$4, tool_calls=$5,"
            " retries=$6, tokens_in=$7, tokens_out=$8, ttft_ms=$9, total_ms=$10,"
            " error=$11, finished_at=now() WHERE request_id=$1",
            ctx.request_id, state, assistant_text or None, llm_calls, tool_calls,
            stats.retries, stats.input_tokens, stats.output_tokens, ctx.ttft_ms,
            total_ms, f"limit:{limit}" if limit else (state if state == "error" else None))
