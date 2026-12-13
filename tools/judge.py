"""LLM-судья для смысловых фактов (фиксированная модель, подсказка и шкала).

Шкала: pass / partial / fail по каждому факту. Затраты судьи учитываются
отдельно от затрат агента (см. summary оценки). Судья используется только для
тех фактов, которые детерминированная проверка не смогла подтвердить.

Надёжный парсинг: модели с режимом размышлений могут возвращать
<think>…</think> внутри content или обрезаться лимитом токенов — поэтому
срезаем размышления (включая незакрытый <think>) и извлекаем первый
сбалансированный JSON-объект. usage нормализуется к ключам input/output
(как в app/llm.py), иначе сводка оценки показывает нули. Размышления
отключаются флагом шаблона (common.llm_chat): иначе судья тратит весь
max_tokens на reasoning и не доходит до вердиктов.
"""
import json
import os
import re

from common import LLM_MODEL, llm_chat

JUDGE_PROMPT = """Ты — строгий оценщик ответов агента поддержки NimbusDesk.
Дана пара (вопрос пользователя, ответ агента) и список обязательных смысловых фактов.
Для КАЖДОГО факта реши, подтверждается ли он ответом:
- "pass" — ответ явно содержит и не противоречит факту;
- "partial" — ответ частично подтверждает факт или формулирует его иначе, но по смыслу верно;
- "fail" — ответ не содержит факта или противоречит ему.
Учитывай только смысл, а не точную формулировку. Отвечай СТРОГО JSON-объектом:
{"verdicts":[{"fact":"<текст факта>","verdict":"pass|partial|fail","reason":"<кратко>"}]}
Без пояснений вне JSON, без markdown, без размышлений — только JSON."""

_THINK_CLOSED = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)


def _norm_usage(u: dict) -> dict:
    """llama-server отдаёт prompt_tokens/completion_tokens; сводка читает input/output."""
    if not isinstance(u, dict) or not u:
        return {}
    return {"input": int(u.get("prompt_tokens", u.get("input", 0)) or 0),
            "output": int(u.get("completion_tokens", u.get("output", 0)) or 0),
            "total": int(u.get("total_tokens", u.get("total", 0)) or 0)}


def extract_json_object(text: str) -> str:
    """Достаёт первый сбалансированный JSON-объект из ответа модели."""
    text = _THINK_CLOSED.sub(" ", text)
    text = _THINK_OPEN.sub(" ", text)  # незакрытый <think> (обрезка по лимиту)
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text[:4].lower() == "json":
            text = text[4:].strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("JSON-объект не найден в ответе судьи")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
    raise ValueError("Незакрытый JSON-объект в ответе судьи")


async def judge_facts(question: str, answer: str, facts: list[str],
                      max_tokens: int | None = None) -> dict:
    """Возвращает {"verdicts": [...], "usage": {...}} или {"error": ...}.

    max_tokens: по умолчанию JUDGE_MAX_TOKENS (768) — запас на размышления модели
    перед JSON; прежних 200 не хватало, ответ обрезался внутри <think> и
    разбор JSON молча не удавался (все факты падали с via=none).
    """
    if max_tokens is None:
        try:
            max_tokens = int(os.environ.get("JUDGE_MAX_TOKENS", "768"))
        except ValueError:
            max_tokens = 768
    payload = {
        "model": LLM_MODEL,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
        # грамматика JSON на стороне провайдера (llama-server/OpenAI): вердикты
        # не «съезжают» в пояснительный текст
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": json.dumps({
                "question": question, "answer": answer[:4000], "facts": facts},
                ensure_ascii=False)},
        ],
    }
    usage_raw = {}
    r = await llm_chat(payload)
    r.raise_for_status()
    data = r.json()
    usage_raw = data.get("usage", {}) or {}
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    text = (msg.get("content") or "").strip()
    if not text and msg.get("reasoning_content"):
        # часть сборок кладёт весь вывод в reasoning_content при обрезке
        text = msg["reasoning_content"].strip()
    try:
        parsed = json.loads(extract_json_object(text))
    except ValueError as exc:
        return {"error": f"{exc}; tail={text[-160:]!r}",
                "usage": _norm_usage(usage_raw)}
    verdicts = parsed.get("verdicts", []) if isinstance(parsed, dict) else []
    return {"verdicts": verdicts, "usage": _norm_usage(usage_raw)}


def fact_pass(verdict: str) -> bool:
    return verdict in ("pass", "partial")
