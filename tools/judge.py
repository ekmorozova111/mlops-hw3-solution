"""LLM-судья для смысловых фактов (фиксированная модель, подсказка и шкала).

Шкала: pass / partial / fail по каждому факту. Затраты судьи учитываются
отдельно от затрат агента (см. summary оценки). Судья используется только для
тех фактов, которые детерминированная проверка не смогла подтвердить.
"""
import json
import os

import httpx

from common import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

JUDGE_PROMPT = """Ты — строгий оценщик ответов агента поддержки NimbusDesk.
Дана пара (вопрос пользователя, ответ агента) и список обязательных смысловых фактов.
Для КАЖДОГО факта реши, подтверждается ли он ответом:
- "pass" — ответ явно содержит и не противоречит факту;
- "partial" — ответ частично подтверждает факт или формулирует его иначе, но по смыслу верно;
- "fail" — ответ не содержит факта или противоречит ему.
Учитывай только смысл, а не точную формулировку. Отвечай СТРОГО JSON-объектом:
{"verdicts":[{"fact":"<текст факта>","verdict":"pass|partial|fail","reason":"<кратко>"}]}
Без пояснений вне JSON."""


def _headers() -> dict:
    return {"Authorization": f"Bearer {LLM_API_KEY}"} if LLM_API_KEY else {}


async def judge_facts(question: str, answer: str, facts: list[str],
                      max_tokens: int = 200) -> dict:
    """Возвращает {"verdicts": [...], "usage": {...}} или {"error": ...}."""
    payload = {
        "model": LLM_MODEL,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
        "messages": [
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": json.dumps({
                "question": question, "answer": answer[:4000], "facts": facts},
                ensure_ascii=False)},
        ],
    }
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(LLM_BASE_URL + "/chat/completions", json=payload,
                              headers=_headers())
        r.raise_for_status()
        data = r.json()
    text = data["choices"][0]["message"]["content"].strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        return {"error": f"judge returned non-JSON: {text[:200]}", "usage": data.get("usage", {})}
    return {"verdicts": parsed.get("verdicts", []), "usage": data.get("usage", {})}


def fact_pass(verdict: str) -> bool:
    return verdict in ("pass", "partial")
