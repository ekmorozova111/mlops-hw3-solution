"""make health: приложение и обязательные зависимости; LLM показывается отдельно.

Коды выхода: 0 — всё в порядке; 1 — приложение/зависимости не в порядке;
2 — приложение в порядке, но LLM недоступен.
"""
import asyncio
import sys

import httpx

from common import APP_URL, DOMAIN_URL, LLM_API_KEY, LLM_BASE_URL, llm_probe


async def main() -> int:
    core_ok, llm_ok = True, True

    async with httpx.AsyncClient(timeout=10) as client:
        try:
            r = await client.get(APP_URL + "/healthz")
            r.raise_for_status()
            comps = r.json()["components"]
            for k, v in comps.items():
                print(f"app/{k}: {v}")
            core_ok = comps.get("postgres") == "ok" and comps.get("qdrant") == "ok" \
                and comps.get("domain") == "ok"
        except Exception as exc:
            core_ok = False
            print(f"app: НЕДОСТУПНО ({exc})")

        try:
            r = await client.get(DOMAIN_URL + "/healthz")
            r.raise_for_status()
            print(f"domain: {r.json()['status']}")
        except Exception as exc:
            core_ok = False
            print(f"domain: НЕДОСТУПНО ({exc})")

        # доступность LLM — отдельно, это внешний компонент
        try:
            headers = {"Authorization": f"Bearer {LLM_API_KEY}"} if LLM_API_KEY else {}
            r = await client.get(LLM_BASE_URL + "/models", headers=headers)
            r.raise_for_status()
            models = [m.get("id") for m in r.json().get("data", [])]
            print(f"llm/models: OK ({LLM_BASE_URL}) models={models[:3]}")
        except Exception as exc:
            llm_ok = False
            print(f"llm/models: НЕДОСТУПНО ({exc}) — это отдельная проверка, стек может быть здоров")

    # генерация проверяется отдельно: /models может отвечать даже когда каждый
    # /chat/completions падает (сбой GPU, незагруженная модель) — это не то же
    # самое, что «LLM готов к работе»
    gen_ok, gen_msg = await llm_probe()
    print(f"llm/generate: {'OK — ' + gen_msg if gen_ok else 'НЕ ОТВЕЧАЕТ: ' + gen_msg}")
    llm_ok = llm_ok and gen_ok

    if not core_ok:
        return 1
    return 0 if llm_ok else 2


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
