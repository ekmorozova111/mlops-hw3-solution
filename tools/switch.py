"""make switch CONFIG=candidate: переключение baseline <-> candidate без потери
диалогов (активная конфигурация в PostgreSQL; без перезапуска). Откат — та же
команда с прежним именем."""
import asyncio
import sys

import httpx

from common import APP_URL


async def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "candidate"
    async with httpx.AsyncClient(timeout=30) as client:
        before = (await client.get(APP_URL + "/admin/config")).json()
        resp = await client.post(APP_URL + "/admin/config-switch", json={"name": name})
        if resp.status_code >= 400:
            print(f"Ошибка переключения: {resp.text[:300]}")
            sys.exit(1)
        after = resp.json()
        print(f"Было: {before['active']} ({before['version']})")
        print(f"Стало: {after['active']} ({after['version']})")
        print("Диалоги, память и обращения сохранены; новые запросы используют "
              "новую конфигурацию. Откат: make switch CONFIG=" + before["active"])


if __name__ == "__main__":
    asyncio.run(main())
