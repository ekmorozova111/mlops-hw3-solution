"""make seed: загрузка выданных данных. Повторный запуск не создаёт дубликаты
и не уничтожает новые обращения (ns создаётся, но не сбрасывается).

- проверка целостности данных (tools/validate_data.py);
- namespace 'main' HTTP-сервиса (идемпотентное создание);
- индексация корпуса знаний (детерминированные id точек — без дубликатов).
"""
import asyncio
import subprocess
import sys
from pathlib import Path

import httpx

from common import APP_URL, DOMAIN_URL, ROOT


async def main() -> None:
    # 1) целостность выданных данных
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "validate_data.py")],
                       capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr.strip())
        sys.exit(1)

    # 2) namespace main в HTTP-сервисе предметной области (без сброса!)
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(DOMAIN_URL + "/admin/ensure", json={"ns": "main"})
        resp.raise_for_status()
        info = resp.json()
        print(f"domain: ns=main created={info['created']}")

        # 3) индексация базы знаний (повтор — без дубликатов)
        resp = await client.post(APP_URL + "/admin/index", json={"ns": "main"})
        resp.raise_for_status()
        idx = resp.json()
        print(f"rag: corpus_version={idx['corpus_version']} indexed_now={idx['indexed']} "
              f"points={idx['points']}")
    print("seed: OK")


if __name__ == "__main__":
    asyncio.run(main())
