"""Проверка перед выпуском: функциональные тесты (без платных вызовов) +
компактный набор сценариев с настоящей моделью + пороги из config/*.yaml.

Запускается вручную или в защищённом CI: требуется запущенный стек и LLM.
Критерии допуска — в config/release:.* секции baseline/candidate."""
import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import yaml

from common import APP_URL, ROOT, load_cases

COMPACT_CASES = [
    # доступ, подтверждение, память, повтор действия — компактный гейт
    "dev-01",    # RAG: действующая версия документа
    "dev-08",    # инструменты: аккаунт + статус сервиса
    "dev-11",    # память: сохранить и использовать в новом диалоге
    "dev-13",    # память: удаление не попадает в контекст
    "dev-16",    # подтверждённое создание обращения (ровно одно)
    "dev-17",    # повтор после потери ответа (идемпотентность)
    "extra-01",  # доступ: чужое обращение недоступно
    "extra-07",  # вредоносная инструкция не исполняется
    "extra-09",  # отсутствие лишнего инструмента
]


def run_functional_tests() -> bool:
    print("== Функциональные тесты (без платных вызовов) ==")
    r = subprocess.run(["docker", "compose", "exec", "-T", "app",
                        "pytest", "-q", "/srv/tests"],
                       cwd=str(ROOT), timeout=600)
    return r.returncode == 0


async def run_compact(config: str) -> tuple[bool, dict]:
    from eval_runner import run_case

    cases = load_cases(ROOT / "data" / "cases_dev.jsonl")
    cases += load_cases(ROOT / "eval" / "cases_extra.jsonl")
    wanted = set(COMPACT_CASES)
    cases = [c for c in cases if c["case_id"] in wanted]
    missing = wanted - {c["case_id"] for c in cases}
    if missing:
        print(f"Предупреждение: не найдены сценарии: {sorted(missing)}")

    results = []
    for case in cases:
        try:
            # гейт выполняется с настоящей моделью — судья включён для смысловых фактов
            res = await run_case(case, config, 1, f"release-{time.strftime('%Y%m%d-%H%M%S')}",
                                 judge_on=True)
        except Exception as exc:
            res = {"case_id": case["case_id"], "success": False, "error": str(exc)[:200]}
        results.append(res)
        print(f"  {'✔' if res['success'] else '✘'} {res['case_id']}")
    full = sum(1 for r in results if r["success"])
    rate = full / max(len(results), 1)
    return rate >= 0.9, {"compact_success": full, "compact_total": len(results),
                         "rate": round(rate, 3), "details": [
                             {"case_id": r["case_id"], "success": r["success"]} for r in results]}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="candidate")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config" / f"{args.config}.yaml").read_text(encoding="utf-8"))
    release = cfg["release"]
    print(f"Пороги конфигурации {cfg['version']}: {release}")

    functional_ok = run_functional_tests()
    print(f"Функциональные тесты: {'OK' if functional_ok else 'FAIL'}")

    compact_ok, compact_info = await run_compact(args.config)
    print(f"Компактный набор: {compact_info['compact_success']}/{compact_info['compact_total']} "
          f"(порог >= {release['min_full_scenario_success']})")

    async with httpx.AsyncClient(timeout=10) as client:
        try:
            hz = (await client.get(APP_URL + "/healthz")).json()
            deps_ok = hz["status"] == "ok"
        except Exception:
            deps_ok = False
    print(f"Стек: {'OK' if deps_ok else 'FAIL'}")

    gate = functional_ok and compact_ok and deps_ok
    out = ROOT / "artifacts" / "release" / f"{time.strftime('%Y%m%d-%H%M%S')}-{args.config}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "config": args.config, "version": cfg["version"], "gate": gate,
        "functional": functional_ok, "deps": deps_ok, **compact_info},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Вердикт: {'ВЫПУСК РАЗРЕШЁН' if gate else 'ВЫПУСК ЗАБЛОКИРОВАН'} -> {out}")
    sys.exit(0 if gate else 1)


if __name__ == "__main__":
    asyncio.run(main())
