"""Нагрузочный прогон: уровни параллелизма 1/4/8, 30 запросов на уровень
после отдельного прогрева, фиксированная смесь запросов.

Измеряется: TTFT (первый непустой фрагмент), полная длительность, успех/ошибка,
токены, пропускная способность. p95 при малой выборке грубая (примечание в отчёте).
"""
import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path

import httpx

from common import APP_URL, ROOT, auth_headers, ensure_namespace, percentile, stream_sse

# фиксированная смесь запросов (одинаковая для всех уровней и конфигураций)
MIX = [
    ("alice", "Можно загрузить файл 800 МиБ на Team?"),
    ("alice", "Есть ли сейчас проблема с загрузкой у нас?"),
    ("anton", "Какая квота хранилища у организации?"),
    ("alice", "Какие инструкции по восстановлению пароля?"),
    ("boris", "Можно загрузить файл 15 ГиБ на Business?"),
    ("alice", "Есть ли проблема со входом в систему?"),
    ("anton", "Какой у нас тариф и сколько места занято?"),
    ("alice", "Что делать, если файл не загружается из-за размера?"),
    ("olga", "Какой лимит файла на Starter?"),
    ("boris", "Есть ли сейчас сбои в поиске?"),
]
NAMES = ["alice", "anton", "olga", "boris"]


async def one_request(client: httpx.AsyncClient, ns: str, dialog: str, user: str,
                      text: str, seq: int) -> dict:
    t0 = time.monotonic()
    try:
        agg = await stream_sse(
            client, "POST", f"{APP_URL}/dialogs/{dialog}/messages",
            headers=auth_headers(user, ns),
            json_body={"content": text, "idempotency_key": f"load-{uuid.uuid4()}"})
        state = agg["done"]["state"] if agg["done"] else "no_done"
        d = agg["done"] or {}
        return {"seq": seq, "user": user, "ok": state == "done", "state": state,
                "ttft_ms": agg["ttft_ms"],
                "total_ms": int((time.monotonic() - t0) * 1000),
                "tokens_in": d.get("tokens_in", 0), "tokens_out": d.get("tokens_out", 0),
                "llm_calls": d.get("llm_calls", 0)}
    except Exception as exc:
        return {"seq": seq, "user": user, "ok": False, "state": "exception",
                "error": str(exc)[:200], "ttft_ms": None,
                "total_ms": int((time.monotonic() - t0) * 1000)}


async def run_level(client: httpx.AsyncClient, ns: str, dialogs: list[tuple[str, str]],
                    concurrency: int, n_requests: int) -> list[dict]:
    results = []
    lock = asyncio.Lock()
    seq_counter = 0

    async def worker():
        nonlocal seq_counter
        while True:
            async with lock:
                if seq_counter >= n_requests:
                    return
                seq = seq_counter
                seq_counter += 1
            user, dialog = dialogs[seq % len(dialogs)]
            _, text = MIX[seq % len(MIX)]
            res = await one_request(client, ns, dialog, user, text, seq)
            results.append(res)
            mark = "✔" if res["ok"] else "✘"
            print(f"  c={concurrency} seq={seq:3d} {mark} ttft={res['ttft_ms']}ms "
                  f"total={res['total_ms']}ms")

    await asyncio.gather(*[worker() for _ in range(concurrency)])
    return results


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baseline")
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--requests", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}"
    ns = f"load-{args.config}-c{args.concurrency}-{run_id[:8]}"
    await ensure_namespace(ns)
    out_dir = ROOT / "artifacts" / "load" / f"{run_id}-{args.config}-c{args.concurrency}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # заранее созданные диалоги участников (фиксированная смесь)
    dialogs: list[tuple[str, str]] = []
    async with httpx.AsyncClient(timeout=60) as client:
        for i, user in enumerate([u for u, _ in MIX]):
            r = await client.post(APP_URL + "/dialogs", json={"title": f"load-{i}"},
                                  headers=auth_headers(user, ns))
            r.raise_for_status()
            dialogs.append((user, r.json()["dialog_id"]))

    async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=10)) as client:
        # прогрев (отдельно помечен, в измерения не входит)
        print(f"Прогрев: {args.warmup} запросов…")
        for seq in range(args.warmup):
            user, dialog = dialogs[seq % len(dialogs)]
            _, text = MIX[seq % len(MIX)]
            await one_request(client, ns, dialog, user, text, -1 - seq)

        print(f"Измерение: {args.requests} запросов при параллелизме {args.concurrency}…")
        t0 = time.monotonic()
        results = await run_level(client, ns, dialogs, args.concurrency, args.requests)
        wall = time.monotonic() - t0

    ok = [r for r in results if r["ok"]]
    ttfts = [r["ttft_ms"] for r in ok if r["ttft_ms"] is not None]
    totals = [r["total_ms"] for r in ok]
    summary = {
        "config": args.config, "concurrency": args.concurrency,
        "requests": len(results), "success": len(ok),
        "errors": len(results) - len(ok),
        "ttft_p50_ms": int(percentile(ttfts, 50)), "ttft_p95_ms": int(percentile(ttfts, 95)),
        "total_p50_ms": int(percentile(totals, 50)), "total_p95_ms": int(percentile(totals, 95)),
        "throughput_rps": round(len(results) / wall, 3),
        "wall_s": round(wall, 1),
        "tokens_in_total": sum(r.get("tokens_in", 0) for r in results),
        "tokens_out_total": sum(r.get("tokens_out", 0) for r in results),
        "note_p95": f"малая выборка (n={len(results)}): p95 неопределённость высока",
    }
    (out_dir / "requests.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results), encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
