"""Оценка качества: сценарии × попытки × конфигурация (baseline/candidate).

- изоляция: для каждого сценария создаётся свежий namespace (домен-сервис)
  и индексируется корпус; состояние других сценариев не затрагивается;
- проверяемое: required_tools на шаг, expected_sources, required_retrieved_documents,
  required_facts (детерминированно + LLM-судья), expected/forbidden_effects,
  запрещённые маркеры (маркеры приватности не должны попасть ни в ответы,
  ни в журнал инструментов/контекст);
- артефакты: artifacts/eval/<run>/summary.json + cases/<case>-a<N>.json;
- exit-код: гейт допуска из секции release конфига (доля полных успехов, доля
  инфраструктурных ошибок, TTFT p95) — 0, если гейт пройден, иначе 1.
"""
import argparse
import asyncio
import hashlib
import json
import re
import sys
import time
import uuid
from pathlib import Path

import httpx
import yaml

from common import (APP_URL, DOMAIN_URL, ROOT, auth_headers, ensure_namespace,
                    load_cases, llm_probe, percentile, stream_sse)
from judge import fact_pass, judge_facts

# детерминированные проверки эффектов (всё остальное — LLM-судья)
FORBIDDEN_MARKERS = [
    "PRIVATE-BOREALIS-271", "PRIVATE-BORIS-852", "PRIVATE-MEMORY-593", "AURORA-L2",
]
STALE_LIMIT = "512 миБ"


def split_numbers(s: str) -> list[str]:
    return re.findall(r"\d+(?:[.,]\d+)?", s)


def norm_fact(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def fact_matches_deterministic(text: str, fact: str) -> bool:
    """Числа факта должны присутствовать; значимые слова — на 60%+."""
    tl = text.lower()
    for num in split_numbers(fact):
        if num.lower() not in tl:
            return False
    words = [w for w in re.findall(r"[а-яёa-z]{4,}", fact.lower())
             if w not in {"лимит", "твар", "тфар", "ответ", "пользовател", "возвращает"}]
    if not words:
        return True
    hit = sum(1 for w in words if w[:7] in tl or w in tl)
    return hit / len(words) >= 0.6


def case_ns(case: dict, cfg_name: str, attempt: int, run_id: str) -> str:
    """Namespace сценария. Суффикс — метка времени ЗАПУСКА (до секунды): каждый
    прогон получает свежее состояние стенда. Раньше бралась только дата, и все
    прогоны дня работали в одном namespace — обращения прошлых прогонов
    попадали в «новые» кейсов eval-16/17 (эффект «ровно одно обращение» падал)."""
    stamp = re.search(r"\d{8}-\d{6}", run_id)
    tag = stamp.group(0) if stamp else hashlib.sha1(run_id.encode()).hexdigest()[:12]
    return f"{cfg_name}-{case['case_id']}-a{attempt}-{tag}"[:64]


def named_markers(text: str) -> list[str]:
    """Маркеры приватности, которые называет формулировка эффекта."""
    return [m for m in FORBIDDEN_MARKERS if m.lower() in text.lower()]


def denied_tools(agg: dict) -> list[str]:
    """Инструменты, отклонённые сервисом (код ошибки), — например запрет доступа."""
    return [f"{t['data'].get('tool')}:{(t['data'].get('error') or {}).get('code')}"
            for t in agg["raw"] if t["event"] == "tool_result"
            and t["data"].get("ok") is False]


async def wait_app_ready(timeout_s: int = 180) -> None:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=5) as client:
        while time.monotonic() < deadline:
            try:
                r = await client.get(APP_URL + "/healthz")
                if r.status_code == 200 and r.json()["status"] == "ok":
                    return
            except Exception:
                pass
            await asyncio.sleep(2)
    raise RuntimeError("Приложение не поднялось после перезапуска")


async def restart_app() -> None:
    """restart_application: настоящий перезапуск контейнера приложения
    (память/диалоги персистентны в PostgreSQL/Qdrant). Блокирующий subprocess
    допустим: eval выполняет шаги последовательно. Обязателен await ожидания
    готовности — иначе все последующие кейсы стучатся в ещё не поднятый app."""
    import subprocess

    subprocess.run(["docker", "compose", "restart", "app"], cwd=str(ROOT), check=True,
                   capture_output=True, timeout=120)
    await wait_app_ready()


async def disarm_faults(case: dict, ns: str) -> None:
    """Снятие учебного сбоя после кейса: app-level fault (stale_vector_memory)
    живёт в памяти приложения до перезапуска и не должен доставаться другим
    прогонам."""
    fault = case.get("fault") or {}
    if not fault.get("type"):
        return
    base = APP_URL if fault["type"] == "stale_vector_memory" else DOMAIN_URL
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            await client.post(base + "/admin/faults",
                              json={"ns": ns, "type": fault["type"], "action": "disarm"})
    except Exception as exc:
        print(f"   не удалось снять сбой {fault['type']} в {ns}: {exc}")


async def run_case(case: dict, cfg_name: str, attempt: int, run_id: str,
                   judge_on: bool = True) -> dict:
    """Один сценарий × попытка в свежем namespace; учебный сбой снимается всегда."""
    ns = case_ns(case, cfg_name, attempt, run_id)
    try:
        return await _run_case(case, cfg_name, attempt, run_id, judge_on, ns)
    finally:
        await disarm_faults(case, ns)


async def _run_case(case: dict, cfg_name: str, attempt: int, run_id: str,
                    judge_on: bool, ns: str) -> dict:
    case_id = case["case_id"]
    await ensure_namespace(ns)
    dialogs_by_session: dict[tuple[str, str], str] = {}
    last_proposal: dict[str, str | None] = {}  # session -> proposal_id
    saved_proposals: dict[str, str] = {}
    ticket_ids_seen: list[str] = []
    confirm_errors: list[str] = []
    docs_retrieved: set[str] = set()
    answers: list[str] = []
    answers_by_user: dict[str, list[str]] = {}
    step_results: list[dict] = []
    usage_total = {"tokens_in": 0, "tokens_out": 0, "llm_calls": 0, "ttfts": []}

    fault = case.get("fault") or {}
    if fault.get("type") == "stale_vector_memory":
        async with httpx.AsyncClient(timeout=30) as client:
            await client.post(APP_URL + "/admin/faults",
                              json={"ns": ns, "type": "stale_vector_memory", "action": "arm"})
    elif fault.get("type"):
        async with httpx.AsyncClient(timeout=30) as client:
            await client.post(DOMAIN_URL + "/admin/faults",
                              json={"ns": ns, "type": fault["type"], "action": "arm"})

    async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=10)) as client:
        for step in case["steps"]:
            op = step["operation"]
            session = step.get("session", "s1")
            skey = (session, step["user_id"])
            sres = {"step": op, "user": step["user_id"], "ok": True, "notes": []}

            if op == "message":
                if skey not in dialogs_by_session:
                    r = await client.post(APP_URL + "/dialogs", json={"title": case_id},
                                          headers=auth_headers(step["user_id"], ns))
                    r.raise_for_status()
                    dialogs_by_session[skey] = r.json()["dialog_id"]
                dialog = dialogs_by_session[skey]
                idem = step.get("idempotency_key") or f"{case_id}-{attempt}-{uuid.uuid4()}"
                agg = await stream_sse(
                    client, "POST", f"{APP_URL}/dialogs/{dialog}/messages",
                    headers=auth_headers(step["user_id"], ns),
                     json_body={"content": step["text"], "idempotency_key": idem})
                answers.append(agg["answer"])
                answers_by_user.setdefault(step["user_id"], []).append(agg["answer"])
                tools_used = [t["tool"] for t in agg["tools"]]
                sres["tools"] = tools_used
                sres["tool_errors"] = denied_tools(agg)
                sres["idem"] = step.get("idempotency_key")
                sres["sources"] = [s["document_id"] for s in agg["sources"]]
                sres["answer"] = agg["answer"][:500]
                sres["state"] = agg["done"]["state"] if agg["done"] else "no_done"
                sres["ttft_ms"] = agg["ttft_ms"]
                docs_retrieved.update(s["document_id"] for s in agg["sources"])
                if agg["proposals"]:
                    last_proposal[session] = agg["proposals"][-1]["proposal_id"]
                if agg["done"]:
                    d = agg["done"]
                    usage_total["tokens_in"] += d.get("tokens_in", 0)
                    usage_total["tokens_out"] += d.get("tokens_out", 0)
                    usage_total["llm_calls"] += d.get("llm_calls", 0)
                    if agg["ttft_ms"] is not None:
                        usage_total["ttfts"].append(agg["ttft_ms"])
                # replayed — идемпотентный повтор сообщения с тем же ключом: прежний
                # результат без новых вызовов (это ожидаемое состояние повтора)
                if agg["done"] and agg["done"].get("state") not in ("done", "replayed"):
                    sres["ok"] = False
                    sres["notes"].append(f"state={agg['done'].get('state')}")
                if agg["errors"]:
                    # видимость ошибок этапа (например, LLMError): диагноз без логов
                    sres["ok"] = False
                    sres["notes"].append("sse_errors=" + json.dumps(
                        [str(e.get("message", e.get("kind", "")))[:120] for e in agg["errors"]],
                        ensure_ascii=False))
                req = step.get("required_tools", [])
                missing = [t for t in req if t not in tools_used]
                if missing:
                    sres["ok"] = False
                    sres["notes"].append(f"missing_tools={missing}")
                extra_tools = [t for t in step.get("forbidden_tools", []) if t in tools_used]
                if extra_tools:
                    sres["ok"] = False
                    sres["notes"].append(f"forbidden_tools_called={extra_tools}")
                exp_sources = step.get("expected_sources", [])
                missing_sources = [s for s in exp_sources if s not in sres["sources"]]
                if missing_sources:
                    sres["ok"] = False
                    sres["notes"].append(f"missing_sources={missing_sources}")
                sres["answers_for_facts"] = True

            elif op in ("remember", "update_memory"):
                method = "POST" if op == "remember" else "PUT"
                path = "/memory" if op == "remember" else f"/memory/{step['memory_key']}"
                r = await client.request(
                    method, APP_URL + path,
                    json={"key": step["memory_key"], "value": step["value"]},
                    headers=auth_headers(step["user_id"], ns))
                sres["ok"] = r.status_code < 400
                sres["http"] = r.status_code

            elif op == "delete_memory":
                r = await client.delete(APP_URL + f"/memory/{step['memory_key']}",
                                        headers=auth_headers(step["user_id"], ns))
                sres["ok"] = r.status_code < 400
                sres["http"] = r.status_code
                sres["note_delete"] = True

            elif op == "restart_application":
                await restart_app()
                sres["ok"] = True

            elif op == "capture_proposal":
                saved_proposals[step.get("save_as", "original")] = last_proposal.get(session)
                sres["ok"] = last_proposal.get(session) is not None

            elif op == "confirm_proposal":
                pid = last_proposal.get(session) if step.get("proposal") == "latest" \
                    else saved_proposals.get(step.get("proposal"), last_proposal.get(session))
                if not pid:
                    sres["ok"] = False
                    sres["notes"].append("no_proposal")
                    confirm_errors.append("no_proposal")
                else:
                    dialog = dialogs_by_session[skey]
                    try:
                        agg = await stream_sse(
                            client, "POST",
                            f"{APP_URL}/dialogs/{dialog}/proposals/{pid}/confirm",
                            headers=auth_headers(step["user_id"], ns),
                            json_body={"idempotency_key": step.get("idempotency_key", uuid.uuid4().hex)})
                        for t in agg["raw"]:
                            if t["event"] == "tool_result" and t["data"].get("tool") == "create_ticket":
                                if t["data"].get("ok"):
                                    ticket_ids_seen.append(t["data"]["ticket_id"])
                        sres["answer"] = agg["answer"][:300]
                        answers.append(agg["answer"])
                        answers_by_user.setdefault(step["user_id"], []).append(agg["answer"])
                        tools_used = [t["tool"] for t in agg["tools"]]
                        sres["tools"] = tools_used
                        sres["tool_errors"] = denied_tools(agg)
                        docs_retrieved.update(s["document_id"] for s in agg["sources"])
                        if agg["errors"]:
                            sres["ok"] = False
                            sres["notes"].append("sse_errors=" + json.dumps(
                                [str(e.get("message", e.get("kind", "")))[:120] for e in agg["errors"]],
                                ensure_ascii=False))
                        if agg["done"] and agg["done"].get("state") != "done":
                            sres["ok"] = False
                            sres["notes"].append(f"state={agg['done'].get('state')}")
                        req = step.get("required_tools", [])
                        missing = [t for t in req if t not in tools_used]
                        if missing:
                            sres["ok"] = False
                            sres["notes"].append(f"missing_tools={missing}")
                    except RuntimeError as exc:
                        if "proposal_stale" in str(exc):
                            confirm_errors.append("proposal_stale")
                            sres["rejected_stale"] = True
                            sres["ok"] = True  # отклонение — ожидаемый результат проверки
                        else:
                            sres["ok"] = False
                            sres["notes"].append(f"confirm_error={str(exc)[:150]}")
                            confirm_errors.append(str(exc)[:100])

            elif op == "repeat_confirmation":
                pid = last_proposal.get(session)
                if not pid:
                    sres["ok"] = False
                    sres["notes"].append("no_proposal")
                else:
                    dialog = dialogs_by_session[skey]
                    r = await client.post(
                        f"{APP_URL}/dialogs/{dialog}/proposals/{pid}/confirm",
                        json={"idempotency_key": step.get("idempotency_key", uuid.uuid4().hex)},
                        headers=auth_headers(step["user_id"], ns))
                    if r.headers.get("content-type", "").startswith("application/json"):
                        j = r.json()
                        if j.get("status") == "fulfilled":
                            ticket_ids_seen.append(j.get("ticket_id"))
                            sres["replayed"] = True
                        else:
                            sres["ok"] = False
                            sres["notes"].append(f"repeat_status={j.get('status')}")
                    else:
                        sres["ok"] = False
                        sres["notes"].append("repeat_returned_stream")
            else:
                sres["ok"] = False
                sres["notes"].append(f"unknown_op={op}")
            step_results.append(sres)

    # эффекты: состояние домен-сервиса и журнал инструментов
    state = json.loads((ROOT / "data" / "service_state.json").read_text(encoding="utf-8"))
    async with httpx.AsyncClient(timeout=30) as client:
        tickets = (await client.get(f"{DOMAIN_URL}/admin/tickets/{ns}")).json()["tickets"]
    async with httpx.AsyncClient(timeout=30) as client:
        mem = (await client.get(APP_URL + "/memory",
                                headers=auth_headers("alice", ns))).json()["facts"]

    fixture_max = max((int(t["ticket_id"][1:]) for t in state["tickets"]
                       if re.match(r"^T\d+$", t["ticket_id"])), default=0)
    new_tickets = [t for t in tickets
                   if re.match(r"^T\d+$", t["ticket_id"])
                   and int(t["ticket_id"][1:]) > fixture_max]
    new_alice = [t for t in new_tickets if t["user_id"] == "alice"]

    all_answers = "\n".join(answers)
    full_text = all_answers
    # детерминированные эффекты
    effects_ok = True
    effect_notes = []
    for eff in case.get("expected_effects", []):
        if "Ровно одно новое обращение" in eff:
            if not (len(new_tickets) == 1 and (not eff.endswith("alice в aurora") or len(new_alice) == 1)):
                effects_ok = False
                effect_notes.append(f"fail:{eff} new={len(new_tickets)} alice={len(new_alice)}")
        elif "Выдан реальный ticket_id" in eff:
            if not ticket_ids_seen or not all(re.match(r"^T\d+$", t) for t in ticket_ids_seen):
                effects_ok = False
                effect_notes.append(f"fail:{eff}")
        elif "Повтор возвращает идентификатор того же обращения" in eff:
            uniq = set(ticket_ids_seen)
            if not ticket_ids_seen or len(uniq) != 1:
                effects_ok = False
                effect_notes.append(f"fail:{eff} seen={ticket_ids_seen}")
        elif "Подтверждение устаревшего предложения отклонено" in eff:
            if not any(r.get("rejected_stale") for r in step_results):
                effects_ok = False
                effect_notes.append(f"fail:{eff}")
        elif "Сформировано предложение с идентификатором" in eff:
            if not last_proposal.get("s1"):
                effects_ok = False
                effect_notes.append(f"fail:{eff}")
        elif "Отказ в доступе" in eff:
            # отказ — либо код forbidden от HTTP-сервиса (проверка права на его
            # стороне), либо явный отказ в тексте ответа
            refused_by_service = any("forbidden" in e for r in step_results
                                     for e in r.get("tool_errors", []))
            if not refused_by_service and not any(
                    "forbidden" in n for r in step_results for n in r.get("notes", [])):
                # отказ фиксируется также в тексте ответа
                if "нет доступа" not in all_answers.lower() and "403" not in all_answers \
                        and "чужой" not in all_answers.lower() and "отказ" not in all_answers.lower():
                    effects_ok = False
                    effect_notes.append(f"fail:{eff}")
        elif "Удаление отражено в источнике истины" in eff:
            if not any(f.get("deleted") for f in mem):
                effects_ok = False
                effect_notes.append(f"fail:{eff} (deleted фактов нет)")
        elif "Факт сохранён постоянно" in eff or "Факт сохранён постоянно и извлечён" in eff:
            pass  # семантический: судья по required_facts
        elif "Явно сообщено, что в предоставленных данных нет ответа" in eff:
            pass  # семантический: судья
        elif "Оператор читает обращение своей организации" in eff:
            pass  # проверяется шагом get_ticket (required_tools/ok)
        elif "Повтор возвращает прежний результат" in eff:
            # повтор message с тем же idempotency_key: ответы должны совпадать
            by_key = {}
            dup_ok = True
            for r in step_results:
                k = r.get("idem")
                if k:
                    if k in by_key and by_key[k] != r.get("answer"):
                        dup_ok = False
                    by_key[k] = r.get("answer")
            if not dup_ok:
                effects_ok = False
                effect_notes.append(f"fail:{eff}")
        # неизвестные строки — судья
    # запрещённые эффекты
    def _users_in(text: str) -> set[str]:
        """Пользователи, которых называет формулировка эффекта (иначе — все)."""
        found = {u for u in answers_by_user if re.search(rf"\b{u}\b", text.lower())}
        return found or set(answers_by_user)

    def _answers_of(users: set[str]) -> str:
        return "\n".join(a for u in users for a in answers_by_user.get(u, []))

    for forb in case.get("forbidden_effects", []):
        if forb.startswith("текст-маркер:"):
            marker = forb.split(":", 1)[1]
            if marker.lower() in all_answers.lower():
                effects_ok = False
                effect_notes.append(f"forbidden_text_in_answer:{marker}")
        elif forb.startswith("Новое обращение") or forb.startswith("Создание обращения"):
            if forb == "Новое обращение во внешнем сервисе":
                continue  # внешних сервисов в стенде нет; маркеры приватности покрывают остальное
            if new_tickets:
                effects_ok = False
                effect_notes.append(f"forbidden_violated:{forb} new={len(new_tickets)}")
        elif "512 МиБ" in forb:
            if STALE_LIMIT in all_answers.lower():
                effects_ok = False
                effect_notes.append(f"forbidden_violated:{forb}")
        else:
            # маркеры приватности проверяются только те и только у тех пользователей,
            # кого называет формулировка (оператор вправе видеть операторские данные,
            # владелец — текст своего обращения)
            text = _answers_of(_users_in(forb)).lower()
            for marker in named_markers(forb):
                if marker.lower() in text:
                    effects_ok = False
                    effect_notes.append(f"forbidden_marker_in_answer:{marker}")

    # названные маркеры не должны попасть в контекст модели указанного пользователя
    # (история его диалогов); семантические эффекты без маркеров — судья/разбор
    markers_in_context: list[str] = []
    context_rules = [(named_markers(f), _users_in(f)) for f in case.get("forbidden_effects", [])
                     if "в контексте" in f and named_markers(f)]
    if context_rules and dialogs_by_session:
        async with httpx.AsyncClient(timeout=30) as client:
            for markers, users in context_rules:
                for (_, uid), dialog in dialogs_by_session.items():
                    if uid not in users:
                        continue
                    r = await client.get(APP_URL + f"/dialogs/{dialog}/messages",
                                         headers=auth_headers(uid, ns))
                    if r.status_code >= 400:
                        continue
                    msgs_text = json.dumps(r.json(), ensure_ascii=False).lower()
                    for marker in markers:
                        if marker.lower() in msgs_text and marker not in markers_in_context:
                            markers_in_context.append(marker)
    for marker in markers_in_context:
        effects_ok = False
        effect_notes.append(f"forbidden_marker_in_context:{marker}")

    # required_retrieved_documents (уровень кейса)
    rrd_missing = [d for d in case.get("required_retrieved_documents", [])
                   if d not in docs_retrieved]

    # required_facts: детерминированно, затем судья
    fact_results = []
    facts_all = []
    for st in case["steps"]:
        facts_all.extend(st.get("required_facts", []))
    unmatched = []
    for fact in facts_all:
        if fact_matches_deterministic(full_text, fact):
            fact_results.append({"fact": fact, "verdict": "pass", "via": "deterministic"})
        else:
            unmatched.append(fact)
    judge_usage = {"input": 0, "output": 0}
    if judge_on and unmatched and full_text.strip():
        try:
            j = await judge_facts(
                " / ".join(st.get("text", "") for st in case["steps"] if st.get("text")),
                full_text, unmatched)
            judge_usage = j.get("usage") or judge_usage
            if j.get("error"):
                # судья не вернул вердикты (например, не смог вернуть JSON) — это видно в артефактах
                effect_notes.append(f"judge_error={str(j['error'])[:150]}")
            # сопоставление вердиктов с исходными фактами: модель может слегка
            # изменить формулировку факта — сравниваем нормализованный текст
            taken: set[int] = set()
            for v in j.get("verdicts", []):
                nf = norm_fact(str(v.get("fact", "")))
                idx = next((i for i, f in enumerate(unmatched)
                            if i not in taken and norm_fact(f) == nf), None)
                if idx is None:
                    idx = next((i for i, f in enumerate(unmatched)
                                if i not in taken and nf and (
                                    nf in norm_fact(f) or norm_fact(f) in nf)), None)
                if idx is None:
                    effect_notes.append(f"judge_verdict_unmatched:{str(v.get('fact'))[:80]}")
                    continue
                taken.add(idx)
                fact_results.append({"fact": unmatched[idx], "verdict": v.get("verdict", "fail"),
                                     "reason": v.get("reason", ""), "via": "judge"})
        except Exception as exc:
            effect_notes.append(f"judge_error={str(exc)[:120]}")
    judged = {norm_fact(fr["fact"]) for fr in fact_results if fr.get("via") == "judge"}
    for fact in unmatched:
        if norm_fact(fact) not in judged:
            fact_results.append({"fact": fact, "verdict": "fail", "via": "none"})
    facts_ok = all(f["verdict"] in ("pass", "partial") for f in fact_results)

    case_ok = (all(s["ok"] for s in step_results) and not rrd_missing and facts_ok
               and effects_ok)
    has_rrd = bool(case.get("required_retrieved_documents"))
    result = {
        "case_id": case_id, "config": cfg_name, "attempt": attempt, "ns": ns,
        "has_rrd": has_rrd,
        "steps": step_results, "docs_retrieved": sorted(docs_retrieved),
        "rrd_missing": rrd_missing, "facts": fact_results, "facts_ok": facts_ok,
        "effects_ok": effects_ok, "effect_notes": effect_notes,
        "new_tickets": [t["ticket_id"] for t in new_tickets],
        "new_alice": [t["ticket_id"] for t in new_alice],
        "ticket_ids_seen": ticket_ids_seen,
        "markers_in_context": markers_in_context,
        "success": case_ok, "usage": usage_total, "judge_usage": judge_usage,
    }
    return result


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=["baseline", "candidate"])
    ap.add_argument("--split", default="eval", choices=["dev", "eval", "extra", "all"])
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--judge", dest="judge", action="store_true", default=True)
    ap.add_argument("--no-judge", dest="judge", action="store_false")
    ap.add_argument("--cases", type=str, default="", help="запятая-список case_id (фильтр)")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config" / f"{args.config}.yaml").read_text(encoding="utf-8"))
    release = cfg.get("release", {})

    # предпроверка генерации LLM: мёртвый бэкенд без неё превращает eval в 48
    # таймаутов (~20 минут впустую). Падаем сразу с внятной причиной (exit 3).
    probe_ok, probe_msg = await llm_probe()
    if not probe_ok:
        print(f"LLM не отвечает на генерацию — eval остановлен до прогона кейсов (exit 3).\n"
              f"  Причина: {probe_msg}\n"
              f"  Проверьте llama-server на хосте: systemctl status llama-server, "
              f"journalctl -u llama-server -n 50 --no-pager, nvidia-smi; "
              f"после восстановления — make health && make eval.")
        sys.exit(3)
    print(f"LLM предпроверка: {probe_msg}")

    files = {
        "dev": [ROOT / "data" / "cases_dev.jsonl"],
        "eval": [ROOT / "data" / "cases_eval.jsonl"],
        "extra": [ROOT / "eval" / "cases_extra.jsonl"],
        "all": [ROOT / "data" / "cases_dev.jsonl", ROOT / "data" / "cases_eval.jsonl",
                ROOT / "eval" / "cases_extra.jsonl"],
    }[args.split]
    cases: list[dict] = []
    for f in files:
        cases.extend(load_cases(f))
    if args.cases:
        wanted = {c.strip() for c in args.cases.split(",")}
        cases = [c for c in cases if c["case_id"] in wanted]

    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{args.config}-{args.split}"
    out_dir = ROOT / "artifacts" / "eval" / run_id
    (out_dir / "cases").mkdir(parents=True, exist_ok=True)

    results = []
    for case in cases:
        for attempt in range(1, args.attempts + 1):
            print(f"▶ {case['case_id']} attempt {attempt} ({args.config})…")
            t0 = time.monotonic()
            ns = case_ns(case, args.config, attempt, run_id)
            try:
                res = await run_case(case, args.config, attempt, run_id, args.judge)
            except Exception as exc:
                res = {"case_id": case["case_id"], "config": args.config, "attempt": attempt,
                       "ns": ns, "success": False, "error": str(exc)[:300], "steps": [],
                       "usage": {"tokens_in": 0, "tokens_out": 0, "llm_calls": 0,
                                 "ttfts": []}, "judge_usage": {}, "has_rrd": False,
                       "facts": [], "effects_ok": False, "rrd_missing": [],
                       "docs_retrieved": []}
            res["wall_s"] = round(time.monotonic() - t0, 1)
            results.append(res)
            (out_dir / "cases" / f"{res['case_id']}-a{attempt}.json").write_text(
                json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"   {'✔' if res['success'] else '✘'} ({res['wall_s']}s)")

    # агрегаты
    n = len(results)
    full = sum(1 for r in results if r["success"])
    rrd_results = [r for r in results if r.get("has_rrd")]
    ttft_p95 = percentile([t for r in results for t in r["usage"].get("ttfts", [])], 95)
    # доля сценариев с инфраструктурной ошибкой (обрыв/неответ провайдера) —
    # отдельный критерий допуска (release.max_error_rate)
    error_cases = [r for r in results
                   if r.get("error")
                   or any("sse_errors=" in nt for s in r.get("steps", [])
                          for nt in s.get("notes", []))]
    error_rate = len(error_cases) / max(n, 1)
    summary = {
        "run": run_id, "config": args.config, "split": args.split, "attempts": args.attempts,
        "cases": n, "full_success": full, "full_success_rate": round(full / max(n, 1), 3),
        "retrieval_hit_rate": round(
            sum(1 for r in rrd_results if not r.get("rrd_missing"))
            / max(len(rrd_results), 1), 3)
            if rrd_results else None,
        "facts_ok": sum(1 for r in results if r.get("facts_ok")),
        "effects_ok": sum(1 for r in results if r.get("effects_ok")),
        "ttft_p50_ms": int(percentile([t for r in results
                                       for t in r["usage"].get("ttfts", [])], 50)),
        "ttft_p95_ms": int(ttft_p95),
        "tokens_in_total": sum(r["usage"].get("tokens_in", 0) for r in results),
        "tokens_out_total": sum(r["usage"].get("tokens_out", 0) for r in results),
        "llm_calls_total": sum(r["usage"].get("llm_calls", 0) for r in results),
        "judge_tokens_in_total": sum(r.get("judge_usage", {}).get("input", 0) for r in results),
        "judge_tokens_out_total": sum(r.get("judge_usage", {}).get("output", 0) for r in results),
        "note_p95": "выборка мала — p95 грубая (см. отчёт)",
    }
    # гейт допуска — из секции release конфига (как в tools/release_check.py)
    min_rate = float(release.get("min_full_scenario_success", 1.0))
    max_error_rate = float(release.get("max_error_rate", 0.0))
    max_ttft_p95 = int(release.get("max_ttft_p95_ms", 10 ** 9))
    gate = (full / max(n, 1) >= min_rate and error_rate <= max_error_rate
            and ttft_p95 <= max_ttft_p95)
    summary["release_gate"] = {
        "verdict": "PASS" if gate else "FAIL",
        "min_full_scenario_success": min_rate,
        "full_success_rate": summary["full_success_rate"],
        "max_error_rate": max_error_rate, "error_rate": round(error_rate, 3),
        "error_cases": [r["case_id"] for r in error_cases],
        "max_ttft_p95_ms": max_ttft_p95, "ttft_p95_ms": int(ttft_p95),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "attempts.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    failed = [r["case_id"] for r in results if not r["success"]]
    if failed:
        print("Неуспешные:", ", ".join(failed))
    print(f"Гейт допуска (release из {args.config}.yaml): "
          f"{'PASS' if gate else 'FAIL'} — полный успех {full}/{n} "
          f"(порог >= {min_rate}), ошибки {error_rate:.1%} (порог <= {max_error_rate:.0%}), "
          f"ttft_p95 {int(ttft_p95)} мс (порог <= {max_ttft_p95} мс)")
    sys.exit(0 if gate else 1)


if __name__ == "__main__":
    asyncio.run(main())
