"""Компактный разбор последнего прогона eval: причины падений по кейсам.

Запуск: tools/.venv/bin/python tools/eval_diag.py [--run RUN_ID] [--all]
По умолчанию берётся последний каталог artifacts/eval/*-<config>-eval.
Для каждого неуспешного кейса печатает: state шагов, отсутствующие инструменты/
источники, непокрытые факты (вердикт судьи), нарушения эффектов и rrd_missing.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pick_run(config: str, split: str) -> Path:
    runs = sorted((ROOT / "artifacts" / "eval").glob(f"*-{config}-{split}"))
    if not runs:
        sys.exit(f"Нет прогонов artifacts/eval/*-{config}-{split}")
    return runs[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baseline")
    ap.add_argument("--split", default="eval")
    ap.add_argument("--run", default="")
    ap.add_argument("--all", action="store_true", help="показать и успешные кейсы")
    args = ap.parse_args()

    run_dir = (ROOT / "artifacts" / "eval" / args.run) if args.run else pick_run(
        args.config, args.split)
    cases_dir = run_dir / "cases"
    if not cases_dir.exists():
        sys.exit(f"Нет каталога кейсов: {cases_dir}")

    summary = {}
    if (run_dir / "summary.json").exists():
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        print(f"Прогон: {summary.get('run')}  успех {summary.get('full_success')}/"
              f"{summary.get('cases')} ({summary.get('full_success_rate')})  "
              f"гейт: {summary.get('release_gate', {}).get('verdict')}\n")

    for path in sorted(cases_dir.glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        flag = "OK " if r.get("success") else "FAIL"
        if r.get("success") and not args.all:
            continue
        print(f"[{flag}] {r['case_id']} attempt {r.get('attempt')} "
              f"(wall {r.get('wall_s')}s)")
        if r.get("error"):
            print(f"   error: {r['error'][:200]}")
        for s in r.get("steps", []):
            if s.get("ok") and not s.get("notes"):
                continue
            bits = [f"step={s.get('step')}"]
            if s.get("state"):
                bits.append(f"state={s['state']}")
            if s.get("tools") is not None:
                bits.append(f"tools={s['tools']}")
            if s.get("sources") is not None:
                bits.append(f"sources={s['sources']}")
            print(f"   {' '.join(bits)}")
            for n in s.get("notes", []):
                print(f"     - {n[:220]}")
        if r.get("rrd_missing"):
            print(f"   rrd_missing={r['rrd_missing']}")
        for f in r.get("facts", []):
            if f.get("verdict") not in ("pass", "partial"):
                print(f"   факт FAIL ({f.get('via')}): {f.get('fact')[:120]}"
                      f"{(' — ' + str(f.get('reason', ''))[:120]) if f.get('reason') else ''}")
        if not r.get("effects_ok"):
            for n in r.get("effect_notes", []):
                print(f"   эффект: {n[:220]}")
        if r.get("docs_retrieved") is not None and not r.get("success"):
            print(f"   docs_retrieved={r['docs_retrieved']}")
        print()


if __name__ == "__main__":
    main()
