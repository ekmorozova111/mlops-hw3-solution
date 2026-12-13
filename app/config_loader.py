"""Версионируемая конфигурация агента (config/*.yaml) + активный профиль в БД.

Активная конфигурация хранится в config_state и кэшируется на 10 секунд —
переключение baseline/candidate происходит без перезапуска и без потери данных
(см. tools/switch.py и Makefile).
"""
import json
import time
from pathlib import Path

import asyncpg
import yaml

from .settings import settings

_CACHE: dict = {"name": None, "cfg": None, "ts": 0.0}
CACHE_TTL = 10.0


class ConfigNotFound(Exception):
    pass


def available_configs() -> list[str]:
    return sorted(p.stem for p in settings.config_dir.glob("*.yaml"))


def _load_yaml(name: str) -> dict:
    path = settings.config_dir / f"{name}.yaml"
    if not path.exists():
        raise ConfigNotFound(f"Конфигурация '{name}' не найдена в {settings.config_dir}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


async def get_active_name(pool: asyncpg.Pool) -> str:
    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT active_config FROM config_state WHERE id=1")
    return row["active_config"] if row else "baseline"


async def switch(pool: asyncpg.Pool, name: str) -> str:
    if name not in available_configs():
        raise ConfigNotFound(f"Конфигурация '{name}' не найдена")
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE config_state SET active_config=$1, updated_at=now() WHERE id=1", name)
    _CACHE["name"], _CACHE["cfg"], _CACHE["ts"] = None, None, 0.0
    return name


async def get_config(pool: asyncpg.Pool) -> dict:
    name = await get_active_name(pool)
    now = time.monotonic()
    if _CACHE["name"] == name and _CACHE["cfg"] and now - _CACHE["ts"] < CACHE_TTL:
        return _CACHE["cfg"]
    cfg = _load_yaml(name)
    cfg["_name"] = name
    _CACHE["name"], _CACHE["cfg"], _CACHE["ts"] = name, cfg, now
    return cfg


def config_info(cfg: dict) -> dict:
    return {"version": cfg["version"], "name": cfg["_name"],
            "model": cfg["model"]["name"], "system_prompt": cfg["model"]["system_prompt"],
            "disable_thinking": bool(cfg["model"].get("disable_thinking", False)),
            "top_k": cfg["retrieval"]["top_k"],
            "query_reformulation": cfg["retrieval"]["query_reformulation"],
            "max_llm_calls": cfg["agent"]["max_llm_calls"],
            "max_output_tokens": cfg["budget"]["max_output_tokens"],
            "deadline_seconds": cfg["budget"]["deadline_seconds"]}


def dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
