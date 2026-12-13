"""Аутентификация тестовых идентичностей: непрозрачный токен -> (user, tenant, role).

Токены задаются через окружение (TOKEN_ALICE и т.д.), в файлах их нет.
Контекст пользователя и организации передаётся доверенным кодом сервера:
аргумент модели с чужим user_id/tenant_id не меняет его.
"""
import json
from dataclasses import dataclass
from pathlib import Path

from fastapi import Header, HTTPException


@dataclass(frozen=True)
class Identity:
    user_id: str
    tenant_id: str
    role: str


class Authenticator:
    def __init__(self, tokens: dict[str, str], identities: list[dict]) -> None:
        self.users = {u["user_id"]: u for u in identities}
        self.token_map = {tok: uid for tok, uid in tokens.items() if uid in self.users}

    def resolve(self, token: str) -> Identity:
        uid = self.token_map.get(token)
        if not uid:
            raise HTTPException(status_code=401, detail={"error": {"code": "unauthorized",
                                            "message": "Неизвестный токен"}})
        u = self.users[uid]
        return Identity(user_id=uid, tenant_id=u["tenant_id"], role=u["role"])


def bearer_token(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail={"error": {"code": "unauthorized",
                                        "message": "Нужен заголовок Authorization: Bearer <token>"}})
    return authorization.split(" ", 1)[1].strip()


def make_auth_dependency(auth: Authenticator):
    async def dependency(authorization: str | None = Header(default=None)) -> Identity:
        return auth.resolve(bearer_token(authorization))
    return dependency


def load_identities(data_dir: Path) -> list[dict]:
    state = json.loads((data_dir / "service_state.json").read_text(encoding="utf-8"))
    return state["identities"]
