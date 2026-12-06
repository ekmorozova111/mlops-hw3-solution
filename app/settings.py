"""Настройки из окружения. Читаются при старте; секреты не хранятся в файлах."""
import os
from pathlib import Path


class Settings:
    def __init__(self) -> None:
        self.app_database_url: str = os.environ["APP_DATABASE_URL"]
        self.domain_url: str = os.environ.get("DOMAIN_URL", "http://domain:8000")
        self.qdrant_url: str = os.environ.get("QDRANT_URL", "http://qdrant:6333")
        self.data_dir: Path = Path(os.environ.get("DATA_DIR", "/srv/data"))
        self.config_dir: Path = Path(os.environ.get("CONFIG_DIR", "/srv/config"))
        self.artifacts_dir: Path = Path(os.environ.get("ARTIFACTS_DIR", "/srv/artifacts"))
        self.llm_base_url: str = os.environ.get("LLM_BASE_URL", "http://host.docker.internal:8080/v1")
        self.llm_api_key: str = os.environ.get("LLM_API_KEY", "")
        self.llm_model: str = os.environ.get("LLM_MODEL", "qwen-agentworld-35b-a3b")
        self.embedding_model: str = os.environ.get("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
        # токены тестовых идентичностей — только окружение (README/service_state)
        self.tokens: dict[str, str] = {}
        for uid in ("alice", "anton", "olga", "boris"):
            tok = os.environ.get(f"TOKEN_{uid.upper()}", "")
            if tok:
                self.tokens[tok] = uid
        self.langfuse_public_key: str = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
        self.langfuse_secret_key: str = os.environ.get("LANGFUSE_SECRET_KEY", "")
        self.langfuse_host: str = os.environ.get("LANGFUSE_HOST", "http://langfuse-web:3000")

    def est_tokens(self, text: str) -> int:
        # локальная оценка размера входа (~4 символа на токен) — для бюджета ДО запроса
        return max(1, (len(text) + 3) // 4)


settings = Settings()
