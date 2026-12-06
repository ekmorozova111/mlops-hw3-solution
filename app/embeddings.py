"""Эмбеддинги: sentence-transformers на CPU в контейнере приложения.

Корпус маленький (27 документов), CPU достаточно; GPU остаётся LLM.
Модель multilingual-e5-small требует префиксов query:/passage:.
"""
import asyncio
import logging

log = logging.getLogger("hw3.embeddings")


class Embedder:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            log.info("Загрузка эмбеддера %s ...", self.model_name)
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def _encode_sync(self, texts: list[str], is_query: bool) -> list[list[float]]:
        model = self._load()
        prefixed = [("query: " if is_query else "passage: ") + t for t in texts]
        emb = model.encode(prefixed, normalize_embeddings=True, show_progress_bar=False)
        return [e.tolist() for e in emb]

    async def embed_query(self, text: str) -> list[float]:
        return (await asyncio.to_thread(self._encode_sync, [text], True))[0]

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._encode_sync, texts, False)
