"""Трассировка: Langfuse v3 (OTel) либо безопасный no-op, если ключи не заданы.

Все вызовы обёрнуты в try/except: сбой трассировки не должен ломать запрос.
Секреты и токены в трассы не попадают: сериализация контекста маскирует значения
токенов и обрезает длинные тексты до снапшота (требование ASSIGNMENT.md, раздел 6).
"""
import logging
import os
import time
from typing import Any

from .settings import settings

log = logging.getLogger("hw3.tracing")

_MASK = [v for v in (settings.llm_api_key,) + tuple(settings.tokens.values()) if len(v) >= 8]


def snapshot(value: Any, limit: int = 400) -> Any:
    """Безопасный снимок контекста: маскировка токенов + обрезка длинных строк."""
    if isinstance(value, str):
        for secret in _MASK:
            value = value.replace(secret, "***")
        return value if len(value) <= limit else value[:limit] + f"...[обрезано, {len(value)} симв.]"
    if isinstance(value, dict):
        return {k: snapshot(v, limit) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [snapshot(v, limit) for v in value]
    return value


class _NullSpan:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def child(self, *a, **k):
        return _NullSpan()

    def end(self, *a, **k):
        pass

    def update(self, *a, **k):
        pass


class Tracer:
    def __init__(self) -> None:
        self.lf = None
        if settings.langfuse_public_key and settings.langfuse_secret_key:
            try:
                from langfuse import Langfuse

                self.lf = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
            except Exception as exc:  # трассировка необязательна для работы
                log.warning("Langfuse недоступен (%s); трассы пишутся только в журнал", exc)
        if self.lf is None:
            log.warning("LANGFUSE_PUBLIC_KEY/SECRET_KEY не заданы — трассировка в no-op режиме")

    @property
    def enabled(self) -> bool:
        return self.lf is not None

    def start_trace(self, request_id: str, name: str, user_id: str, session_id: str,
                    metadata: dict) -> "_Trace":
        if self.lf is None:
            return _Trace(None, request_id)
        try:
            trace = self.lf.trace(
                id=request_id, name=name, user_id=user_id, session_id=session_id,
                metadata=snapshot(metadata))
            return _Trace(trace, request_id)
        except Exception as exc:
            log.warning("trace start failed: %s", exc)
            return _Trace(None, request_id)


class _Trace:
    def __init__(self, trace: Any, request_id: str) -> None:
        self._trace = trace
        self.id = request_id

    def update(self, **kw) -> None:
        try:
            if self._trace is not None:
                self._trace.update(**{k: snapshot(v) for k, v in kw.items()})
        except Exception:
            pass

    def span(self, name: str, metadata: dict | None = None, input: Any = None) -> "_Span":
        if self._trace is None:
            return _Span(None)
        try:
            return _Span(self._trace.span(name=name, metadata=snapshot(metadata or {}),
                                          input=snapshot(input)))
        except Exception as exc:
            log.warning("span failed: %s", exc)
            return _Span(None)

    def generation(self, name: str, model: str, input: Any, metadata: dict | None = None):
        if self._trace is None:
            return _Span(None)
        try:
            gen = self._trace.generation(name=name, model=model, input=snapshot(input, 800),
                                         metadata=snapshot(metadata or {}))
            return _Span(gen)
        except Exception as exc:
            log.warning("generation failed: %s", exc)
            return _Span(None)

    def flush(self) -> None:
        if self._trace is None:
            return
        try:
            self._trace.flush() if hasattr(self._trace, "flush") else self._trace.update()
        except Exception:
            pass


class _Span:
    def __init__(self, raw: Any) -> None:
        self._raw = raw
        self._t0 = time.monotonic()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if self._raw is not None:
                status = "error" if exc_type else "ok"
                self._raw.end(status_message=status if exc_type else None,
                              level="ERROR" if exc_type else "DEFAULT")
        except Exception:
            pass
        return False

    # агент использует async with — поддерживаем оба протокола
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.__exit__(exc_type, exc, tb)
        return False

    def child(self, name: str, metadata: dict | None = None, input: Any = None) -> "_Span":
        if self._raw is None:
            return _Span(None)
        try:
            return _Span(self._raw.span(name=name, metadata=snapshot(metadata or {}),
                                        input=snapshot(input)))
        except Exception as exc:
            log.warning("child span failed: %s", exc)
            return _Span(None)

    def generation(self, name: str, model: str, input: Any, metadata: dict | None = None):
        if self._raw is None:
            return _Span(None)
        try:
            return _Span(self._raw.generation(name=name, model=model, input=snapshot(input, 800),
                                              metadata=snapshot(metadata or {})))
        except Exception as exc:
            log.warning("generation failed: %s", exc)
            return _Span(None)

    def update(self, **kw) -> None:
        try:
            if self._raw is not None:
                self._raw.update(**{k: snapshot(v) for k, v in kw.items()})
        except Exception:
            pass

    def end(self, output: Any = None, usage: dict | None = None, metadata: dict | None = None,
            level: str = "DEFAULT") -> None:
        try:
            if self._raw is not None:
                self._raw.end(output=snapshot(output, 800),
                              usage={"input": (usage or {}).get("input", 0),
                                     "output": (usage or {}).get("output", 0),
                                     "total": (usage or {}).get("total", 0)} if usage else None,
                              metadata=snapshot(metadata or {}), level=level)
        except Exception as exc:
            log.warning("span end failed: %s", exc)

    @property
    def elapsed_ms(self) -> int:
        return int((time.monotonic() - self._t0) * 1000)
