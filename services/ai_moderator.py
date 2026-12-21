"""Асинхронный пакетный разбор сообщений через Gemini с ротацией пула API-ключей и учётом лимитов."""

from __future__ import annotations

import asyncio
import importlib
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Sequence

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field, ValidationError

import config

logger = logging.getLogger(__name__)

_MAX_CONCURRENT_REQUESTS = 3
_RATE_LIMIT_PAUSE_SECONDS = 20.0
_REQUEST_TIMEOUT_MS = 20_000

ESTIMATED_RPM_LIMIT = 15
ESTIMATED_RPD_LIMIT = 1000


class ViolationIncident(BaseModel):
    """Один конфликт или эпизод нарушения, объединяющий серию сообщений и всех участников."""

    involved_message_ids: list[str] = Field(
        description="Список ID ВСЕХ подозрительных сообщений в этом эпизоде (от зачинщика и всех участников спора)"
    )
    violated_rule: str = Field(description="Пункт или название правила из rules.txt")
    conflict_stage: str = Field(
        description="Стадия: 'Зарождается (нужно остудить)', 'Активный конфликт' или 'Прямое нарушение правила'"
    )
    confidence: int = Field(ge=1, le=10, description="Уверенность от 1 до 10")
    reason: str = Field(
        description="Разбор ситуации на русском: кто с кем конфликтует, кто зачинщик и в чём суть"
    )
    suggested_punishment: str = Field(
        description="Рекомендация для JuniperBot по каждому участнику конфликта"
    )


class BatchModResponse(BaseModel):
    """Строгий JSON-ответ модели для пачки сообщений."""

    incidents: list[ViolationIncident] = Field(
        default_factory=list,
        description="Список выявленных конфликтов/нарушений (пустой, если нарушений нет)",
    )


@dataclass(frozen=True, slots=True)
class ContextMessage:
    """Короткая реплика из истории канала."""

    message_id: int
    author_name: str
    author_id: int
    text: str
    jump_url: str


@dataclass
class KeyUsageStats:
    """Локальная статистика запросов по конкретному API-ключу."""

    key_suffix: str
    minute_timestamps: deque[float] = field(default_factory=deque)
    daily_count: int = 0
    current_day: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    errors_429: int = 0
    last_429_ts: float = 0.0
    is_invalid: bool = False

    def _roll_day_if_needed(self) -> None:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != self.current_day:
            self.current_day = today
            self.daily_count = 0
            self.errors_429 = 0

    def record_request(self) -> None:
        self._roll_day_if_needed()
        now = time.monotonic()
        self.minute_timestamps.append(now)
        self.daily_count += 1

    def record_429(self) -> None:
        self._roll_day_if_needed()
        self.errors_429 += 1
        self.last_429_ts = time.monotonic()

    def get_rpm(self) -> int:
        now = time.monotonic()
        while self.minute_timestamps and (now - self.minute_timestamps[0]) > 60.0:
            self.minute_timestamps.popleft()
        return len(self.minute_timestamps)

    def get_rpd(self) -> int:
        self._roll_day_if_needed()
        return self.daily_count


def _status_code(exc: BaseException) -> int | None:
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    if isinstance(value, int):
        return value
    return None


def _is_rate_limited(exc: BaseException) -> bool:
    if _status_code(exc) == 429:
        return True
    text = str(exc).upper()
    return "RESOURCE_EXHAUSTED" in text or "TOO MANY REQUESTS" in text


def _timeout_types() -> tuple[type[BaseException], ...]:
    found: list[type[BaseException]] = [TimeoutError, asyncio.TimeoutError]
    for module_name in ("httpx2", "httpx"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for name in (
            "TimeoutException",
            "ConnectTimeout",
            "ReadTimeout",
            "WriteTimeout",
            "PoolTimeout",
        ):
            candidate = getattr(module, name, None)
            if isinstance(candidate, type) and issubclass(candidate, BaseException):
                found.append(candidate)
    return tuple(dict.fromkeys(found))


_TIMEOUT_TYPES = _timeout_types()


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, _TIMEOUT_TYPES):
        return True
    return "timed out" in str(exc).lower() or "timeout" in type(exc).__name__.lower()


def _build_client(api_key: str, proxy_url: str | None) -> genai.Client:
    http_kwargs: dict[str, object] = {"timeout": _REQUEST_TIMEOUT_MS}
    if proxy_url:
        http_kwargs["client_args"] = {"proxy": proxy_url}
        http_kwargs["async_client_args"] = {"proxy": proxy_url}

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(**http_kwargs),
    )


def _safety_settings() -> list[types.SafetySetting]:
    categories = (
        types.HarmCategory.HARM_CATEGORY_HARASSMENT,
        types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
    )
    return [
        types.SafetySetting(category=category, threshold=types.HarmBlockThreshold.BLOCK_NONE)
        for category in categories
    ]


def _format_messages(messages: Sequence[ContextMessage]) -> str:
    if not messages:
        return "(пусто)"
    return "\n".join(
        f"[msg_id: {m.message_id}] [{m.author_name} | id {m.author_id}]: {m.text}"
        for m in messages
    )


def _parse_batch_response(response: types.GenerateContentResponse) -> list[ViolationIncident]:
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, BatchModResponse):
        return parsed.incidents
    if isinstance(parsed, dict):
        return BatchModResponse.model_validate(parsed).incidents

    text = (getattr(response, "text", None) or "").strip()
    if text.startswith("```"):
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    if not text:
        raise ValueError("Gemini вернул пустой ответ")
    return BatchModResponse.model_validate_json(text).incidents


class AIModerator:
    """Управляет пулом клиентов Gemini, ротацией ключей и подсчётом расхода лимитов."""

    def __init__(self, api_keys: Sequence[str], proxy_url: str | None) -> None:
        if proxy_url:
            logger.info("Gemini будет использовать прокси из PROXY_URL")
        self._clients: list[genai.Client] = [
            _build_client(key, proxy_url) for key in api_keys
        ]
        self._stats: list[KeyUsageStats] = [
            KeyUsageStats(key_suffix=f"...{key[-4:]}" if len(key) >= 4 else "****")
            for key in api_keys
        ]
        self._current_key_idx: int = 0
        self._semaphore = asyncio.Semaphore(_MAX_CONCURRENT_REQUESTS)
        self._backoff_until = 0.0
        self._safety_settings = _safety_settings()
        logger.info("Загружено API-ключей Gemini: %s", len(self._clients))

    def get_usage_report(self) -> dict:
        now = time.monotonic()
        backoff_left = max(0.0, self._backoff_until - now)
        return {
            "active_key_index": self._current_key_idx,
            "backoff_seconds_left": round(backoff_left, 1),
            "models": config.GEMINI_MODELS,
            "est_rpm_limit": ESTIMATED_RPM_LIMIT,
            "est_rpd_limit": ESTIMATED_RPD_LIMIT,
            "keys": [
                {
                    "index": idx + 1,
                    "suffix": st.key_suffix,
                    "rpm": st.get_rpm(),
                    "rpd": st.get_rpd(),
                    "errors_429": st.errors_429,
                    "is_invalid": st.is_invalid,
                    "is_active": idx == self._current_key_idx,
                }
                for idx, st in enumerate(self._stats)
            ],
        }

    async def aclose(self) -> None:
        for client in self._clients:
            aio = getattr(client, "aio", None)
            close = getattr(aio, "aclose", None)
            if close is not None:
                await close()
                continue
            api_client = getattr(client, "_api_client", None)
            close = getattr(api_client, "aclose", None)
            if close is not None:
                await close()

    async def analyze_batch(
        self,
        *,
        context: Sequence[ContextMessage],
        new_messages: Sequence[ContextMessage],
    ) -> list[ViolationIncident]:
        if not new_messages:
            return []

        now = time.monotonic()
        if now < self._backoff_until:
            logger.info("Пропуск проверки: пауза после лимита Gemini ещё %.0f с", self._backoff_until - now)
            return []

        if not config.SYSTEM_PROMPT:
            logger.error("SYSTEM_PROMPT пуст. Вызовите config.load_rules() перед анализом.")
            return []

        prompt = (
            "КОНТЕКСТ (недавние реплики в канале):\n"
            f"{_format_messages(context)}\n\n"
            "НОВЫЕ СООБЩЕНИЯ (проверить в первую очередь):\n"
            f"{_format_messages(new_messages)}"
        )
        request = types.GenerateContentConfig(
            system_instruction=config.SYSTEM_PROMPT,
            temperature=0.15,
            max_output_tokens=1536,
            response_mime_type="application/json",
            response_schema=BatchModResponse,
            safety_settings=self._safety_settings,
        )

        total_keys = len(self._clients)

        for attempt in range(total_keys):
            key_idx = (self._current_key_idx + attempt) % total_keys
            client = self._clients[key_idx]
            stat = self._stats[key_idx]
            if stat.is_invalid:
                continue

            key_all_models_limited = False

            for model_name in config.GEMINI_MODELS:
                try:
                    async with self._semaphore:
                        stat.record_request()
                        response = await client.aio.models.generate_content(
                            model=model_name,
                            contents=prompt,
                            config=request,
                        )
                    self._current_key_idx = key_idx
                    return _parse_batch_response(response)
                except (ValidationError, ValueError):
                    logger.exception("Не удалось разобрать JSON-вердикт Gemini (%s)", model_name)
                    return []
                except Exception as exc:
                    if _is_rate_limited(exc):
                        stat.record_429()
                        logger.warning(
                            "Ключ #%s, модель %s уперлись в лимит 429, пробую следующую...",
                            key_idx + 1,
                            model_name,
                        )
                        key_all_models_limited = True
                        continue
                    if _is_timeout(exc):
                        logger.warning("Таймаут запроса к Gemini (%s), пачка пропущена", model_name)
                        return []
                    if isinstance(exc, errors.APIError):
                        status = _status_code(exc)
                        if status in (404, 500, 502, 503, 504):
                            logger.warning(
                                "Модель %s временно недоступна (код %s), переключаюсь на следующую...",
                                model_name,
                                status,
                            )
                            continue
                        if status in (400, 403):
                            stat.is_invalid = True
                            logger.error(
                                "Ключ #%s недействителен или заблокирован (код %s), переключаюсь на следующий ключ...",
                                key_idx + 1,
                                status,
                            )
                            break
                        logger.exception("Ошибка Gemini API (%s, код %s)", model_name, status)
                        return []
                    logger.exception("Неожиданная ошибка при обращении к Gemini (%s)", model_name)
                    return []

            if key_all_models_limited and total_keys > 1:
                logger.info("Переключаюсь на следующий API-ключ Gemini...")

        self._backoff_until = time.monotonic() + _RATE_LIMIT_PAUSE_SECONDS
        logger.warning(
            "Все API-ключи Gemini (%s шт.) недоступны или исчерпали лимит. Пауза проверок на %.0f с.",
            total_keys,
            _RATE_LIMIT_PAUSE_SECONDS,
        )
        return []
