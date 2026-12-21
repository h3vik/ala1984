"""Асинхронный пакетный разбор сообщений через Groq API с короткой нумерацией сообщений."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Sequence

import httpx
from openai import APIError, APITimeoutError, AsyncOpenAI, RateLimitError
from pydantic import BaseModel, Field, ValidationError

import config

logger = logging.getLogger(__name__)

_MAX_CONCURRENT_REQUESTS = 3
_RATE_LIMIT_PAUSE_SECONDS = 20.0
_REQUEST_TIMEOUT_SEC = 20.0

ESTIMATED_RPM_LIMIT = 30
ESTIMATED_RPD_LIMIT = 14400

GROQ_BASE_URL = "https://api." + "groq.com" + "/openai/v1"

_EXCLUDED_MODEL_KEYWORDS = ("whisper", "guard", "tts", "vision", "embed", "audio", "orpheus")


class ViolationIncident(BaseModel):
    """Один конфликт или эпизод нарушения, объединяющий серию сообщений и всех участников."""

    involved_message_ids: list[str] = Field(default_factory=list)
    violated_rule: str
    conflict_stage: str = "Прямое нарушение правила"
    confidence: int = Field(ge=1, le=10)
    reason: str
    suggested_punishment: str


class BatchModResponse(BaseModel):
    """Строгий JSON-ответ модели для пачки сообщений."""

    incidents: list[ViolationIncident] = Field(default_factory=list)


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
    is_invalid: bool = False

    def _roll_day_if_needed(self) -> None:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != self.current_day:
            self.current_day = today
            self.daily_count = 0
            self.errors_429 = 0

    def record_request(self) -> None:
        self._roll_day_if_needed()
        self.minute_timestamps.append(time.monotonic())
        self.daily_count += 1

    def record_429(self) -> None:
        self._roll_day_if_needed()
        self.errors_429 += 1

    def get_rpm(self) -> int:
        now = time.monotonic()
        while self.minute_timestamps and (now - self.minute_timestamps[0]) > 60.0:
            self.minute_timestamps.popleft()
        return len(self.minute_timestamps)

    def get_rpd(self) -> int:
        self._roll_day_if_needed()
        return self.daily_count


def _build_client(api_key: str, proxy_url: str | None) -> AsyncOpenAI:
    http_client = (
        httpx.AsyncClient(proxy=proxy_url, timeout=_REQUEST_TIMEOUT_SEC)
        if proxy_url
        else httpx.AsyncClient(timeout=_REQUEST_TIMEOUT_SEC)
    )
    return AsyncOpenAI(
        api_key=api_key,
        base_url=GROQ_BASE_URL,
        http_client=http_client,
        max_retries=0,
    )


def _parse_json_response(raw_text: str) -> list[ViolationIncident]:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    if not text:
        return []
    data = json.loads(text)
    return BatchModResponse.model_validate(data).incidents


def _model_priority(model_id: str) -> int:
    """Чем меньше число, тем выше приоритет модели для модерации."""
    low = model_id.lower()
    if any(k in low for k in ("120b", "70b", "72b", "maverick", "r1")):
        return 1
    if any(k in low for k in ("32b", "27b", "qwen", "llama-4", "scout")):
        return 2
    if any(k in low for k in ("20b", "8b", "instant", "mini")):
        return 3
    return 4


class AIModerator:
    """Управляет пулом клиентов Groq, автоподбором моделей и подсчётом расхода лимитов."""

    def __init__(self, api_keys: Sequence[str], proxy_url: str | None) -> None:
        if proxy_url:
            logger.info("Groq будет использовать прокси из PROXY_URL")
        self._clients: list[AsyncOpenAI] = [
            _build_client(key, proxy_url) for key in api_keys
        ]
        self._stats: list[KeyUsageStats] = [
            KeyUsageStats(key_suffix=f"...{key[-4:]}" if len(key) >= 4 else "****")
            for key in api_keys
        ]
        self._current_key_idx: int = 0
        self._active_models: list[str] = list(getattr(config, "GROQ_MODELS", []))
        self._models_discovered: bool = False
        self._semaphore = asyncio.Semaphore(_MAX_CONCURRENT_REQUESTS)
        self._backoff_until = 0.0
        logger.info("Загружено API-ключей Groq: %s", len(self._clients))

    async def _discover_models(self, client: AsyncOpenAI) -> None:
        try:
            models_page = await client.models.list()
            found = [
                m.id
                for m in models_page.data
                if m.id and not any(bad in m.id.lower() for bad in _EXCLUDED_MODEL_KEYWORDS)
            ]
            if found:
                found.sort(key=_model_priority)
                self._active_models = found[:5]
                self._models_discovered = True
                logger.info("Актуальные модели Groq получены автоматически: %s", self._active_models)
        except Exception:
            logger.exception("Не удалось получить список моделей Groq через /models")

    def get_usage_report(self) -> dict:
        now = time.monotonic()
        backoff_left = max(0.0, self._backoff_until - now)
        return {
            "active_key_index": self._current_key_idx,
            "backoff_seconds_left": round(backoff_left, 1),
            "models": self._active_models or ["(ожидание первого запроса)"],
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
            await client.close()

    async def analyze_batch(
        self,
        *,
        channel_id: int,
        context: Sequence[ContextMessage],
        new_messages: Sequence[ContextMessage],
    ) -> list[ViolationIncident]:
        if not new_messages:
            return []

        now = time.monotonic()
        if now < self._backoff_until:
            logger.info("Пропуск проверки: пауза после лимита Groq ещё %.0f с", self._backoff_until - now)
            return []

        if not config.SYSTEM_PROMPT:
            logger.error("SYSTEM_PROMPT пуст. Вызовите config.load_rules() перед анализом.")
            return []

        if not self._models_discovered:
            await self._discover_models(self._clients[self._current_key_idx])

        # Присваиваем каждому сообщению короткий порядковый номер (#1, #2, #3...),
        # чтобы модель НИКОГДА не путала длинные 19-значные Discord ID.
        short_to_real: dict[str, str] = {}
        counter = 1

        ctx_lines: list[str] = []
        for m in context:
            sid = str(counter)
            short_to_real[sid] = str(m.message_id)
            ctx_lines.append(f"[#{sid}] [{m.author_name}]: {m.text}")
            counter += 1

        new_lines: list[str] = []
        for m in new_messages:
            sid = str(counter)
            short_to_real[sid] = str(m.message_id)
            new_lines.append(f"[#{sid}] [{m.author_name}]: {m.text}")
            counter += 1

        user_prompt = (
            f"ID КАНАЛА: {channel_id}\n\n"
            "КОНТЕКСТ (недавние реплики в канале):\n"
            + ("\n".join(ctx_lines) if ctx_lines else "(пусто)")
            + "\n\nНОВЫЕ СООБЩЕНИЯ (проверить в первую очередь, указывай в involved_message_ids только номера вида \"1\", \"2\"):\n"
            + "\n".join(new_lines)
        )

        total_keys = len(self._clients)

        for attempt in range(total_keys):
            key_idx = (self._current_key_idx + attempt) % total_keys
            client = self._clients[key_idx]
            stat = self._stats[key_idx]
            if stat.is_invalid:
                continue

            key_all_models_limited = False

            for model_name in list(self._active_models):
                try:
                    async with self._semaphore:
                        stat.record_request()
                        completion = await client.chat.completions.create(
                            model=model_name,
                            messages=[
                                {"role": "system", "content": config.SYSTEM_PROMPT},
                                {"role": "user", "content": user_prompt},
                            ],
                            temperature=0.15,
                            max_tokens=1536,
                            response_format={"type": "json_object"},
                        )
                    raw_content = completion.choices[0].message.content or ""
                    self._current_key_idx = key_idx
                    incidents = _parse_json_response(raw_content)

                    # Переводим короткие номера (#1, #2) обратно в реальные Discord message_id
                    for inc in incidents:
                        mapped_ids: list[str] = []
                        for raw_id in inc.involved_message_ids:
                            clean = str(raw_id).strip().lstrip("#")
                            if clean in short_to_real:
                                mapped_ids.append(short_to_real[clean])
                            elif clean in short_to_real.values():
                                mapped_ids.append(clean)
                        inc.involved_message_ids = mapped_ids

                    return incidents
                except (ValidationError, json.JSONDecodeError, ValueError):
                    logger.exception("Не удалось разобрать JSON-вердикт Groq (%s)", model_name)
                    return []
                except RateLimitError:
                    stat.record_429()
                    logger.warning(
                        "Ключ #%s, модель %s уперлись в лимит 429, пробую следующую...",
                        key_idx + 1,
                        model_name,
                    )
                    key_all_models_limited = True
                    continue
                except APITimeoutError:
                    logger.warning("Таймаут запроса к Groq (%s), пачка пропущена", model_name)
                    return []
                except APIError as exc:
                    status = getattr(exc, "status_code", None)
                    if status in (404, 500, 502, 503, 504):
                        logger.warning(
                            "Модель %s недоступна (код %s), переключаюсь на следующую...",
                            model_name,
                            status,
                        )
                        if status == 404 and not self._models_discovered:
                            await self._discover_models(client)
                        continue
                    if status in (401, 403):
                        stat.is_invalid = True
                        logger.error(
                            "Ключ #%s недействителен или заблокирован (код %s: %s), переключаюсь...",
                            key_idx + 1,
                            status,
                            exc,
                        )
                        break
                    logger.exception("Ошибка Groq API (%s, код %s)", model_name, status)
                    return []
                except Exception:
                    logger.exception("Неожиданная ошибка при обращении к Groq (%s)", model_name)
                    return []

            if key_all_models_limited and total_keys > 1:
                logger.info("Переключаюсь на следующий API-ключ Groq...")

        self._backoff_until = time.monotonic() + _RATE_LIMIT_PAUSE_SECONDS
        logger.warning(
            "Все API-ключи Groq (%s шт.) недоступны или исчерпали лимит. Пауза проверок на %.0f с.",
            total_keys,
            _RATE_LIMIT_PAUSE_SECONDS,
        )
        return []
