"""Мгновенная локальная фильтрация без траты квоты Gemini API."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(slots=True)
class LocalVerdict:
    violated_rule: str
    conflict_stage: str
    reason: str
    suggested_punishment: str


INVITE_PATTERN = re.compile(
    r"(discord\.gg/|discord\.com/invite/|discordapp\.com/invite/)",
    re.IGNORECASE,
)

# Триггеры срочной проверки (политика, экстремизм, агрессия, провокации, докс)
URGENT_TRIGGERS_PATTERN = re.compile(
    r"("
    r"путин|зеленск|украин|росси[яию]|сво\b|войн[ауе]|наци|фаши|гитлер|теракт|террор|"
    r"мать|мамку|отц[ау]|сирот|чурк|хач|хохл|кацап|нигг|жид|пидор|даун|уеб|мраз|твар|шлюх|сук|блять|хуй|пизд|"
    r"докс|сват|адрес|номер\s+тел|слив|твинк|обход\s+бан|обход\s+мут|рейд|"
    r"выйдем|в\s+лс|кто\s+ты\s+такой|завали|закрой\s+рот|пошел\s+на|иди\s+на"
    r")",
    re.IGNORECASE,
)


def check_instant_violation(text: str) -> LocalVerdict | None:
    """Мгновенная проверка очевидных нарушений без обращения к ИИ."""
    if INVITE_PATTERN.search(text):
        return LocalVerdict(
            violated_rule="[3. РЕКЛАМА]",
            conflict_stage="Прямое нарушение правила",
            reason="Обнаружена ссылка-приглашение на сторонний Discord-сервер.",
            suggested_punishment="Варн / удаление сообщения",
        )
    return None


def has_urgent_triggers(text: str) -> bool:
    """Проверяет, нужно ли отправить пачку на анализ ИИ немедленно."""
    return bool(URGENT_TRIGGERS_PATTERN.search(text))
