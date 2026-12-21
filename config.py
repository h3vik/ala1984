"""Настройки бота из .env, settings.json и сборка системного промпта из rules.txt."""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
RULES_PATH = BASE_DIR / "rules.txt"
SETTINGS_PATH = BASE_DIR / "settings.json"

load_dotenv(BASE_DIR / ".env")

def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(
            f"Не задана переменная окружения {name}. "
            "Скопируйте .env.example в .env и заполните её."
        )
    return value

def _parse_int(name: str, raw: str) -> int:
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise RuntimeError(
            f"{name} должен быть целым числом Discord ID, получено: {raw!r}"
        ) from exc

def _parse_id_list(name: str, raw: str) -> list[int]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise RuntimeError(f"{name} должен содержать хотя бы один Discord ID.")
    return [_parse_int(name, part) for part in parts]

DISCORD_TOKEN: str = _require_env("DISCORD_TOKEN")
GEMINI_API_KEYS: list[str] = [
    k.strip()
    for k in (os.getenv("GEMINI_API_KEYS", "") or os.getenv("GEMINI_API_KEY", "")).split(",")
    if k.strip()
]
if not GEMINI_API_KEYS:
    raise RuntimeError("Не заданы ключи Gemini. Укажите GEMINI_API_KEYS=key1,key2 в файле .env.")

MOD_USER_IDS: list[int] = _parse_id_list("MOD_USER_IDS", _require_env("MOD_USER_IDS"))

_proxy_raw = os.getenv("PROXY_URL", "").strip()
PROXY_URL: str | None = _proxy_raw or None

def _load_mod_channel_id() -> int:
    """Берёт ID мод-канала из settings.json, а если его нет — из .env."""
    if SETTINGS_PATH.is_file():
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(data.get("mod_channel_id"), int):
                return data["mod_channel_id"]
        except (json.JSONDecodeError, OSError):
            pass
    return _parse_int("MOD_CHANNEL_ID", _require_env("MOD_CHANNEL_ID"))

MOD_CHANNEL_ID: int = _load_mod_channel_id()

# Каналы (и их ветки), которые бот ПОЛНОСТЬЮ игнорирует
IGNORED_CHANNEL_IDS: set[int] = {
    MOD_CHANNEL_ID,
    1268710233467912303,
}

# ID ролей, сообщения которых бот ПОЛНОСТЬЮ игнорирует (помимо тех, у кого есть manage_messages)
IGNORED_ROLE_IDS: set[int] = {
    1268939285630025759,
}

# ID каналов, где РАЗРЕШЕНО публиковать ссылки на другие Discord-серверы
ALLOWED_INVITE_CHANNEL_IDS: set[int] = {
    # Впиши сюда ID разрешённых каналов через запятую, если понадобятся:
    # 123456789012345678,
}

def set_mod_channel_id(new_channel_id: int) -> None:
    """Обновляет канал для алертов, добавляет его в игнор и сохраняет в settings.json."""
    global MOD_CHANNEL_ID
    IGNORED_CHANNEL_IDS.discard(MOD_CHANNEL_ID)
    MOD_CHANNEL_ID = new_channel_id
    IGNORED_CHANNEL_IDS.add(new_channel_id)
    SETTINGS_PATH.write_text(
        json.dumps({"mod_channel_id": new_channel_id}, indent=2),
        encoding="utf-8",
    )

# --- Настройки фильтрации и экономии лимитов Gemini API ---
MIN_MESSAGE_LENGTH: int = 3
COMMAND_PREFIXES: tuple[str, ...] = ("!", "?", ".", "-", "$", "%", "&")
BATCH_SIZE: int = 8
BATCH_TIMEOUT_SEC: int = 25
CONTEXT_HISTORY_SIZE: int = 10
CONFIDENCE_THRESHOLD: int = 7
ALERT_COOLDOWN_SEC: int = 45

# Актуальные модели 3-го поколения (автопереключение при ошибках 429, 404 и 503)
GEMINI_MODELS: list[str] = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]

_PROMPT_TEMPLATE = """\
Ты — помощник модерации Discord. Ты не наказываешь участников и ничего не удаляешь.
Проверяй блок «НОВЫЕ СООБЩЕНИЯ», опираясь на «КОНТЕКСТ», «ID КАНАЛА» и ПРАВИЛА СЕРВЕРА.

Жёсткие правила анализа:
- Главный приоритет — пресекать конфликты в зародыше (особенно политику, агрессию, рейджбайт и неосознанные провокации).
- Если в диалоге участвуют несколько человек (спор, перепалка, взаимные подколы с агрессией) — НЕ ограничивайся одним человеком! Обязательно перечисли ВСЕХ участников конфликта (кто начал провокацию, кто подхватил или ответил агрессией) и включи в involved_message_ids ВСЕ их подозрительные сообщения (включая ключевые реплики из КОНТЕКСТА, если с них начался конфликт).
- Опирайся только на правила сервера ниже. Учитывай исключения по ID канала из правил.
- Игнорируй дружеские шутки без негатива и обычный эмоциональный капс.
- Для правил 9 и 10 обязательно сохраняй пометку [ТРЕБУЕТСЯ РЕШЕНИЕ 2 МОДЕРАТОРОВ] в violated_rule.
- reason — 2–3 предложения на русском: разбери картину целиком — кто с кем конфликтует, кто зачинщик и как развивался спор.
- suggested_punishment — укажи рекомендацию по каждому участнику конфликта (например: «Зачинщику @Ник — варн, остальным — словесное предупреждение» или «Всем участникам спора — словесное предупреждение»).
- confidence — целое число от 1 до 10 (7–8: явное нарушение/накал конфликта, 9–10: однозначное грубое нарушение).

Правила сервера (источник: rules.txt):
{rules}
"""

SYSTEM_PROMPT: str = ""

def load_rules() -> str:
    """Перечитать rules.txt и заново собрать SYSTEM_PROMPT."""
    global SYSTEM_PROMPT

    if not RULES_PATH.is_file():
        raise FileNotFoundError(f"Не найден файл правил: {RULES_PATH}")

    raw_text = RULES_PATH.read_text(encoding="utf-8")
    rules_lines = [
        line for line in raw_text.splitlines() if not line.strip().startswith("#")
    ]
    rules = "\n".join(rules_lines).strip()
    if not rules:
        raise ValueError(f"Файл правил пуст: {RULES_PATH}")

    SYSTEM_PROMPT = _PROMPT_TEMPLATE.replace("{rules}", rules)
    return SYSTEM_PROMPT

load_rules()
