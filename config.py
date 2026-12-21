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

_raw_groq = os.getenv("GROQ_API_KEYS", "") or os.getenv("GROQ_API_KEY", "")
GROQ_API_KEYS: list[str] = [
    k.strip().strip("\"'")
    for k in _raw_groq.split(",")
    if k.strip().strip("\"'")
]
if not GROQ_API_KEYS:
    raise RuntimeError("Не заданы ключи Groq. Укажите GROQ_API_KEYS=gsk_... в переменных окружения.")

MOD_USER_IDS: list[int] = _parse_id_list("MOD_USER_IDS", _require_env("MOD_USER_IDS"))

_proxy_raw = os.getenv("PROXY_URL", "").strip()
PROXY_URL: str | None = _proxy_raw or None


def _read_settings() -> dict:
    if SETTINGS_PATH.is_file():
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _save_settings() -> None:
    data = {
        "mod_channel_id": MOD_CHANNEL_ID,
        "alerts_mode": ALERTS_MODE,
        "muted_user_ids": sorted(MUTED_USER_IDS),
    }
    SETTINGS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


_saved = _read_settings()

MOD_CHANNEL_ID: int = (
    _saved["mod_channel_id"]
    if isinstance(_saved.get("mod_channel_id"), int)
    else _parse_int("MOD_CHANNEL_ID", _require_env("MOD_CHANNEL_ID"))
)

# Режимы уведомлений: "all" (с пингами), "silent" (карточки без пингов), "off" (полностью выключены)
ALERTS_MODE: str = _saved.get("alerts_mode") if _saved.get("alerts_mode") in ("all", "silent", "off") else "all"

# ID модераторов, которые временно отключили пинги лично для себя
MUTED_USER_IDS: set[int] = {
    int(uid) for uid in _saved.get("muted_user_ids", []) if isinstance(uid, int)
}

# Каналы (и их ветки), которые бот ПОЛНОСТЬЮ игнорирует
IGNORED_CHANNEL_IDS: set[int] = {
    MOD_CHANNEL_ID,
    1268710233467912303,
}

# ID ролей, сообщения которых бот ПОЛНОСТЬЮ игнорирует
IGNORED_ROLE_IDS: set[int] = {
    1268939285630025759,
}

# ID каналов, где РАЗРЕШЕНО публиковать ссылки на другие Discord-серверы
ALLOWED_INVITE_CHANNEL_IDS: set[int] = {
    # Впиши сюда ID разрешённых каналов через запятую, если понадобятся:
}


def set_mod_channel_id(new_channel_id: int) -> None:
    global MOD_CHANNEL_ID
    IGNORED_CHANNEL_IDS.discard(MOD_CHANNEL_ID)
    MOD_CHANNEL_ID = new_channel_id
    IGNORED_CHANNEL_IDS.add(new_channel_id)
    _save_settings()


def set_alerts_mode(new_mode: str) -> None:
    global ALERTS_MODE
    if new_mode in ("all", "silent", "off"):
        ALERTS_MODE = new_mode
        _save_settings()


def toggle_user_mute(user_id: int) -> bool:
    """Переключает личный мут пингов для модератора. Возвращает True, если пинги теперь отключены."""
    if user_id in MUTED_USER_IDS:
        MUTED_USER_IDS.remove(user_id)
        is_muted = False
    else:
        MUTED_USER_IDS.add(user_id)
        is_muted = True
    _save_settings()
    return is_muted


# --- Настройки фильтрации и экономии лимитов Groq API ---
MIN_MESSAGE_LENGTH: int = 3
COMMAND_PREFIXES: tuple[str, ...] = ("!", "?", ".", "-", "$", "%", "&")
BATCH_SIZE: int = 8
BATCH_TIMEOUT_SEC: int = 25
CONTEXT_HISTORY_SIZE: int = 10

# Двухуровневая система уведомлений:
LOG_ONLY_THRESHOLD: int = 3          # От 3 до 7 баллов: тихий отчёт в мод-канал БЕЗ пинга
PING_THRESHOLD: int = 8              # От 8 баллов и выше: громкий отчёт С ПИНГОМ модераторов
ALERT_COOLDOWN_SEC: int = 45

GROQ_MODELS: list[str] = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]

_PROMPT_TEMPLATE = """\
Ты — помощник модерации Discord. Ты не наказываешь участников и ничего не удаляешь.
Проверяй блок «НОВЫЕ СООБЩЕНИЯ», опираясь на «КОНТЕКСТ», «ID КАНАЛА» и ПРАВИЛА СЕРВЕРА.

Жёсткие правила анализа и калибровка баллов:
- Главный приоритет — пресекать реальные конфликты в зародыше (политику, травля, злобную агрессию, прямой рейджбайт).
- ЖЁСТКО РАЗЛИЧАЙ ШУТКИ И АГРЕССИЮ: дружеский стёб, детские присказки (типа «у кого-то боли»), локальные мемы, ирония и подколы без злобы, когда участники смеются и не злятся — ЭТО НЕ НАРУШЕНИЕ! Если хочется отметить такой момент для наблюдения, ставь строго 3–4 балла (НИКОГДА не 7 и не 8!).
- Обращай внимание на пометки [в ответ на @Ник: "..."] — оценивай тон ответа в контексте всего диалога.
- Если в реальном конфликте участвуют несколько человек — перечисли ВСЕХ участников (кто начал, кто подхватил) и включи в involved_message_ids ВСЕ их конфликтные сообщения.
- Опирайся только на правила сервера ниже. Учитывай исключения по ID канала из правил.
- Для правил 9 и 10 обязательно сохраняй пометку [ТРЕБУЕТСЯ РЕШЕНИЕ 2 МОДЕРАТОРОВ] в violated_rule.
- Жёсткая шкала confidence (от 1 до 10) — НЕ ЗАВЫШАЙ БАЛЛЫ:
  - 3–4: безобидная шутка, присказка, дружеский подкол или ирония без негатива (уйдёт в тихий лог без пинга).
  - 5–7: сомнительный спор, пассивная агрессия или неосознанная провокация, где ещё нет прямых оскорблений, но есть риск ссоры (уйдёт в тихий лог без пинга).
  - 8: явное нарушение, злобная травля, разжигание политического срача или серьёзная провокация (сработает ПИНГ модераторов).
  - 9–10: однозначное грубое нарушение (прямые матерные оскорбления личности, экстремизм, скам, доксинг, NSFW).

ФОРМАТ ОТВЕТА — СТРОГО ВАЛИДНЫЙ JSON БЕЗ MARKDOWN И ЛИШНЕГО ТЕКСТА:
{
  "incidents": [
    {
      "involved_message_ids": ["id1", "id2"],
      "violated_rule": "пункт из rules.txt",
      "conflict_stage": "Спорный момент (без пинга)" | "Зарождается (нужно остудить)" | "Активный конфликт" | "Прямое нарушение правила",
      "confidence": число от 3 до 10,
      "reason": "2-3 предложения на русском: кто с кем конфликтует/подкалывает, кто зачинщик и в чём суть",
      "suggested_punishment": "рекомендация для JuniperBot по каждому участнику (для 3-7 баллов — 'Наблюдение / Словесное предупреждение')"
    }
  ]
}
Если всё абсолютно мирно, верни строго: {"incidents": []}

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
