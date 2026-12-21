"""Слушает чат, собирает серию сообщений конфликта, учитывает реплаи/рецидивы и уведомляет модераторов."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import discord
from discord import app_commands
from discord.ext import commands, tasks

import config
from services.ai_moderator import AIModerator, ContextMessage, ViolationIncident
from services.local_filter import check_instant_violation, has_urgent_triggers

logger = logging.getLogger(__name__)

_DESCRIPTION_LIMIT = 3800
_FIELD_LIMIT = 1024
_CONTEXT_LINE_LIMIT = 450
_RECIDIVISM_WINDOW_SEC = 1800

def _clip(text: str, limit: int) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned or "—"
    return cleaned[: limit - 1] + "…"

def _is_ignored_channel(channel: discord.abc.Messageable) -> bool:
    channel_id = getattr(channel, "id", None)
    if channel_id in config.IGNORED_CHANNEL_IDS:
        return True
    parent_id = getattr(channel, "parent_id", None)
    return parent_id in config.IGNORED_CHANNEL_IDS

def _is_ignored_member(author: discord.abc.User) -> bool:
    if not isinstance(author, discord.Member):
        return False
    if author.guild_permissions.manage_messages:
        return True
    if config.IGNORED_ROLE_IDS and any(role.id in config.IGNORED_ROLE_IDS for role in author.roles):
        return True
    return False

def _is_mod_admin(user: discord.abc.User) -> bool:
    if user.id in config.MOD_USER_IDS:
        return True
    return isinstance(user, discord.Member) and user.guild_permissions.administrator

def _is_bot_command(text: str) -> bool:
    return len(text) > 1 and text[0] in config.COMMAND_PREFIXES and text[1].isalpha()

class AlertControlView(discord.ui.View):
    """Постоянные кнопки управления уведомлениями под карточками отчётов."""

    def __init__(self) -> None:
        super().__init__(timeout=None)
        self._sync_button_labels()

    def _sync_button_labels(self) -> None:
        if config.ALERTS_MODE == "silent":
            self.toggle_silent_btn.label = "🔔 Вернуть пинги всем"
            self.toggle_silent_btn.style = discord.ButtonStyle.success
        else:
            self.toggle_silent_btn.label = "🔕 Тихий режим (без пингов)"
            self.toggle_silent_btn.style = discord.ButtonStyle.secondary

    @discord.ui.button(
        label="🔕 Тихий режим (без пингов)",
        style=discord.ButtonStyle.secondary,
        custom_id="mod_watcher:toggle_silent",
    )
    async def toggle_silent_btn(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        if not _is_mod_admin(interaction.user):
            await interaction.response.send_message("Кнопка доступна только модераторам.", ephemeral=True)
            return

        new_mode = "all" if config.ALERTS_MODE == "silent" else "silent"
        config.set_alerts_mode(new_mode)
        self._sync_button_labels()

        msg = (
            "🔕 **Тихий режим включён:** карточки продолжат приходить в канал, но **без пингов**."
            if new_mode == "silent"
            else "🔔 **Обычный режим включён:** бот снова будет **пинговать** при серьёзных нарушениях."
        )
        await interaction.response.edit_message(view=self)
        await interaction.followup.send(msg, ephemeral=True)

    @discord.ui.button(
        label="👤 Не пинговать меня",
        style=discord.ButtonStyle.secondary,
        custom_id="mod_watcher:toggle_personal_mute",
    )
    async def toggle_personal_mute_btn(self, interaction: discord.Interaction, button: discord.ui.Button) -> None:
        if not _is_mod_admin(interaction.user):
            await interaction.response.send_message("Кнопка доступна только модераторам.", ephemeral=True)
            return

        is_muted = config.toggle_user_mute(interaction.user.id)
        msg = (
            "🔇 Пинги **лично для тебя отключены** (второй модератор продолжит получать пинги). Нажми ещё раз или пропиши `/notifications`, чтобы вернуть."
            if is_muted
            else "🔊 Пинги **лично для тебя снова включены**!"
        )
        await interaction.response.send_message(msg, ephemeral=True)

@dataclass(frozen=True, slots=True)
class PastOffense:
    timestamp: float
    rule: str
    report_jump_url: str

@dataclass
class ChannelBuffer:
    history: deque[ContextMessage] = field(
        default_factory=lambda: deque(maxlen=config.CONTEXT_HISTORY_SIZE)
    )
    pending: list[discord.Message] = field(default_factory=list)
    first_pending_ts: float = 0.0
    last_alert_ts: float = 0.0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

class ModerationWatcher(commands.Cog):
    """Предфильтр сообщений, пакетный буфер контекста, память рецидивов и репорты в мод-канал."""

    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot
        self.ai = AIModerator(config.GROQ_API_KEYS, config.PROXY_URL)
        self._buffers: dict[int, ChannelBuffer] = {}
        self._local_filtered_count: int = 0
        self._reported_msg_ids: deque[str] = deque(maxlen=500)
        self._recent_offenses: dict[int, list[PastOffense]] = {}
        self.flush_batches_task.start()

    async def cog_load(self) -> None:
        # Регистрируем постоянные кнопки, чтобы они работали даже после перезапуска бота
        self.bot.add_view(AlertControlView())

    async def cog_unload(self) -> None:
        self.flush_batches_task.cancel()
        await self.ai.aclose()

    def _get_buffer(self, channel_id: int) -> ChannelBuffer:
        if channel_id not in self._buffers:
            self._buffers[channel_id] = ChannelBuffer()
        return self._buffers[channel_id]

    @staticmethod
    def _to_context_msg(message: discord.Message) -> ContextMessage:
        base_text = _clip(message.clean_content, _CONTEXT_LINE_LIMIT)

        if message.reference and isinstance(message.reference.resolved, discord.Message):
            ref_msg = message.reference.resolved
            ref_snippet = _clip(ref_msg.clean_content, 120)
            base_text = f'(в ответ на @{ref_msg.author.display_name}: "{ref_snippet}") {base_text}'

        return ContextMessage(
            message_id=message.id,
            author_name=message.author.display_name,
            author_id=message.author.id,
            text=base_text,
            jump_url=message.jump_url,
        )

    def _get_recent_offenses_for_users(self, user_ids: Sequence[int]) -> dict[int, list[PastOffense]]:
        now = time.monotonic()
        result: dict[int, list[PastOffense]] = {}
        for uid in user_ids:
            offenses = self._recent_offenses.get(uid)
            if not offenses:
                continue
            valid = [o for o in offenses if (now - o.timestamp) <= _RECIDIVISM_WINDOW_SEC]
            if valid:
                self._recent_offenses[uid] = valid
                result[uid] = valid
            else:
                self._recent_offenses.pop(uid, None)
        return result

    def _record_offenses(self, user_ids: Sequence[int], rule: str, report_jump_url: str) -> None:
        now = time.monotonic()
        for uid in user_ids:
            self._recent_offenses.setdefault(uid, []).append(
                PastOffense(timestamp=now, rule=rule, report_jump_url=report_jump_url)
            )

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        if not self._should_analyze(message):
            return

        text = message.clean_content.strip()

        if message.channel.id not in config.ALLOWED_INVITE_CHANNEL_IDS:
            instant = check_instant_violation(text)
            if instant is not None:
                self._local_filtered_count += 1
                ctx_msg = self._to_context_msg(message)
                incident = ViolationIncident(
                    involved_message_ids=[str(message.id)],
                    violated_rule=instant.violated_rule,
                    conflict_stage=instant.conflict_stage,
                    confidence=10,
                    reason=instant.reason,
                    suggested_punishment=instant.suggested_punishment,
                )
                await self._send_report(message.channel, message.created_at, [ctx_msg], incident)
                return

        buf = self._get_buffer(message.channel.id)
        async with buf.lock:
            if not buf.pending:
                buf.first_pending_ts = time.monotonic()
            buf.pending.append(message)
            should_flush = has_urgent_triggers(text) or len(buf.pending) >= config.BATCH_SIZE

        if should_flush:
            await self._process_channel_batch(message.channel.id, force=True)

    def _should_analyze(self, message: discord.Message) -> bool:
        if message.author.bot or message.guild is None:
            return False
        if _is_ignored_channel(message.channel):
            return False
        if _is_ignored_member(message.author):
            return False

        text = message.clean_content.strip()
        if _is_bot_command(text):
            return False
        if len(text) < config.MIN_MESSAGE_LENGTH:
            return False
        return sum(c.isalnum() for c in text) >= 2

    async def _process_channel_batch(self, channel_id: int, force: bool = False) -> None:
        buf = self._get_buffer(channel_id)
        async with buf.lock:
            if not buf.pending:
                return

            now = time.monotonic()
            pending_msgs = buf.pending[:]

            if (
                not force
                and len(pending_msgs) == 1
                and len(pending_msgs[0].clean_content.strip()) < 25
                and not has_urgent_triggers(pending_msgs[0].clean_content)
            ):
                buf.history.append(self._to_context_msg(pending_msgs[0]))
                buf.pending.clear()
                buf.first_pending_ts = 0.0
                return

            buf.pending.clear()
            buf.first_pending_ts = 0.0
            context_snapshot = list(buf.history)

        new_ctx_msgs = [self._to_context_msg(m) for m in pending_msgs]

        all_msgs_map: dict[str, ContextMessage] = {
            str(m.message_id): m for m in context_snapshot
        }
        for m in new_ctx_msgs:
            all_msgs_map[str(m.message_id)] = m

        incidents = await self.ai.analyze_batch(
            channel_id=channel_id,
            context=context_snapshot,
            new_messages=new_ctx_msgs,
        )

        async with buf.lock:
            for item in new_ctx_msgs:
                buf.history.append(item)

        reported_set = set(self._reported_msg_ids)

        for incident in incidents:
            if incident.confidence < config.LOG_ONLY_THRESHOLD:
                logger.info(
                    "Эпизод ниже порога лога: confidence=%s rule=%s",
                    incident.confidence,
                    incident.violated_rule,
                )
                continue

            involved_series: list[ContextMessage] = []
            seen_ids: set[str] = set()
            for raw_id in incident.involved_message_ids:
                clean_id = str(raw_id).strip()
                if clean_id in all_msgs_map and clean_id not in seen_ids and clean_id not in reported_set:
                    involved_series.append(all_msgs_map[clean_id])
                    seen_ids.add(clean_id)

            if not involved_series:
                involved_series = [m for m in new_ctx_msgs if str(m.message_id) not in reported_set]
                if not involved_series:
                    continue

            should_ping = incident.confidence >= config.PING_THRESHOLD
            is_critical = any(
                tag in incident.violated_rule.upper()
                for tag in ("ЭКСТРЕМИЗМ", "СКАМ", "ДОКСИНГ", "АМОРАЛЬНЫЙ")
            )

            if should_ping and not is_critical and (now - buf.last_alert_ts) < config.ALERT_COOLDOWN_SEC:
                should_ping = False

            if should_ping:
                buf.last_alert_ts = now

            target_channel = pending_msgs[-1].channel
            created_at = pending_msgs[-1].created_at
            await self._send_report(
                target_channel,
                created_at,
                involved_series,
                incident,
                with_ping=should_ping,
            )

    @tasks.loop(seconds=5)
    async def flush_batches_task(self) -> None:
        now = time.monotonic()
        for channel_id, buf in list(self._buffers.items()):
            if buf.pending and (now - buf.first_pending_ts) >= config.BATCH_TIMEOUT_SEC:
                await self._process_channel_batch(channel_id, force=False)

    @flush_batches_task.before_loop
    async def before_flush(self) -> None:
        await self.bot.wait_until_ready()

    async def _send_report(
        self,
        source_channel: discord.abc.Messageable,
        timestamp,
        series: list[ContextMessage],
        incident: ViolationIncident,
        with_ping: bool = True,
    ) -> None:
        # Если уведомления полностью выключены — не отправляем карточку в канал
        if config.ALERTS_MODE == "off":
            logger.info("Отчёт пропущен: уведомления выключены (ALERTS_MODE=off).")
            return

        if config.ALERTS_MODE == "silent":
            with_ping = False

        mod_channel = self.bot.get_channel(config.MOD_CHANNEL_ID)
        if mod_channel is None:
            try:
                mod_channel = await self.bot.fetch_channel(config.MOD_CHANNEL_ID)
            except discord.HTTPException:
                logger.exception("Не удалось найти мод-канал %s", config.MOD_CHANNEL_ID)
                return

        if not isinstance(mod_channel, discord.abc.Messageable):
            logger.error("MOD_CHANNEL_ID %s не является текстовым каналом", config.MOD_CHANNEL_ID)
            return

        unique_user_ids = list(dict.fromkeys(m.author_id for m in series))
        recent_offenses = self._get_recent_offenses_for_users(unique_user_ids)

        active_ping_ids = [uid for uid in config.MOD_USER_IDS if uid not in config.MUTED_USER_IDS]

        if with_ping and active_ping_ids:
            mentions = " ".join(f"<@{user_id}>" for user_id in active_ping_ids)
            allowed_mentions = discord.AllowedMentions(
                everyone=False,
                roles=False,
                users=[discord.Object(id=user_id) for user_id in active_ping_ids],
            )
        else:
            mentions = None
            allowed_mentions = discord.AllowedMentions.none()
            with_ping = False

        embed = self._build_embed(source_channel, timestamp, series, incident, recent_offenses, with_ping)

        try:
            sent_report = await mod_channel.send(
                content=mentions,
                embed=embed,
                allowed_mentions=allowed_mentions,
                view=AlertControlView(),
            )
        except discord.HTTPException:
            logger.exception("Не удалось отправить репорт по инциденту")
            return

        for m in series:
            self._reported_msg_ids.append(str(m.message_id))
        self._record_offenses(unique_user_ids, incident.violated_rule, sent_report.jump_url)

        logger.info(
            "Отчёт отправлен (пинг=%s): сообщений=%s rule=%s confidence=%s рецидив=%s",
            with_ping,
            len(series),
            incident.violated_rule,
            incident.confidence,
            bool(recent_offenses),
        )

    def _build_embed(
        self,
        source_channel: discord.abc.Messageable,
        timestamp,
        series: list[ContextMessage],
        incident: ViolationIncident,
        recent_offenses: dict[int, list[PastOffense]],
        with_ping: bool,
    ) -> discord.Embed:
        unique_authors: dict[int, str] = {}
        for msg in series:
            if msg.author_id not in unique_authors:
                unique_authors[msg.author_id] = msg.author_name

        participants_lines = []
        for uid in unique_authors:
            recidivism_tag = " — ⚠️ **рецидив!**" if uid in recent_offenses else ""
            participants_lines.append(f"• <@{uid}> (`{uid}`){recidivism_tag}")

        transcript_lines = [
            f"**{m.author_name}** ([перейти]({m.jump_url})):\n> {_clip(m.text, 350)}"
            for m in series
        ]
        transcript_block = _clip("\n\n".join(transcript_lines), _DESCRIPTION_LIMIT)

        if not with_ping:
            title = f"👀 Сомнительный момент / наблюдение ({len(series)} сообщ.)"
            color = discord.Color.light_grey()
        elif incident.confidence >= 9 or recent_offenses:
            title = f"🚨 Серьёзный конфликт / нарушение ({len(series)} сообщ.)"
            color = discord.Color.red()
        else:
            title = f"⚠️ Конфликт / серия нарушений ({len(series)} сообщ.)"
            color = discord.Color.orange()

        embed = discord.Embed(
            title=title,
            description=transcript_block,
            color=color,
            timestamp=timestamp,
        )
        embed.add_field(
            name=f"Участники ({len(unique_authors)})",
            value=_clip("\n".join(participants_lines), _FIELD_LIMIT),
            inline=False,
        )

        if recent_offenses:
            now = time.monotonic()
            history_lines = []
            for uid, offenses in recent_offenses.items():
                for off in offenses[-3:]:
                    mins_ago = max(1, int((now - off.timestamp) // 60))
                    history_lines.append(
                        f"• <@{uid}>: **{off.rule}** ({mins_ago} мин. назад) — [прошлый репорт]({off.report_jump_url})"
                    )
            embed.add_field(
                name="🔁 Недавние нарушения (повторный эпизод)",
                value=_clip("\n".join(history_lines), _FIELD_LIMIT),
                inline=False,
            )

        channel_label = getattr(source_channel, "mention", None) or f"`{source_channel.id}`"
        embed.add_field(name="Канал", value=channel_label, inline=True)
        embed.add_field(name="Уверенность ИИ", value=f"{incident.confidence}/10", inline=True)
        embed.add_field(name="Стадия", value=_clip(incident.conflict_stage, _FIELD_LIMIT), inline=True)
        embed.add_field(name="Нарушенный пункт", value=_clip(incident.violated_rule, _FIELD_LIMIT), inline=False)
        embed.add_field(name="Разбор ситуации (кто с кем)", value=_clip(incident.reason, _FIELD_LIMIT), inline=False)
        embed.add_field(
            name="Рекомендация для JuniperBot",
            value=_clip(incident.suggested_punishment, _FIELD_LIMIT),
            inline=False,
        )
        embed.add_field(
            name="Начало серии",
            value=f"[Перейти к первому сообщению]({series[0].jump_url})",
            inline=False,
        )
        footer_note = (
            "Отправлено без пинга."
            if not with_ping
            else "Наказание автоматически не выдано. Решение принимает модератор в JuniperBot."
        )
        embed.set_footer(text=footer_note)
        return embed

    @app_commands.command(name="notifications", description="Управление уведомлениями и пингами модерации")
    @app_commands.describe(mode="Выберите режим работы уведомлений")
    @app_commands.choices(
        mode=[
            app_commands.Choice(name="🔔 Включить всё (карточки + пинги)", value="all"),
            app_commands.Choice(name="🔕 Тихий режим (карточки без пингов)", value="silent"),
            app_commands.Choice(name="⏸️ Полностью выключить отчёты", value="off"),
            app_commands.Choice(name="👤 Вкл/Выкл пинги лично для меня", value="personal"),
        ]
    )
    @app_commands.guild_only()
    async def notifications(self, interaction: discord.Interaction, mode: app_commands.Choice[str]) -> None:
        if not _is_mod_admin(interaction.user):
            await interaction.response.send_message(
                "Команда доступна только администраторам и модераторам из MOD_USER_IDS.",
                ephemeral=True,
            )
            return

        val = mode.value
        if val == "personal":
            is_muted = config.toggle_user_mute(interaction.user.id)
            text = (
                "🔇 Личные пинги **отключены** (карточки продолжат приходить, но без упоминания тебя)."
                if is_muted
                else "🔊 Личные пинги **включены**!"
            )
        else:
            config.set_alerts_mode(val)
            labels = {
                "all": "🔔 Режим уведомлений: **Включено всё** (тихие логи от 3 баллов + пинги от 7 баллов).",
                "silent": "🔕 Режим уведомлений: **Тихий режим** (все отчёты приходят без пингов).",
                "off": "⏸️ Режим уведомлений: **Полностью выключены** (бот продолжает следить за чатом, но не шлёт карточки в канал).",
            }
            text = labels[val]

        await interaction.response.send_message(text, ephemeral=True)

    @app_commands.command(name="api_limits", description="Показать расход запросов и статус ключей Groq API")
    @app_commands.guild_only()
    async def api_limits(self, interaction: discord.Interaction) -> None:
        if not _is_mod_admin(interaction.user):
            await interaction.response.send_message(
                "Команда доступна только администраторам и модераторам из MOD_USER_IDS.",
                ephemeral=True,
            )
            return

        report = self.ai.get_usage_report()
        total_rpd = sum(k["rpd"] for k in report["keys"])
        total_limit_rpd = report["est_rpd_limit"] * len(report["keys"])

        status_text = (
            f"⏸️ Пауза после лимита 429: ещё **{report['backoff_seconds_left']} сек.**"
            if report["backoff_seconds_left"] > 0
            else "🟢 Активен и анализирует чат"
        )

        embed = discord.Embed(
            title="📊 Статус и лимиты Groq API",
            description=f"**Состояние:** {status_text}\n**Модели:** `{' → '.join(report['models'])}`",
            color=discord.Color.yellow() if report["backoff_seconds_left"] > 0 else discord.Color.green(),
        )

        for k in report["keys"]:
            if k["is_invalid"]:
                badge = "❌ Недействителен (401/403)"
            elif k["is_active"]:
                badge = "✅ Активный сейчас"
            else:
                badge = "💤 В резерве"

            embed.add_field(
                name=f"Ключ #{k['index']} (`{k['suffix']}`) — {badge}",
                value=(
                    f"• В минуту (RPM): **{k['rpm']}** / ~{report['est_rpm_limit']}\n"
                    f"• За сутки UTC (RPD): **{k['rpd']}** / ~{report['est_rpd_limit']}\n"
                    f"• Ошибок лимита (429): **{k['errors_429']}**"
                ),
                inline=False,
            )

        embed.add_field(
            name="Общая статистика за сессию",
            value=(
                f"• Суммарно запросов в ИИ за сутки: **{total_rpd}** / ~{total_limit_rpd}\n"
                f"• Поймано локально (сэкономлено запросов): **{self._local_filtered_count}**"
            ),
            inline=False,
        )
        embed.set_footer(text="Счётчик ведётся с момента запуска бота. Сброс суточных квот Groq происходит в 00:00 UTC (03:00 МСК).")
        await interaction.response.send_message(embed=embed, ephemeral=True)

    @app_commands.command(name="set_mod_channel", description="Выбрать канал для отправки уведомлений модерации")
    @app_commands.describe(channel="Текстовый канал, куда бот будет слать репорты")
    @app_commands.guild_only()
    async def set_mod_channel(self, interaction: discord.Interaction, channel: discord.TextChannel) -> None:
        if not _is_mod_admin(interaction.user):
            await interaction.response.send_message(
                "Команда доступна только администраторам и модераторам из MOD_USER_IDS.",
                ephemeral=True,
            )
            return

        config.set_mod_channel_id(channel.id)
        logger.info("Канал уведомлений изменён на %s (%s) пользователем %s", channel.name, channel.id, interaction.user.id)
        await interaction.response.send_message(
            f"✅ Канал для уведомлений модерации установлен: {channel.mention} (сохранено в `settings.json`).",
            ephemeral=True,
        )

    @app_commands.command(name="reload_rules", description="Перечитать rules.txt без перезапуска бота")
    @app_commands.guild_only()
    async def reload_rules(self, interaction: discord.Interaction) -> None:
        if not _is_mod_admin(interaction.user):
            await interaction.response.send_message(
                "Команда доступна только администраторам и модераторам из MOD_USER_IDS.",
                ephemeral=True,
            )
            return

        try:
            config.load_rules()
        except (OSError, ValueError) as exc:
            logger.exception("Не удалось перечитать rules.txt")
            await interaction.response.send_message(f"Не удалось перечитать правила: {exc}", ephemeral=True)
            return

        await interaction.response.send_message(
            "Правила перечитаны из `rules.txt`. Новые проверки уже используют этот текст.",
            ephemeral=True,
        )

async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(ModerationWatcher(bot))
