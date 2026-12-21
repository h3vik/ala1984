"""Точка входа: интенты, загрузка когов, синхронизация слэш-команд."""

from __future__ import annotations

import logging

import discord
from discord.ext import commands

from config import DISCORD_TOKEN

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("bot")


class ModerationBot(commands.Bot):
    def __init__(self) -> None:
        intents = discord.Intents.default()
        # Без Message Content Intent текст сообщений приходит пустым, и фильтр длины отсечёт всё.
        intents.message_content = True
        super().__init__(
            command_prefix=commands.when_mentioned,
            intents=intents,
            help_command=None,
        )

    async def setup_hook(self) -> None:
        await self.load_extension("cogs.moderation_watcher")
        try:
            synced = await self.tree.sync()
        except discord.HTTPException:
            # Репорты идут через on_message, поэтому сбой синхронизации не останавливает бота.
            logger.exception("Не удалось синхронизировать слэш-команды")
            return
        logger.info("Синхронизировано слэш-команд: %s", len(synced))

    async def on_ready(self) -> None:
        logger.info("Бот запущен как %s (id %s)", self.user, self.user.id if self.user else "?")


def main() -> None:
    ModerationBot().run(DISCORD_TOKEN, log_handler=None)


if __name__ == "__main__":
    main()
