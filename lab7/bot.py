"""Telegram-бот «Карманный репетитор» по курсу «Введение в ИИ». Запуск: python bot.py"""

import asyncio
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ChatAction, MessageLimit
from telegram.error import InvalidToken, NetworkError, TelegramError
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from model import LLMError, LLMService

# Сколько последних пар «вопрос и ответ» бот помнит в каждом чате.
HISTORY_PAIRS = 6
# Telegram гасит надпись «печатает…» через 5 секунд, поэтому обновляем её чуть чаще.
TYPING_PERIOD = 4

COMMANDS = {
    "start": "познакомиться с ботом",
    "help": "показать подсказку",
    "reset": "забыть разговор и начать заново",
}

logger = logging.getLogger("bot")


# --- Команды ---


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        f"Привет, {update.effective_user.first_name}! Я карманный репетитор по курсу «Введение в ИИ».\n\n"
        "Пришли термин или вопрос, например «что такое переобучение?». Я объясню на простом примере "
        "и задам вопрос для самопроверки, а ты попробуй на него ответить.\n\n"
        "Подсказка: /help"
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    commands = "\n".join(f"/{name} - {what}" for name, what in COMMANDS.items())
    await update.effective_message.reply_text(
        f"Просто напиши вопрос обычным сообщением.\n\n{commands}\n\n"
        f"Я помню последние {HISTORY_PAIRS} вопросов этого чата, поэтому можно уточнять: "
        "«а пример попроще?». Я могу ошибаться, важное сверяй с лекциями."
    )


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    context.chat_data["history"] = []
    await update.effective_message.reply_text("Готово, начинаем с чистого листа. О чём поговорим?")


# --- Разговор с моделью ---


async def chat(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    # chat_data у каждого чата своя, поэтому чужие разговоры не смешиваются.
    # Замок нужен, чтобы два быстрых сообщения подряд обрабатывались по очереди:
    # второе должно увидеть в истории ответ на первое.
    lock = context.chat_data.setdefault("lock", asyncio.Lock())
    # Историю берём до очереди. /reset кладёт в chat_data новый список, и всё, что было
    # отправлено раньше, допишется в старый, а новая история останется пустой.
    history = context.chat_data.setdefault("history", [])
    async with lock:
        typing = asyncio.create_task(keep_typing(update.effective_chat))
        try:
            reply = await context.bot_data["llm"].chat(message.text, history)
        except LLMError as error:
            # В историю ошибка не попадает, иначе модель приняла бы её за свою реплику.
            logger.error("Модель не ответила: %r", error.__cause__ or error)
            await message.reply_text(str(error))
            return
        finally:
            typing.cancel()

        for part in split_text(reply):
            await message.reply_text(part)

        history.append({"role": "user", "content": message.text})
        history.append({"role": "assistant", "content": reply})
        del history[: -2 * HISTORY_PAIRS]


async def keep_typing(chat) -> None:
    """Показывает «печатает…», пока задачу не отменят."""
    while True:
        try:
            await chat.send_action(ChatAction.TYPING)
        except TelegramError as error:
            # Надпись нужна только для красоты, из-за неё ответ терять нельзя.
            logger.warning("Не удалось показать «печатает…»: %s", error)
        await asyncio.sleep(TYPING_PERIOD)


def split_text(text: str, limit: int = MessageLimit.MAX_TEXT_LENGTH) -> list[str]:
    """Делит длинный текст на части не длиннее limit: Telegram не примет больше 4096 символов."""
    parts = []
    while len(text) > limit:
        # Стараемся резать по концу строки, потом по пробелу. Если нет ни того,
        # ни другого, режем ровно по пределу.
        cut, separator = text.rfind("\n", 1, limit + 1), "\n"
        if cut == -1:
            cut, separator = text.rfind(" ", 1, limit + 1), " "
        if cut == -1:
            cut = limit
        parts.append(text[:cut])
        # Убираем только сам разделитель: отступ в начале строки может быть частью кода.
        text = text[cut:].lstrip(separator)
    if text:
        parts.append(text)
    return parts


# --- Всё остальное ---


async def not_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "Я понимаю только текст: ни картинки, ни голосовые, ни файлы открыть не могу. "
        "Напиши вопрос словами."
    )


async def unknown_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text("Такой команды нет. Список команд: /help")


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Сюда попадает всё, что не поймали обработчики. Бот при этом продолжает работать."""
    if not isinstance(update, Update):
        # Обрыв связи во время опроса сервера: библиотека сама повторит запрос.
        logger.warning("Сбой связи с Telegram: %s", context.error)
        return
    logger.error("Ошибка при обработке сообщения", exc_info=context.error)
    if update.effective_message:
        try:
            await update.effective_message.reply_text(
                "У меня что-то сломалось. Попробуй ещё раз, а если не поможет, отправь /reset."
            )
        except TelegramError as error:
            logger.error("Не удалось сообщить об ошибке: %s", error)


class SafeFormatter(logging.Formatter):
    """Вырезает токен из журнала: при неверном токене библиотека печатает его целиком."""

    def __init__(self, token: str):
        super().__init__("%(asctime)s %(levelname)s %(name)s: %(message)s")
        self.token = token

    def format(self, record: logging.LogRecord) -> str:
        return super().format(record).replace(self.token, "<токен скрыт>")


def setup_logging(token: str) -> None:
    console = logging.StreamHandler()
    console.setFormatter(SafeFormatter(token))
    logging.basicConfig(level=logging.INFO, handlers=[console])
    # На уровне INFO httpx пишет адрес каждого запроса, а в адресе Telegram стоит токен.
    logging.getLogger("httpx").setLevel(logging.WARNING)


def add_handlers(application: Application, llm: LLMService) -> None:
    application.bot_data["llm"] = llm
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("reset", reset))
    application.add_handler(MessageHandler(filters.COMMAND, unknown_command))
    # block=False: пока модель думает, бот берётся за следующие сообщения.
    # По умолчанию библиотека ждала бы конца обработчика, и все чаты стояли бы в очереди.
    application.add_handler(MessageHandler(filters.TEXT, chat, block=False))
    # Служебные события (кто-то вошёл в группу, закреплено сообщение) пропускаем молча.
    application.add_handler(MessageHandler(~filters.StatusUpdate.ALL, not_text))
    application.add_error_handler(on_error)


async def set_menu(application: Application) -> None:
    """Заполняет меню команд, которое Telegram показывает рядом с полем ввода."""
    await application.bot.set_my_commands(list(COMMANDS.items()))


def main() -> None:
    load_dotenv(Path(__file__).with_name(".env"))
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        sys.exit(
            "Не задан TELEGRAM_BOT_TOKEN. Получите токен у @BotFather и впишите его в файл .env, "
            "образец лежит в .env.example."
        )
    setup_logging(token)

    application = Application.builder().token(token).post_init(set_menu).build()
    add_handlers(application, LLMService())
    logger.info("Запускаю бота, остановить можно клавишами Ctrl+C")
    try:
        application.run_polling(allowed_updates=[Update.MESSAGE])
    except InvalidToken:
        sys.exit("Telegram не принял токен. Проверьте TELEGRAM_BOT_TOKEN в файле .env.")
    except NetworkError:
        sys.exit("Нет связи с api.telegram.org. Проверьте интернет или настройки прокси.")


if __name__ == "__main__":
    main()
