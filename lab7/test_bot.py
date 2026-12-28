"""Тесты бота без интернета: pytest test_bot.py

Сообщения проходят через настоящий Application со всеми обработчиками из bot.py.
Поддельные только края: сервер Telegram (FakeTelegram) и языковая модель (FakeLLM).
"""

import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from telegram import Update
from telegram.ext import Application
from telegram.request import BaseRequest

import bot
from model import LLMError, LLMService

TOKEN = "123456:SECRET-TOKEN"


class FakeTelegram(BaseRequest):
    """Вместо сервера Telegram: записывает запросы бота и отвечает, что всё в порядке."""

    def __init__(self):
        self.calls = []

    read_timeout = 1

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    async def do_request(self, url, method, request_data=None, **timeouts):
        name = url.rsplit("/", 1)[-1]
        params = request_data.parameters if request_data else {}
        self.calls.append((name, params))
        if name == "getMe":
            result = {"id": 1, "is_bot": True, "first_name": "Репетитор", "username": "test_bot"}
        elif name == "sendMessage":
            if len(params["text"]) > 4096:
                error = {"ok": False, "error_code": 400, "description": "message is too long"}
                return 400, json.dumps(error).encode()
            chat = {"id": params["chat_id"], "type": "private"}
            result = {"message_id": 1, "date": 0, "chat": chat, "text": params["text"]}
        else:
            result = True
        return 200, json.dumps({"ok": True, "result": result}).encode()

    def texts(self, chat_id=1):
        """Тексты, которые бот отправил в этот чат."""
        return [p["text"] for name, p in self.calls if name == "sendMessage" and p["chat_id"] == chat_id]


class FakeLLM:
    """Вместо модели. На сообщение «думай» отвечает только после разрешения."""

    def __init__(self, error=None, reply=None):
        self.calls = []
        self.error = error
        self.reply = reply
        self.may_finish = asyncio.Event()

    async def chat(self, message, history):
        self.calls.append((message, list(history)))
        # Настоящая модель никогда не отвечает мгновенно: даём сработать «печатает…».
        await asyncio.sleep(0)
        if message == "думай":
            # С пределом по времени: если бот заблокируется, тест упадёт, а не зависнет.
            await asyncio.wait_for(self.may_finish.wait(), timeout=5)
        if self.error:
            raise self.error
        return self.reply or f"Ответ на: {message}"


def update(text=None, chat_id=1, **content):
    """Апдейт в том виде, в котором его присылает Telegram."""
    message = {
        "message_id": 1,
        "date": 0,
        "chat": {"id": chat_id, "type": "private"},
        "from": {"id": chat_id, "is_bot": False, "first_name": "Аня"},
        **content,
    }
    if text is not None:
        message["text"] = text
        if text.startswith("/"):
            message["entities"] = [{"type": "bot_command", "offset": 0, "length": len(text)}]
    return {"update_id": 1, "message": message}


def make_application(telegram, llm):
    application = Application.builder().token(TOKEN).request(telegram).build()
    bot.add_handlers(application, llm)
    return application


def talk(llm, *updates):
    """Отправляет боту сообщения по одному, дожидаясь ответа на каждое."""

    async def scenario():
        telegram = FakeTelegram()
        application = make_application(telegram, llm)
        async with application:
            for data in updates:
                await application.start()
                await application.process_update(Update.de_json(data, application.bot))
                await application.stop()  # ждёт, пока закончат фоновые обработчики
        return telegram

    return asyncio.run(scenario())


# --- Команды и нетекстовые сообщения ---


def test_start_greets_by_name():
    llm = FakeLLM()
    texts = talk(llm, update("/start")).texts()
    assert len(texts) == 1
    assert "Привет, Аня!" in texts[0]
    assert llm.calls == []


def test_help_lists_all_commands():
    text = talk(FakeLLM(), update("/help")).texts()[0]
    for command in ("/start", "/help", "/reset"):
        assert command in text


def test_unknown_command_points_to_help():
    llm = FakeLLM()
    assert "/help" in talk(llm, update("/weather")).texts()[0]
    assert llm.calls == []


@pytest.mark.parametrize(
    "content",
    [
        {"photo": [{"file_id": "f", "file_unique_id": "u", "width": 1, "height": 1}], "caption": "что тут?"},
        {"voice": {"file_id": "f", "file_unique_id": "u", "duration": 1}},
        {"location": {"latitude": 1.0, "longitude": 2.0}},
    ],
    ids=["фото", "голосовое", "место"],
)
def test_not_text_gets_explanation(content):
    llm = FakeLLM()
    texts = talk(llm, update(**content)).texts()
    assert len(texts) == 1
    assert "только текст" in texts[0]
    assert llm.calls == []


def test_service_events_are_ignored():
    someone = {"id": 5, "is_bot": False, "first_name": "Боря"}
    assert talk(FakeLLM(), update(new_chat_members=[someone])).texts() == []


# --- Ответы модели и история ---


def test_bot_types_and_answers():
    telegram = talk(FakeLLM(), update("Что такое PCA?"))
    assert telegram.texts() == ["Ответ на: Что такое PCA?"]
    methods = [name for name, _ in telegram.calls]
    assert methods.index("sendChatAction") < methods.index("sendMessage")


def test_typing_is_repeated_while_model_thinks(monkeypatch):
    monkeypatch.setattr(bot, "TYPING_PERIOD", 0.01)

    async def scenario():
        telegram, llm = FakeTelegram(), FakeLLM()
        application = make_application(telegram, llm)
        async with application:
            await application.start()
            await application.process_update(Update.de_json(update("думай"), application.bot))
            await asyncio.sleep(0.2)
            llm.may_finish.set()
            await application.stop()
            count = [name for name, _ in telegram.calls].count("sendChatAction")
            await asyncio.sleep(0.05)
            # После ответа надпись больше не обновляется.
            assert [name for name, _ in telegram.calls].count("sendChatAction") == count
        return count

    assert asyncio.run(scenario()) > 1


def test_each_chat_has_its_own_history():
    llm = FakeLLM()
    talk(llm, update("раз", chat_id=1), update("чужой", chat_id=2), update("два", chat_id=1))
    assert llm.calls == [
        ("раз", []),
        ("чужой", []),
        ("два", [
            {"role": "user", "content": "раз"},
            {"role": "assistant", "content": "Ответ на: раз"},
        ]),
    ]


def test_history_is_limited():
    llm = FakeLLM()
    talk(llm, *[update(f"вопрос {n}") for n in range(bot.HISTORY_PAIRS + 3)])
    history = llm.calls[-1][1]
    assert len(history) == 2 * bot.HISTORY_PAIRS
    assert history[0] == {"role": "user", "content": "вопрос 2"}


def test_reset_clears_only_this_chat():
    llm = FakeLLM()
    talk(
        llm,
        update("раз", chat_id=1), update("раз", chat_id=2),
        update("/reset", chat_id=1),
        update("два", chat_id=1), update("два", chat_id=2),
    )
    assert llm.calls[-2] == ("два", [])
    assert len(llm.calls[-1][1]) == 2


def test_long_answer_is_split():
    answer = "\n".join(f"Строка {n} " + "слово " * 20 for n in range(100)).strip()
    assert len(answer) > 2 * 4096
    texts = talk(FakeLLM(reply=answer), update("расскажи всё")).texts()
    assert len(texts) > 2
    assert all(len(text) <= 4096 for text in texts)
    assert " ".join(texts).split() == answer.split()


@pytest.mark.parametrize(
    "text, parts",
    [
        ("коротко", ["коротко"]),
        ("1234567890", ["1234567890"]),
        ("первая\nвторая строка", ["первая", "вторая", "строка"]),
        ("одно два три", ["одно два", "три"]),
        ("def f():\n    x = 1", ["def f():", "    x = 1"]),
        ("а" * 25, ["а" * 10, "а" * 10, "а" * 5]),
    ],
)
def test_split_text(text, parts):
    assert bot.split_text(text, limit=10) == parts


# --- Несколько сообщений сразу ---


def test_slow_answer_does_not_block_other_chats():
    async def scenario():
        telegram, llm = FakeTelegram(), FakeLLM()
        application = make_application(telegram, llm)
        async with application:
            await application.start()
            # Здесь сообщения идут через очередь, как при настоящем опросе Telegram.
            await application.update_queue.put(Update.de_json(update("думай", 1), application.bot))
            await application.update_queue.put(Update.de_json(update("привет", 2), application.bot))
            for _ in range(500):
                if telegram.texts(2):
                    break
                await asyncio.sleep(0.01)
            before = telegram.texts(1), telegram.texts(2)
            llm.may_finish.set()
            await application.stop()
        assert before == ([], ["Ответ на: привет"])
        assert telegram.texts(1) == ["Ответ на: думай"]

    asyncio.run(scenario())


def fast_messages(*messages):
    """Все сообщения приходят, пока модель думает над первым."""

    async def scenario():
        telegram, llm = FakeTelegram(), FakeLLM()
        application = make_application(telegram, llm)
        async with application:
            await application.start()
            for text in messages:
                await application.process_update(Update.de_json(update(text), application.bot))
                await asyncio.sleep(0.01)
            llm.may_finish.set()
            await application.stop()
            await application.start()
            await application.process_update(Update.de_json(update("итог"), application.bot))
            await application.stop()
        return llm, telegram

    return asyncio.run(scenario())


def test_two_fast_messages_keep_order():
    llm, telegram = fast_messages("думай", "дальше")
    assert telegram.texts()[:2] == ["Ответ на: думай", "Ответ на: дальше"]
    assert llm.calls[1][1][-1] == {"role": "assistant", "content": "Ответ на: думай"}


def test_reset_works_while_model_thinks():
    llm, _ = fast_messages("думай", "/reset")
    assert llm.calls[-1] == ("итог", [])


def test_reset_forgets_messages_waiting_in_line():
    llm, telegram = fast_messages("думай", "дальше", "/reset")
    assert "Ответ на: дальше" in telegram.texts()
    assert llm.calls[-1] == ("итог", [])


# --- Ошибки ---


def test_model_error_is_polite_and_not_remembered():
    llm = FakeLLM(error=LLMError("Не могу сейчас связаться с моделью."))
    assert talk(llm, update("раз"), update("два")).texts() == ["Не могу сейчас связаться с моделью."] * 2
    assert llm.calls[1] == ("два", [])


def test_unexpected_error_does_not_stop_bot(caplog):
    llm = FakeLLM(error=ZeroDivisionError("внутренности бота"))
    texts = talk(llm, update("раз"), update("/help")).texts()
    assert "что-то сломалось" in texts[0]
    assert "внутренности" not in texts[0]
    assert "/reset" in texts[1]
    assert "внутренности бота" in caplog.text


def test_polling_error_without_message_is_only_logged(caplog):
    async def scenario():
        telegram = FakeTelegram()
        application = make_application(telegram, FakeLLM())
        async with application:
            await application.process_error(None, RuntimeError("обрыв связи"))
        return telegram

    assert asyncio.run(scenario()).texts() == []
    assert "обрыв связи" in caplog.text


# --- Запуск и журнал ---


def test_no_token_gives_clear_error():
    # Пустая переменная важнее файла .env, поэтому настоящий бот отсюда не запустится.
    result = subprocess.run(
        [sys.executable, str(Path(bot.__file__))],
        env={**os.environ, "TELEGRAM_BOT_TOKEN": "", "PYTHONIOENCODING": "utf-8"},
        capture_output=True, text=True, encoding="utf-8", timeout=60,
    )
    assert result.returncode == 1
    assert "TELEGRAM_BOT_TOKEN" in result.stderr
    assert "Traceback" not in result.stderr


def test_token_never_gets_into_log():
    bot.setup_logging(TOKEN)
    assert logging.getLogger("httpx").level == logging.WARNING
    record = logging.LogRecord("x", logging.ERROR, "", 0, "The token `%s` was rejected", (TOKEN,), None)
    line = bot.SafeFormatter(TOKEN).format(record)
    assert TOKEN not in line
    assert "<токен скрыт>" in line


def test_menu_contains_all_commands():
    async def scenario():
        telegram = FakeTelegram()
        application = make_application(telegram, FakeLLM())
        async with application:
            await bot.set_menu(application)
        return telegram.calls[-1]

    name, params = asyncio.run(scenario())
    assert name == "setMyCommands"
    assert [command["command"] for command in params["commands"]] == ["start", "help", "reset"]


# --- LLMService: вместо Ollama поднимаем крошечный сервер на своём компьютере ---


class FakeOllama(BaseHTTPRequestHandler):
    status = 200
    reply = "Привет!"
    received = None

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        FakeOllama.received = {"path": self.path, "body": json.loads(body), "headers": self.headers}
        answer = {"choices": [{"index": 0, "message": {"role": "assistant", "content": self.reply}}]}
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(answer).encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_ollama(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    # Короткий интервал опроса, чтобы сервер быстро останавливался после каждого теста.
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setattr(FakeOllama, "status", 200)
    monkeypatch.setattr(FakeOllama, "reply", "Привет!")
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("LLM_MODEL", "gpt://folder/yandexgpt-lite")
    monkeypatch.setenv("AI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.1")
    monkeypatch.setenv("LLM_MAX_TOKENS", "50")
    yield FakeOllama
    server.shutdown()
    server.server_close()


def ask_service(message="привет", history=()):
    return asyncio.run(LLMService().chat(message, history))


def test_service_sends_prompt_history_and_settings(fake_ollama):
    history = [{"role": "user", "content": "раз"}, {"role": "assistant", "content": "два"}]
    assert ask_service("три", history) == "Привет!"

    body = fake_ollama.received["body"]
    assert fake_ollama.received["path"] == "/v1/chat/completions"
    assert fake_ollama.received["headers"]["Authorization"] == "Bearer test-key"
    assert body["model"] == "gpt://folder/yandexgpt-lite"
    assert body["temperature"] == 0.1
    assert body["max_tokens"] == 50
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
    assert "репетитор" in body["messages"][0]["content"]


def test_long_history_is_cut_to_fit_context(fake_ollama, monkeypatch):
    # За вычетом ответа (50 токенов) в окне остаётся 6000 символов, из них около 1000 занимает промпт.
    monkeypatch.setenv("LLM_CONTEXT_TOKENS", "2050")
    history = []
    for n in range(4):
        history += [{"role": "user", "content": f"вопрос {n}"}, {"role": "assistant", "content": "я" * 2000}]
    ask_service("новый", history)

    sent = [m["content"] for m in fake_ollama.received["body"]["messages"]]
    # Поместились две последние пары: старые отбрасываем, свежие оставляем.
    assert [text for text in sent if text.startswith("вопрос")] == ["вопрос 2", "вопрос 3"]
    assert sent[-1] == "новый"


@pytest.mark.parametrize("status, text", [(401, "связаться"), (404, "связаться"), (429, "много вопросов"), (500, "связаться")])
def test_service_turns_http_errors_into_llm_error(fake_ollama, monkeypatch, status, text):
    monkeypatch.setattr(fake_ollama, "status", status)
    with pytest.raises(LLMError, match=text):
        ask_service()


def test_service_rejects_empty_answer(fake_ollama, monkeypatch):
    monkeypatch.setattr(fake_ollama, "reply", " \n ")
    with pytest.raises(LLMError, match="промолчала"):
        ask_service()


def test_service_explains_lost_connection(monkeypatch):
    # Порт 1 на обычном компьютере никто не слушает.
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:1/v1")
    with pytest.raises(LLMError, match="связаться"):
        ask_service()


def test_service_explains_timeout(monkeypatch):
    # Сокет принимает соединение, но никогда не отвечает.
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    service = LLMService()
    service.client = service.client.with_options(timeout=0.2)
    with pytest.raises(LLMError, match="не успел"):
        asyncio.run(service.chat("привет"))
    server.server_close()


def test_defaults_point_to_local_ollama(monkeypatch):
    for name in ("LLM_BASE_URL", "LLM_MODEL", "AI_API_KEY", "LLM_TEMPERATURE", "LLM_MAX_TOKENS", "LLM_CONTEXT_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    service = LLMService()
    assert str(service.client.base_url) == "http://localhost:11434/v1/"
    assert service.model == "gemma3:4b"
    assert service.context_tokens == 4096
