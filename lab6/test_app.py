"""Тесты веб-приложения. Настоящая модель и интернет не нужны: pytest test_app.py"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app import HISTORY_PAIRS, MAX_MESSAGE_LENGTH, create_app
from models import LLMError, LLMService


class FakeLLM:
    """Вместо модели: запоминает, что ей передали, и отвечает «Ответ на: ...»."""

    def __init__(self):
        self.calls = []
        self.error = None

    def chat(self, message, history):
        self.calls.append((message, history))
        if self.error:
            raise self.error
        return f"Ответ на: {message}"


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def database_uri(tmp_path):
    return f"sqlite:///{tmp_path / 'test.db'}"


@pytest.fixture
def client(database_uri, llm):
    return create_app(database_uri, llm).test_client()


def ask(client, message):
    return client.post("/chat", json={"message": message})


def page(client):
    return client.get("/").get_data(as_text=True)


# --- Страница и история ---


def test_empty_page_suggests_questions(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Здесь пока пусто" in response.get_data(as_text=True)


def test_static_files_exist(client):
    for name in ("style.css", "script.js", "logo.png"):
        assert client.get(f"/static/{name}").status_code == 200


def test_answer_is_returned_and_saved(client):
    response = ask(client, "  Что такое регрессия?  ")
    assert response.status_code == 200
    assert response.json == {"reply": "Ответ на: Что такое регрессия?"}
    assert "Ответ на: Что такое регрессия?" in page(client)


def test_history_survives_restart(client, database_uri, llm):
    ask(client, "Вопрос до перезапуска")
    restarted = create_app(database_uri, llm).test_client()
    assert "Вопрос до перезапуска" in page(restarted)
    # Контекст тоже берётся из базы, а не из памяти процесса.
    ask(restarted, "Вопрос после перезапуска")
    assert llm.calls[-1][1][0] == {"role": "user", "content": "Вопрос до перезапуска"}


def test_model_gets_only_last_pairs_in_order(client, llm):
    for number in range(HISTORY_PAIRS + 2):
        ask(client, f"вопрос {number}")
    ask(client, "последний")

    history = llm.calls[-1][1]
    assert len(history) == HISTORY_PAIRS * 2
    assert history[0] == {"role": "user", "content": "вопрос 2"}
    assert history[1] == {"role": "assistant", "content": "Ответ на: вопрос 2"}
    assert history[-1]["content"] == f"Ответ на: вопрос {HISTORY_PAIRS + 1}"


def test_clear_history(client, llm):
    ask(client, "Секретный вопрос")
    assert client.delete("/history").status_code == 204
    assert "Секретный вопрос" not in page(client)
    ask(client, "Новый вопрос")
    assert llm.calls[-1][1] == []


def test_html_in_messages_is_escaped(client):
    ask(client, "<script>alert(1)</script>")
    html = page(client)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


# --- Проверка ввода ---


@pytest.mark.parametrize("message", ["", "  \n "])
def test_empty_message_is_rejected(client, llm, message):
    response = ask(client, message)
    assert response.status_code == 400
    assert "пустой" in response.json["error"]
    assert llm.calls == []


@pytest.mark.parametrize("body", ["это не JSON", "[1, 2]", "{}", '{"message": 42}', "null"])
def test_wrong_json_is_rejected(client, llm, body):
    response = client.post("/chat", data=body, content_type="application/json")
    assert response.status_code == 400
    assert "JSON" in response.json["error"]
    assert llm.calls == []


def test_broken_emoji_does_not_break_app(client):
    # Половинка эмодзи: в JSON такое возможно, а сохранить её в базу нельзя.
    response = client.post("/chat", data=r'{"message": "привет \ud83d"}', content_type="application/json")
    assert response.status_code == 200
    assert "привет ?" in page(client)


def test_message_length_limit(client):
    assert ask(client, "я" * MAX_MESSAGE_LENGTH).status_code == 200
    response = ask(client, "я" * (MAX_MESSAGE_LENGTH + 1))
    assert response.status_code == 413
    assert "слишком длинный" in response.json["error"]


# --- Ошибки модели ---


def test_model_error_is_shown_but_not_saved(client, llm):
    llm.error = LLMError("Нет связи с моделью.", 503)
    response = ask(client, "Есть кто живой?")
    assert response.status_code == 503
    assert response.json == {"error": "Нет связи с моделью."}
    assert "Есть кто живой?" not in page(client)

    llm.error = None
    ask(client, "А теперь?")
    assert llm.calls[-1][1] == []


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
    monkeypatch.setenv("LLM_TEMPERATURE", "0.7")
    monkeypatch.setenv("LLM_MAX_TOKENS", "100")
    yield FakeOllama
    server.shutdown()
    server.server_close()


def test_service_sends_prompt_history_and_settings(fake_ollama):
    history = [{"role": "user", "content": "раз"}, {"role": "assistant", "content": "два"}]
    service = LLMService()
    assert service.chat("три", history) == "Привет!"

    body = fake_ollama.received["body"]
    assert fake_ollama.received["path"] == "/v1/chat/completions"
    assert fake_ollama.received["headers"]["Authorization"] == "Bearer test-key"
    assert body["model"] == "gpt://folder/yandexgpt-lite"
    assert body["temperature"] == 0.7
    assert body["max_tokens"] == 100
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
    assert body["messages"][0]["content"] == service.system_prompt
    assert body["messages"][-1]["content"] == "три"


def test_long_history_is_cut_to_fit_context(fake_ollama, monkeypatch):
    # За вычетом ответа (100 токенов) в окне остаётся 6000 символов, из них около 1000 занимает промпт.
    monkeypatch.setenv("LLM_CONTEXT_TOKENS", "2100")
    history = []
    for n in range(4):
        history += [{"role": "user", "content": f"вопрос {n}"}, {"role": "assistant", "content": "я" * 2000}]
    LLMService().chat("новый", history)

    sent = [m["content"] for m in fake_ollama.received["body"]["messages"]]
    # Поместились две последние пары: старые отбрасываем, свежие оставляем.
    assert [text for text in sent if text.startswith("вопрос")] == ["вопрос 2", "вопрос 3"]
    assert sent[-1] == "новый"


@pytest.mark.parametrize(
    "model_status, our_status, hint",
    [
        (401, 502, "AI_API_KEY"),
        (403, 502, "AI_API_KEY"),
        (404, 502, "LLM_BASE_URL"),
        (429, 503, "слишком много запросов"),
        (500, 502, "вернула ошибку"),
    ],
)
def test_service_explains_http_errors(fake_ollama, monkeypatch, model_status, our_status, hint):
    monkeypatch.setattr(fake_ollama, "status", model_status)
    with pytest.raises(LLMError, match=hint) as caught:
        LLMService().chat("привет")
    assert caught.value.status == our_status


def test_service_rejects_empty_answer(fake_ollama, monkeypatch):
    monkeypatch.setattr(fake_ollama, "reply", "  ")
    with pytest.raises(LLMError, match="пустой ответ"):
        LLMService().chat("привет")


def test_service_explains_lost_connection(fake_ollama, monkeypatch):
    # Порт 1 на обычном компьютере никто не слушает.
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:1/v1")
    with pytest.raises(LLMError, match="Нет связи") as caught:
        LLMService().chat("привет")
    assert caught.value.status == 503


def test_service_explains_timeout(monkeypatch):
    # Сокет принимает соединение, но никогда не отвечает.
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    service = LLMService()
    service.client = service.client.with_options(timeout=0.2)
    with pytest.raises(LLMError, match="не успела") as caught:
        service.chat("привет")
    assert caught.value.status == 504
    server.server_close()


def test_defaults_point_to_local_ollama(monkeypatch):
    for name in ("LLM_BASE_URL", "LLM_MODEL", "AI_API_KEY", "LLM_TEMPERATURE", "LLM_MAX_TOKENS", "LLM_CONTEXT_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    service = LLMService()
    assert str(service.client.base_url) == "http://localhost:11434/v1/"
    assert service.model == "gemma3:4b"
    assert service.context_tokens == 4096
