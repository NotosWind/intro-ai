"""Модель в MVC: таблица с историей чата и клиент языковой модели."""

import os
from pathlib import Path

import openai
from flask_sqlalchemy import SQLAlchemy

PROMPT_FILE = Path(__file__).parent / "prompts" / "system.txt"
# Сколько символов приходится на токен. У gemma3 на русском тексте выходит около 3,8,
# берём с запасом: лучше забыть старую реплику, чем получить оборванный ответ.
CHARS_PER_TOKEN = 3

db = SQLAlchemy()


class ChatHistory(db.Model):
    """Одна строка таблицы: вопрос пользователя и ответ модели на него."""

    id = db.Column(db.Integer, primary_key=True)
    user_message = db.Column(db.Text, nullable=False)
    llm_reply = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, server_default=db.func.now())

    @classmethod
    def last_messages(cls, pairs):
        """Последние пары «вопрос и ответ» в том виде, в котором их ждёт API модели."""
        # Сортируем по id, а не по времени: в SQLite время хранится с точностью
        # до секунды, и порядок быстрых сообщений мог бы перепутаться.
        newest_first = db.select(cls).order_by(cls.id.desc()).limit(pairs)
        messages = []
        for entry in reversed(db.session.scalars(newest_first).all()):
            messages.append({"role": "user", "content": entry.user_message})
            messages.append({"role": "assistant", "content": entry.llm_reply})
        return messages


class LLMError(Exception):
    """Модель не ответила. Текст увидит пользователь, status станет HTTP-кодом."""

    def __init__(self, text, status=502):
        super().__init__(text)
        self.status = status


class LLMService:
    """Клиент для любого сервера с OpenAI-совместимым API: Ollama, YandexGPT и других.

    Настройки берутся из переменных окружения. Без них используется локальная Ollama.
    """

    def __init__(self):
        self.system_prompt = PROMPT_FILE.read_text(encoding="utf-8")
        self.model = os.getenv("LLM_MODEL") or "gemma3:4b"
        self.temperature = float(os.getenv("LLM_TEMPERATURE") or 0.3)
        self.max_tokens = int(os.getenv("LLM_MAX_TOKENS") or 1024)
        # Окно контекста: сюда должны поместиться промпт, история, вопрос и ответ.
        self.context_tokens = int(os.getenv("LLM_CONTEXT_TOKENS") or 4096)
        self.client = openai.OpenAI(
            base_url=os.getenv("LLM_BASE_URL") or "http://localhost:11434/v1",
            # Ollama ключ не проверяет, но без него клиент не создаётся.
            api_key=os.getenv("AI_API_KEY") or "ollama",
            # Локальная модель на слабом компьютере может думать больше минуты.
            timeout=120,
            # Иначе при зависшей модели клиент молча ждал бы 120 секунд трижды.
            max_retries=0,
        )

    def fit_history(self, message, history):
        """Оставляет последние пары, которые помещаются в окно вместе с вопросом и ответом.

        Иначе Ollama молча выбросит начало разговора или оборвёт ответ раньше времени.
        """
        free = (self.context_tokens - self.max_tokens) * CHARS_PER_TOKEN
        free -= len(self.system_prompt) + len(message)
        start = len(history)
        while start > 0:
            question, reply = history[start - 2 : start]
            free -= len(question["content"]) + len(reply["content"])
            if free < 0:
                break
            start -= 2
        return history[start:]

    def chat(self, message, history=()):
        """Отправляет вопрос вместе с предыдущими репликами и возвращает текст ответа."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            *self.fit_history(message, history),
            {"role": "user", "content": message},
        ]
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        # APITimeoutError - частный случай APIConnectionError, поэтому стоит первым.
        except openai.APITimeoutError as error:
            raise LLMError(
                "Модель не успела ответить. Попробуйте ещё раз или задайте вопрос короче.", 504
            ) from error
        except openai.APIConnectionError as error:
            raise LLMError(
                "Нет связи с моделью. Если вы работаете с Ollama, проверьте, что она запущена.", 503
            ) from error
        except (openai.AuthenticationError, openai.PermissionDeniedError) as error:
            raise LLMError(
                "Сервис модели не принял ключ. Проверьте AI_API_KEY в файле .env."
            ) from error
        except openai.NotFoundError as error:
            raise LLMError(
                f"Модель «{self.model}» не найдена. Для Ollama её нужно сначала скачать командой "
                "ollama pull. Если она скачана, проверьте LLM_MODEL и LLM_BASE_URL в файле .env: "
                "адрес должен заканчиваться на /v1."
            ) from error
        except openai.RateLimitError as error:
            raise LLMError(
                "Сервис модели получил слишком много запросов. Подождите минуту и повторите.", 503
            ) from error
        except openai.OpenAIError as error:
            raise LLMError(
                "Модель вернула ошибку. Подробности записаны в журнале сервера."
            ) from error

        reply = (response.choices[0].message.content or "").strip() if response.choices else ""
        if not reply:
            raise LLMError("Модель вернула пустой ответ. Попробуйте переформулировать вопрос.")
        return reply
