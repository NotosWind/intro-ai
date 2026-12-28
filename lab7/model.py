"""Языковая модель: загрузка настроек, запрос и понятные ошибки."""

import os
from pathlib import Path

import openai

PROMPT_FILE = Path(__file__).parent / "prompts" / "system.txt"
# Сколько символов приходится на токен. У gemma3 на русском тексте выходит около 3,8,
# берём с запасом: лучше забыть старую реплику, чем получить оборванный ответ.
CHARS_PER_TOKEN = 3


class LLMError(Exception):
    """Модель не ответила. Текст ошибки увидит пользователь, подробности уйдут в журнал."""


class LLMService:
    """Клиент для любого сервера с OpenAI-совместимым API: Ollama, YandexGPT и других.

    Настройки берутся из переменных окружения. Без них используется локальная Ollama.
    """

    def __init__(self):
        self.system_prompt = PROMPT_FILE.read_text(encoding="utf-8")
        self.model = os.getenv("LLM_MODEL") or "gemma3:4b"
        self.temperature = float(os.getenv("LLM_TEMPERATURE") or 0.5)
        self.max_tokens = int(os.getenv("LLM_MAX_TOKENS") or 700)
        # Окно контекста: сюда должны поместиться промпт, история, вопрос и ответ.
        self.context_tokens = int(os.getenv("LLM_CONTEXT_TOKENS") or 4096)
        # Клиент асинхронный: пока модель думает над одним вопросом,
        # бот продолжает принимать сообщения из других чатов.
        self.client = openai.AsyncOpenAI(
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

    async def chat(self, message, history=()):
        """Отправляет вопрос вместе с предыдущими репликами и возвращает текст ответа."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            *self.fit_history(message, history),
            {"role": "user", "content": message},
        ]
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        # APITimeoutError - частный случай APIConnectionError, поэтому стоит первым.
        except openai.APITimeoutError as error:
            raise LLMError(
                "Я слишком долго думал и не успел. Повтори вопрос или сделай его короче."
            ) from error
        except openai.RateLimitError as error:
            raise LLMError("Сейчас слишком много вопросов сразу. Подожди минуту и повтори.") from error
        except openai.OpenAIError as error:
            # Неверный ключ, нет такой модели, сервер выключен: пользователь Telegram
            # этого не исправит, поэтому причину пишем только в журнал для владельца бота.
            raise LLMError(
                "Не могу сейчас связаться с моделью. Попробуй ещё раз через пару минут."
            ) from error

        reply = (response.choices[0].message.content or "").strip() if response.choices else ""
        if not reply:
            raise LLMError("Модель промолчала. Попробуй спросить другими словами.")
        return reply
