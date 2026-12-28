"""Контроллер в MVC: принимает запросы браузера, зовёт модель и отдаёт страницу или JSON."""

import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

from models import ChatHistory, LLMError, LLMService, db

# Сколько последних пар «вопрос и ответ» модель видит как контекст. Больше не значит
# лучше: длинная история замедляет ответ. Если пары не поместятся в окно модели,
# LLMService отбросит самые старые.
HISTORY_PAIRS = 5
MAX_MESSAGE_LENGTH = 4000

# Полный путь, а не просто chat.db: иначе место файла зависело бы от того, из какой
# папки запустили программу, и история каждый раз «терялась» бы.
DATABASE_URI = f"sqlite:///{Path(__file__).resolve().with_name('chat.db')}"

# Если файла .env нет, ничего страшного: сработают настройки по умолчанию.
load_dotenv(Path(__file__).with_name(".env"))


def create_app(database_uri=DATABASE_URI, llm=None):
    """Собирает приложение. Тесты передают сюда временную базу и поддельную модель."""
    app = Flask(__name__)
    app.config["SQLALCHEMY_DATABASE_URI"] = database_uri
    db.init_app(app)
    with app.app_context():
        db.create_all()
    llm = llm or LLMService()

    @app.get("/")
    def home():
        chat_history = db.session.scalars(db.select(ChatHistory).order_by(ChatHistory.id)).all()
        return render_template(
            "index.html", chat_history=chat_history, max_length=MAX_MESSAGE_LENGTH
        )

    @app.post("/chat")
    def chat():
        # silent=True: вместо стандартной HTML-страницы с ошибкой вернём свой JSON.
        data = request.get_json(silent=True)
        message = data.get("message") if isinstance(data, dict) else None
        if not isinstance(message, str):
            return jsonify(error='Нужен JSON вида {"message": "текст вопроса"}.'), 400
        # Половинку эмодзи (непарный суррогат) нельзя сохранить в базу, меняем её на «?».
        message = message.encode("utf-8", "replace").decode("utf-8").strip()
        if not message:
            return jsonify(error="Вопрос пустой. Напишите хотя бы пару слов."), 400
        if len(message) > MAX_MESSAGE_LENGTH:
            return jsonify(
                error=f"Вопрос слишком длинный: {len(message)} символов, "
                f"а можно не больше {MAX_MESSAGE_LENGTH}."
            ), 413

        try:
            reply = llm.chat(message, ChatHistory.last_messages(HISTORY_PAIRS))
        except LLMError as error:
            # В базу ничего не пишем: иначе текст ошибки попал бы в контекст
            # следующего вопроса так, будто его сказала сама модель.
            app.logger.error("Модель не ответила: %r", error.__cause__ or error)
            return jsonify(error=str(error)), error.status

        db.session.add(ChatHistory(user_message=message, llm_reply=reply))
        db.session.commit()
        return jsonify(reply=reply)

    @app.delete("/history")
    def clear_history():
        db.session.execute(db.delete(ChatHistory))
        db.session.commit()
        return "", 204

    return app


if __name__ == "__main__":
    # Режим отладки включается только явно: его консоль в браузере
    # позволяет выполнить на компьютере любой код.
    create_app().run(
        host="127.0.0.1",
        port=int(os.getenv("PORT") or 5000),
        debug=os.getenv("FLASK_DEBUG") == "1",
    )
