const form = document.getElementById("chat-form");
const input = document.getElementById("user-input");
const sendButton = document.getElementById("send");
const clearButton = document.getElementById("clear");
const chat = document.getElementById("chat");
const emptyState = document.getElementById("empty");
const errorBox = document.getElementById("error");

let busy = false;

function addTurn(role, text) {
  const turn = document.createElement("div");
  turn.className = `turn ${role}`;

  const who = document.createElement("span");
  who.className = "who";
  who.textContent = role === "user" ? "Вы" : "Помощник";

  const body = document.createElement("p");
  body.className = "text";
  // Только textContent: через innerHTML тег <img onerror=...> из сообщения
  // или из ответа модели выполнился бы как код страницы.
  body.textContent = text;

  turn.append(who, body);
  chat.append(turn);
  return { turn, body };
}

function setBusy(value) {
  busy = value;
  sendButton.disabled = value;
  clearButton.disabled = value;
  input.readOnly = value;
}

function showError(text) {
  errorBox.textContent = text;
  errorBox.hidden = !text;
}

// Пустой экран и кнопка очистки зависят от одного и того же: есть ли переписка.
function updateEmptyState() {
  const isEmpty = chat.childElementCount === 0;
  emptyState.hidden = !isEmpty;
  clearButton.hidden = isEmpty;
}

function scrollToEnd() {
  window.scrollTo(0, document.documentElement.scrollHeight);
}

// Возвращает JSON с сервера или бросает ошибку с текстом, который можно показать.
async function send(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("Приложение не отвечает. Проверьте, что app.py запущен.");
  }
  // При сбое самого Flask придёт HTML, поэтому неудачный разбор не считаем концом света.
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || `Сервер вернул ошибку ${response.status}. Подробности в терминале с app.py.`);
  }
  return data;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = input.value.trim();
  if (!message || busy) return;

  setBusy(true);
  showError("");
  const question = addTurn("user", message);
  const answer = addTurn("assistant", "Думаю над ответом, это может занять до минуты");
  answer.turn.classList.add("waiting");
  input.value = "";
  updateEmptyState();
  scrollToEnd();

  try {
    const data = await send("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    answer.body.textContent = data.reply;
    answer.turn.classList.remove("waiting");
  } catch (error) {
    // В базу вопрос без ответа не записан. Убираем его и с экрана, чтобы после
    // обновления страницы ничего не пропало неожиданно, а текст возвращаем в поле.
    question.turn.remove();
    answer.turn.remove();
    input.value = message;
    showError(error.message);
  }

  setBusy(false);
  updateEmptyState();
  scrollToEnd();
  input.focus();
});

input.addEventListener("keydown", (event) => {
  // На телефоне Shift+Enter не нажать, поэтому там Enter просто переносит строку.
  const hasKeyboard = window.matchMedia("(hover: hover)").matches;
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && hasKeyboard) {
    event.preventDefault();
    form.requestSubmit();
  }
});

for (const example of document.querySelectorAll(".example")) {
  example.addEventListener("click", () => {
    input.value = example.textContent;
    form.requestSubmit();
  });
}

clearButton.addEventListener("click", async () => {
  if (!window.confirm("Удалить всю переписку? Восстановить её не получится.")) return;
  try {
    await send("/history", { method: "DELETE" });
    chat.replaceChildren();
    showError("");
    updateEmptyState();
  } catch (error) {
    showError(error.message);
  }
  input.focus();
});

scrollToEnd();
