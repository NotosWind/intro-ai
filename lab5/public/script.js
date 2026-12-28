const form = document.querySelector('#chat-form');
const questionInput = document.querySelector('#question');
const formError = document.querySelector('#form-error');
const sendButton = document.querySelector('#send-button');
const clearButton = document.querySelector('#clear-button');
const chat = document.querySelector('#chat');
const emptyState = document.querySelector('#empty-state');
const settingsBox = document.querySelector('#settings');
const settingsSummary = document.querySelector('#settings-summary');
const temperatureInput = document.querySelector('#temperature');
const temperatureValue = document.querySelector('#temperature-value');
const maxTokensInput = document.querySelector('#max-tokens');

const HISTORY_KEY = 'lab5-history';
const SETTINGS_KEY = 'lab5-settings';
const STORED_PAIRS = 50; // чтобы не упереться в размер localStorage
const CONTEXT_PAIRS = 5; // столько прошлых пар уходит на сервер, лишнее для окна модели он отбросит

let pairs = loadHistory();
let isBusy = false;

// ---------- Хранение в браузере ----------

function readStorage(key) {
  try {
    return JSON.parse(localStorage.getItem(key));
  } catch {
    return null; // хранилище запрещено или в нём испорченные данные
  }
}

function writeStorage(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch (error) {
    // Без сохранения чат всё равно работает, просто история пропадёт после перезагрузки
    console.warn('Не удалось сохранить данные в браузере:', error);
  }
}

function loadHistory() {
  const saved = readStorage(HISTORY_KEY);
  if (!Array.isArray(saved)) return [];
  // Записи могли остаться от старой версии страницы, поэтому неполные пропускаем
  return saved.filter((pair) =>
    ['question', 'answer', 'model'].every((key) => typeof pair?.[key] === 'string') &&
    ['temperature', 'maxTokens'].every((key) => Number.isFinite(pair[key])));
}

// ---------- Вывод на страницу ----------

// Весь чужой текст попадает на страницу только через textContent.
// Если модель пришлёт <script>, он покажется как текст и не выполнится.
function createText(tag, className, text) {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}

function formatNumber(number) {
  return number.toLocaleString('ru-RU');
}

// Добавляет вопрос и возвращает пустое место рядом с ним, куда позже встанет ответ или ошибка
function addEntry(question) {
  const entry = document.createElement('article');
  const answerBox = document.createElement('div');
  entry.className = 'entry';
  answerBox.className = 'answer';
  entry.append(createText('h2', 'question', question), answerBox);
  chat.append(entry);
  return answerBox;
}

function showAnswer(answerBox, pair) {
  answerBox.replaceChildren(createText('p', 'answer-text', pair.answer));
  if (pair.contextFull) {
    answerBox.append(createText('p', 'notice',
      'Ответ обрезан: у модели закончилось окно контекста. Очистите историю или задайте вопрос короче.'));
  } else if (pair.truncated) {
    answerBox.append(createText('p', 'notice',
      `Ответ обрезан: модель дошла до предела в ${formatNumber(pair.maxTokens)} токенов. ` +
      'Увеличьте длину ответа в настройках или попросите продолжить.'));
  }
  answerBox.append(createText('p', 'hint', `${pair.model}, температура ${formatNumber(pair.temperature)}`));
}

function showWaiting(answerBox) {
  // Секунды скрыты от экранного диктора, иначе он читал бы каждую
  const seconds = createText('span', 'hint', '');
  seconds.setAttribute('aria-hidden', 'true');
  answerBox.replaceChildren(createText('span', 'waiting', 'Модель готовит ответ '), seconds);

  const startedAt = Date.now();
  return setInterval(() => {
    seconds.textContent = `${Math.round((Date.now() - startedAt) / 1000)} с`;
  }, 1000);
}

function updateControls() {
  sendButton.disabled = isBusy;
  sendButton.textContent = isBusy ? 'Ждём ответ' : 'Отправить';
  clearButton.disabled = isBusy;
  clearButton.hidden = pairs.length === 0;
}

function updateSettingsText() {
  temperatureValue.textContent = formatNumber(temperatureInput.valueAsNumber);
  settingsSummary.textContent =
    `температура ${temperatureValue.textContent}, не больше ${maxTokensInput.value || '?'} токенов`;
}

// ---------- Отправка вопроса ----------

function showFormError(message, field) {
  formError.textContent = message;
  for (const input of [questionInput, maxTokensInput]) {
    input.setAttribute('aria-invalid', String(input === field));
  }
  field?.focus();
}

function checkForm(question, maxTokens) {
  const maxLength = Number(questionInput.dataset.maxLength);
  if (!question) {
    showFormError('Напишите вопрос.', questionInput);
    return false;
  }
  if (question.length > maxLength) {
    showFormError(`Вопрос слишком длинный: ${question.length} символов из ${maxLength} возможных. Сократите его.`, questionInput);
    return false;
  }
  if (!Number.isInteger(maxTokens) || maxTokens < Number(maxTokensInput.min) || maxTokens > Number(maxTokensInput.max)) {
    settingsBox.open = true; // поле с ошибкой может быть спрятано
    showFormError(`Длина ответа должна быть целым числом от ${maxTokensInput.min} до ${maxTokensInput.max}.`, maxTokensInput);
    return false;
  }
  showFormError('');
  return true;
}

// Браузер обращается только к своему серверу. Адрес модели и ключ знает server.js.
async function askServer(request) {
  let response;
  try {
    response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
  } catch {
    throw new Error('Нет связи с сервером приложения. Проверьте, что он запущен командой npm start.');
  }

  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(data?.error ?? `Сервер приложения ответил непонятно (HTTP ${response.status}).`);
  }
  return data;
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (isBusy) return; // Enter в поле срабатывает и при заблокированной кнопке

  const question = questionInput.value.trim();
  // valueAsNumber даёт число. Обычное value вернуло бы строку, а API ждёт число.
  const temperature = temperatureInput.valueAsNumber;
  const maxTokens = maxTokensInput.valueAsNumber;
  if (!checkForm(question, maxTokens)) return;

  isBusy = true;
  updateControls();
  emptyState.hidden = true;
  chat.querySelector('.failed')?.remove(); // прошлая неудачная попытка больше не нужна
  questionInput.value = '';

  const answerBox = addEntry(question);
  const entry = answerBox.parentElement;
  const timer = showWaiting(answerBox);
  entry.scrollIntoView();

  try {
    const history = pairs.slice(-CONTEXT_PAIRS).map((pair) => ({ question: pair.question, answer: pair.answer }));
    const result = await askServer({ question, history, temperature, maxTokens });

    const pair = { question, ...result, temperature, maxTokens };
    pairs = [...pairs, pair].slice(-STORED_PAIRS);
    writeStorage(HISTORY_KEY, pairs);
    showAnswer(answerBox, pair);
  } catch (error) {
    // Неудачный вопрос в историю не попадает, а возвращается в поле, чтобы не набирать его заново
    entry.classList.add('failed');
    answerBox.replaceChildren(createText('p', 'error', error.message));
    if (!questionInput.value) questionInput.value = question;
  } finally {
    clearInterval(timer);
    isBusy = false;
    updateControls();
    entry.scrollIntoView();
  }
});

questionInput.addEventListener('keydown', (event) => {
  // isComposing: Enter может подтверждать иероглиф или подсказку клавиатуры, это ещё не отправка
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});

// ---------- Остальные кнопки и настройки ----------

clearButton.addEventListener('click', () => {
  if (!confirm('Удалить все вопросы и ответы? Вернуть их не получится.')) return;
  pairs = [];
  writeStorage(HISTORY_KEY, pairs);
  chat.replaceChildren(emptyState);
  emptyState.hidden = false;
  updateControls();
  questionInput.focus();
});

emptyState.addEventListener('click', (event) => {
  if (!event.target.matches('.example')) return;
  questionInput.value = event.target.textContent;
  questionInput.focus();
});

settingsBox.addEventListener('input', () => {
  updateSettingsText();
  writeStorage(SETTINGS_KEY, { temperature: temperatureInput.value, maxTokens: maxTokensInput.value });
});

// ---------- Начальное состояние ----------

const savedSettings = readStorage(SETTINGS_KEY);
if (savedSettings) {
  temperatureInput.value = savedSettings.temperature;
  maxTokensInput.value = savedSettings.maxTokens;
}
// На телефоне настройки свёрнуты, чтобы не закрывать переписку
settingsBox.open = matchMedia('(min-width: 48rem)').matches;
updateSettingsText();

emptyState.hidden = pairs.length > 0;
for (const pair of pairs) {
  showAnswer(addEntry(pair.question), pair);
}
updateControls();
if (pairs.length > 0) chat.lastElementChild.scrollIntoView();
