// Сервер «Интеллектуального помощника».
// Отдаёт страницу из папки public и служит посредником между браузером и моделью:
// браузер знает только адрес /api/chat, а адрес API, имя модели и ключ остаются здесь.

const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');

const SYSTEM_PROMPT =
  'Ты интеллектуальный помощник. Отвечай на языке вопроса, понятно и по существу. ' +
  'Если не знаешь ответа, честно скажи об этом. ' +
  'Пиши обычным текстом: без звёздочек, решёток и другой разметки Markdown. ' +
  'Перечисления начинай с новой строки и тире.';

const LIMITS = {
  question: 2000, // символов
  minTokens: 20,
  maxTokens: 2000,
  // Не больше пяти прошлых пар «вопрос и ответ». Модель сама ничего не помнит, но и всю переписку
  // слать нельзя: окно контекста ограничено, а у платных API оплачивается каждый токен.
  contextPairs: 5,
  bodyBytes: 256 * 1024,
};

// Сколько символов приходится на токен. У gemma3 на русском тексте выходит около 3,8,
// берём с запасом: лучше забыть старую реплику, чем получить оборванный ответ.
const CHARS_PER_TOKEN = 3;

// Раздаём ровно эти файлы. Путь из запроса никогда не подставляется в путь на диске,
// поэтому адреса вроде /../.env просто не находятся в списке.
const PUBLIC_FILES = new Map([
  ['/', { file: 'index.html', type: 'text/html; charset=utf-8' }],
  ['/index.html', { file: 'index.html', type: 'text/html; charset=utf-8' }],
  ['/script.js', { file: 'script.js', type: 'text/javascript; charset=utf-8' }],
  ['/style.css', { file: 'style.css', type: 'text/css; charset=utf-8' }],
]);

// Ошибка, текст которой можно показать пользователю. Всё остальное считаем сбоем программы.
class AppError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

// Провайдер целиком задаётся тремя переменными: LLM_BASE_URL, LLM_MODEL и LLM_API_KEY.
function readConfig(env) {
  return {
    port: Number(env.PORT) || 3000,
    baseUrl: (env.LLM_BASE_URL || 'http://localhost:11434/v1').replace(/\/+$/, ''),
    model: env.LLM_MODEL || 'gemma3:4b',
    apiKey: env.LLM_API_KEY || '',
    // fetch в Node сам обрывает ожидание через 300 секунд, поэтому больше ставить бесполезно
    timeoutMs: Math.min(Number(env.LLM_TIMEOUT_MS) || 120_000, 290_000),
    // Окно контекста: сюда должны поместиться инструкция, история, вопрос и ответ
    contextTokens: Number(env.LLM_CONTEXT_TOKENS) || 4096,
  };
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > LIMITS.bodyBytes) {
        // Остаток читаем вхолостую и не храним. Если оборвать соединение сразу,
        // браузер увидит сбой сети вместо понятного сообщения.
        chunks.length = 0;
        reject(new AppError(413, 'Запрос слишком большой. Очистите историю или сократите вопрос.'));
        return;
      }
      chunks.push(chunk);
    });
    // Склеиваем байты и только потом превращаем в текст: русская буква занимает два байта
    // и может оказаться разрезанной между двумя порциями.
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

// Проверки на странице можно обойти, поэтому сервер проверяет всё сам.
function parseChatRequest(text) {
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    throw new AppError(400, 'Запрос должен быть в формате JSON.');
  }

  const { history = [], temperature = 0.5, maxTokens = 500 } = data ?? {};
  const question = typeof data?.question === 'string' ? data.question.trim() : '';

  if (!question) {
    throw new AppError(400, 'Вопрос пустой. Напишите, что хотите узнать.');
  }
  if (question.length > LIMITS.question) {
    throw new AppError(400, `Вопрос длиннее ${LIMITS.question} символов. Сократите его.`);
  }
  // Number.isFinite и Number.isInteger не приводят типы, так что строка "0.5" сюда не пройдёт:
  // API ждёт именно числа.
  if (!Number.isFinite(temperature) || temperature < 0 || temperature > 1) {
    throw new AppError(400, 'Температура должна быть числом от 0 до 1.');
  }
  if (!Number.isInteger(maxTokens) || maxTokens < LIMITS.minTokens || maxTokens > LIMITS.maxTokens) {
    throw new AppError(400, `Длина ответа должна быть целым числом от ${LIMITS.minTokens} до ${LIMITS.maxTokens}.`);
  }
  const historyIsValid = Array.isArray(history) &&
    history.every((pair) => typeof pair?.question === 'string' && typeof pair?.answer === 'string');
  if (!historyIsValid) {
    throw new AppError(400, 'История повреждена. Очистите её и повторите вопрос.');
  }

  return { question, history: history.slice(-LIMITS.contextPairs), temperature, maxTokens };
}

// Оставляет последние пары, которые помещаются в окно вместе с вопросом и будущим ответом.
// Иначе Ollama молча выбросит начало разговора или оборвёт ответ раньше заданной длины.
function fitHistory(history, question, maxTokens, contextTokens) {
  let freeChars = (contextTokens - maxTokens) * CHARS_PER_TOKEN - SYSTEM_PROMPT.length - question.length;
  let start = history.length;
  while (start > 0) {
    const pair = history[start - 1];
    freeChars -= pair.question.length + pair.answer.length;
    if (freeChars < 0) break;
    start -= 1;
  }
  return history.slice(start);
}

function buildMessages({ question, history, maxTokens }, contextTokens) {
  const messages = [{ role: 'system', content: SYSTEM_PROMPT }];
  for (const pair of fitHistory(history, question, maxTokens, contextTokens)) {
    messages.push({ role: 'user', content: pair.question });
    messages.push({ role: 'assistant', content: pair.answer });
  }
  messages.push({ role: 'user', content: question });
  return messages;
}

function explainHttpError(status, data, config) {
  if (status === 401 || status === 403) {
    return new AppError(502, `API отклонил ключ (HTTP ${status}). Проверьте LLM_API_KEY и права ключа, затем перезапустите сервер.`);
  }
  if (status === 404 && data?.error) {
    return new AppError(502, `Модель «${config.model}» не найдена. Для Ollama скачайте её командой «ollama pull ${config.model}», для другого API проверьте LLM_MODEL.`);
  }
  if (status === 404) {
    // Ollama на неверный путь отвечает простым текстом, а не JSON с полем error
    return new AppError(502, `По адресу ${config.baseUrl} нет нужного API. Проверьте LLM_BASE_URL: обычно он заканчивается на /v1.`);
  }
  if (status === 429) {
    return new AppError(502, 'API просит подождать: слишком много запросов или закончилась квота. Повторите позже.');
  }
  return new AppError(502, `API модели вернул ошибку (HTTP ${status}). Подробности в консоли сервера.`);
}

// Единственное место, где приложение общается с LLM. Формат /chat/completions придумала OpenAI,
// его же понимают Ollama и YandexGPT, поэтому отдельного кода под каждого провайдера нет.
async function askModel(config, request, controller) {
  const headers = { 'Content-Type': 'application/json' };
  if (config.apiKey) headers.Authorization = `Bearer ${config.apiKey}`;

  const timer = setTimeout(() => {
    const seconds = Math.round(config.timeoutMs / 1000);
    controller.abort(new AppError(504, `Модель не ответила за ${seconds} с. Повторите вопрос или уменьшите длину ответа.`));
  }, config.timeoutMs);

  let response;
  let text;
  try {
    response = await fetch(`${config.baseUrl}/chat/completions`, {
      method: 'POST',
      headers,
      signal: controller.signal,
      body: JSON.stringify({
        model: config.model,
        messages: buildMessages(request, config.contextTokens),
        temperature: request.temperature,
        max_tokens: request.maxTokens,
        // Просим ответ целиком. По частям он появлялся бы на экране раньше, но код заметно усложнился бы.
        stream: false,
      }),
    });
    text = await response.text();
  } catch (error) {
    // Запрос отменили мы сами: либо сработал таймер выше, либо пользователь закрыл вкладку
    if (controller.signal.aborted) throw controller.signal.reason;
    console.error('Нет связи с API модели:', error.cause?.code ?? error.message);
    throw new AppError(502, `Сервер модели недоступен по адресу ${config.baseUrl}. Если это Ollama, проверьте, что она запущена.`);
  } finally {
    clearTimeout(timer);
  }

  let data = null;
  try {
    data = JSON.parse(text);
  } catch {
    // Не JSON. Что именно пошло не так, решаем ниже по коду ответа.
  }

  if (!response.ok) {
    console.error(`API модели ответил HTTP ${response.status}:`, text.slice(0, 500));
    throw explainHttpError(response.status, data, config);
  }

  if (!Array.isArray(data?.choices)) {
    console.error('Ответ не в формате chat/completions:', text.slice(0, 500));
    throw new AppError(502, `По адресу ${config.baseUrl} отвечает не API модели. Проверьте LLM_BASE_URL.`);
  }
  const choice = data.choices[0];
  const content = choice?.message?.content;
  const answer = typeof content === 'string' ? content.trim() : '';
  if (!answer) {
    console.error('В ответе API нет текста:', text.slice(0, 500));
    throw new AppError(502, 'Модель вернула пустой ответ. Переформулируйте вопрос или увеличьте длину ответа.');
  }

  // length означает, что модель не закончила мысль, а упёрлась в предел
  const truncated = choice.finish_reason === 'length';
  return {
    answer,
    truncated,
    // Токенов вышло меньше, чем разрешено: значит, кончилось окно контекста, а не max_tokens
    contextFull: truncated && data.usage?.completion_tokens < request.maxTokens,
    // У Яндекса имя выглядит как gpt://<каталог>/yandexgpt-lite. Каталог на странице не нужен.
    model: config.model.replace(/^gpt:\/\/[^/]+\//, ''),
  };
}

function sendJson(res, status, data) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify(data));
}

async function handleChat(req, res, config) {
  if (req.method !== 'POST') {
    throw new AppError(405, 'Этот адрес принимает только запросы POST.');
  }
  // Обычная форма на чужом сайте не может отправить application/json без разрешения сервера.
  // Так посторонняя страница не потратит чужой ключ.
  if (!req.headers['content-type']?.startsWith('application/json')) {
    throw new AppError(415, 'Запрос должен быть в формате JSON.');
  }

  const request = parseChatRequest(await readBody(req));

  // Если пользователь закрыл вкладку, ответ уже никому не нужен: отменяем запрос, чтобы модель не работала впустую
  const controller = new AbortController();
  res.on('close', () => controller.abort());

  sendJson(res, 200, await askModel(config, request, controller));
}

async function sendPublicFile(req, res, url) {
  const entry = PUBLIC_FILES.get(url);
  if (!entry || req.method !== 'GET') {
    throw new AppError(404, 'Страница не найдена.');
  }
  const content = await fs.promises.readFile(path.join(__dirname, 'public', entry.file));
  res.writeHead(200, {
    'Content-Type': entry.type,
    'Cache-Control': 'no-cache',
    // Второй рубеж против XSS: браузер не выполнит скрипт, который пришёл не с нашего сервера
    'Content-Security-Policy': "default-src 'self'; img-src 'self' data:",
  });
  res.end(content);
}

function createServer(config) {
  return http.createServer(async (req, res) => {
    const url = req.url.split('?')[0];
    try {
      if (url === '/api/chat') {
        await handleChat(req, res, config);
      } else {
        await sendPublicFile(req, res, url);
      }
    } catch (error) {
      if (res.destroyed) return; // браузер ушёл, отвечать некому
      if (error instanceof AppError) {
        sendJson(res, error.status, { error: error.message });
      } else {
        console.error(error);
        sendJson(res, 500, { error: 'Внутренняя ошибка сервера. Подробности в его консоли.' });
      }
    }
  });
}

// При запуске через npm start поднимаем сервер, а тесты подключают файл и создают сервер сами
if (require.main === module) {
  const envFile = path.join(__dirname, '.env');
  if (fs.existsSync(envFile)) process.loadEnvFile(envFile);

  const config = readConfig(process.env);
  const server = createServer(config);

  server.on('error', (error) => {
    if (error.code === 'EADDRINUSE') {
      console.error(`Порт ${config.port} занят другой программой. Укажите свободный в файле .env, например PORT=3001.`);
    } else {
      console.error('Сервер не запустился:', error.message);
    }
    process.exitCode = 1;
  });

  // 127.0.0.1, а не 0.0.0.0: приложение учебное, соседям по сети оно доступно быть не должно
  server.listen(config.port, '127.0.0.1', () => {
    console.log(`Помощник открыт на http://127.0.0.1:${config.port}`);
    console.log(`Модель: ${config.model}, API: ${config.baseUrl}, ключ ${config.apiKey ? 'задан' : 'не задан'}`);
  });
}

module.exports = { createServer, readConfig, LIMITS };
