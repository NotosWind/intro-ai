// Запуск: npm test. Настоящая модель не нужна, вместо неё отвечает поддельный LLM-сервер.
// Он запоминает запросы, поэтому видно, что именно наше приложение отправило в API.

const { test, before, after, beforeEach } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { createServer, readConfig, LIMITS } = require('./server.js');

const API_KEY = 'test-secret-key';

let fakeLlm;
let llmUrl;
let llmRequests;
let llmReply; // каждый тест может подменить поведение «модели»
let app;
const openServers = [];

function listen(server) {
  openServers.push(server);
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => resolve(`http://127.0.0.1:${server.address().port}`));
  });
}

function startApp(settings = {}) {
  const config = readConfig({ LLM_BASE_URL: `${llmUrl}/v1`, LLM_MODEL: 'test-model', LLM_API_KEY: API_KEY, ...settings });
  return listen(createServer(config));
}

function replyJson(res, status, data) {
  res.writeHead(status, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify(data));
}

function replyText(content, finishReason = 'stop', completionTokens = 20) {
  return (res) => replyJson(res, 200, {
    choices: [{ message: { role: 'assistant', content }, finish_reason: finishReason }],
    usage: { completion_tokens: completionTokens },
  });
}

async function ask(appUrl, body) {
  const response = await fetch(`${appUrl}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: typeof body === 'string' ? body : JSON.stringify(body),
  });
  return { status: response.status, data: await response.json() };
}

// fetch сам убирает из адреса «..», поэтому опасные пути отправляем через http.request как есть
function getRaw(appUrl, rawPath) {
  return new Promise((resolve, reject) => {
    const { hostname, port } = new URL(appUrl);
    http.get({ hostname, port, path: rawPath }, (res) => {
      let text = '';
      res.setEncoding('utf8');
      res.on('data', (chunk) => { text += chunk; });
      res.on('end', () => resolve({ status: res.statusCode, text }));
    }).on('error', reject);
  });
}

before(async () => {
  fakeLlm = http.createServer(async (req, res) => {
    let text = '';
    req.setEncoding('utf8');
    for await (const chunk of req) text += chunk;
    llmRequests.push({ url: req.url, headers: req.headers, body: JSON.parse(text) });
    llmReply(res);
  });
  llmUrl = await listen(fakeLlm);
  app = await startApp();
});

beforeEach(() => {
  llmRequests = [];
  llmReply = replyText('Привет!');
});

after(() => {
  for (const server of openServers) {
    server.closeAllConnections();
    server.close();
  }
});

test('вопрос доходит до модели, ответ возвращается', async () => {
  const { status, data } = await ask(app, { question: '  Как дела?  ' });

  assert.equal(status, 200);
  assert.deepEqual(data, { answer: 'Привет!', truncated: false, contextFull: false, model: 'test-model' });
  assert.equal(llmRequests[0].url, '/v1/chat/completions');
  assert.equal(llmRequests[0].body.model, 'test-model');
  assert.deepEqual(llmRequests[0].body.messages.map((m) => m.role), ['system', 'user']);
  assert.equal(llmRequests[0].body.messages[1].content, 'Как дела?');
});

test('температура и длина приходят в API числами', async () => {
  await ask(app, { question: 'Тест', temperature: 0, maxTokens: 120 });

  // strictEqual отличит 0 от "0"
  assert.strictEqual(llmRequests[0].body.temperature, 0);
  assert.strictEqual(llmRequests[0].body.max_tokens, 120);
});

test('в модель уходят только последние пары истории, по порядку', async () => {
  const history = Array.from({ length: 8 }, (_, i) => ({ question: `вопрос ${i}`, answer: `ответ ${i}` }));
  await ask(app, { question: 'новый', history });

  const { messages } = llmRequests[0].body;
  assert.equal(messages.length, 1 + LIMITS.contextPairs * 2 + 1);
  assert.deepEqual(messages[1], { role: 'user', content: 'вопрос 3' });
  assert.deepEqual(messages.at(-2), { role: 'assistant', content: 'ответ 7' });
  assert.deepEqual(messages.at(-1), { role: 'user', content: 'новый' });
});

test('длинная история урезается, чтобы ответ поместился в окно контекста', async () => {
  const history = Array.from({ length: 5 }, (_, i) => ({ question: `вопрос ${i}`, answer: 'я'.repeat(2900) }));

  await ask(app, { question: 'новый', history, maxTokens: 2000 });
  await ask(app, { question: 'новый', history, maxTokens: 500 });
  const [longAnswer, shortAnswer] = llmRequests.map((request) => request.body.messages);

  // Чем длиннее разрешённый ответ, тем меньше места остаётся для истории
  assert.equal(longAnswer.length, 1 + 2 * 2 + 1);
  assert.equal(shortAnswer.length, 1 + 3 * 2 + 1);
  assert.equal(longAnswer[1].content, 'вопрос 3'); // отброшены старые пары, а не новые
  assert.equal(longAnswer.at(-1).content, 'новый');
});

test('если не помещается даже последняя пара, уходит один вопрос', async () => {
  await ask(app, { question: 'новый', history: [{ question: 'старый', answer: 'я'.repeat(20_000) }] });

  assert.deepEqual(llmRequests[0].body.messages.map((m) => m.role), ['system', 'user']);
});

test('ключ уходит в API, но не в браузер', async () => {
  const { data } = await ask(app, { question: 'Тест' });
  const files = await Promise.all(['/', '/script.js', '/style.css'].map((url) => getRaw(app, url)));

  assert.equal(llmRequests[0].headers.authorization, `Bearer ${API_KEY}`);
  assert.ok(!JSON.stringify(data).includes(API_KEY));
  assert.ok(files.every((file) => file.status === 200 && !file.text.includes(API_KEY)));
});

test('без ключа заголовок Authorization не отправляется', async () => {
  const appWithoutKey = await startApp({ LLM_API_KEY: '' });
  await ask(appWithoutKey, { question: 'Тест' });

  assert.equal(llmRequests[0].headers.authorization, undefined);
});

test('для YandexGPT меняются только настройки, каталог на страницу не попадает', async () => {
  const yandexApp = await startApp({ LLM_MODEL: 'gpt://my-folder/yandexgpt-lite' });
  const { data } = await ask(yandexApp, { question: 'Тест' });

  assert.equal(llmRequests[0].body.model, 'gpt://my-folder/yandexgpt-lite');
  assert.equal(data.model, 'yandexgpt-lite');
});

test('обрезанный ответ помечается', async () => {
  llmReply = replyText('Начало мысли', 'length');
  const { data } = await ask(app, { question: 'Тест', maxTokens: 20 });

  assert.equal(data.truncated, true);
  assert.equal(data.contextFull, false);
});

test('обрыв из-за окна контекста отличается от предела длины', async () => {
  llmReply = replyText('Начало мысли', 'length', 300);
  const { data } = await ask(app, { question: 'Тест', maxTokens: 2000 });

  assert.equal(data.truncated, true);
  assert.equal(data.contextFull, true);
});

test('таймаут не бывает больше того, что выдержит fetch', () => {
  assert.equal(readConfig({ LLM_TIMEOUT_MS: '600000' }).timeoutMs, 290_000);
  assert.equal(readConfig({}).timeoutMs, 120_000);
});

test('API недоступен', async () => {
  // Занимаем порт и сразу освобождаем: теперь там точно никто не слушает
  const closed = http.createServer();
  const closedUrl = await listen(closed);
  await new Promise((resolve) => closed.close(resolve));

  const brokenApp = await startApp({ LLM_BASE_URL: `${closedUrl}/v1` });
  const { status, data } = await ask(brokenApp, { question: 'Тест' });

  assert.equal(status, 502);
  assert.match(data.error, /недоступен/);
});

test('ошибки API превращаются в понятные сообщения', async (t) => {
  const cases = [
    ['401: неверный ключ', 401, { error: { message: 'bad key' } }, /отклонил ключ/],
    ['404: нет такой модели', 404, { error: { message: 'not found' } }, /Модель «test-model» не найдена/],
    ['404: неверный адрес API', 404, 'page not found', /Проверьте LLM_BASE_URL/],
    ['429: слишком много запросов', 429, { error: { message: 'quota' } }, /подождать/],
    ['500: сбой на стороне API', 500, { error: { message: 'boom' } }, /HTTP 500/],
    ['200, но текста нет', 200, { choices: [{ message: { content: '  ' } }] }, /пустой ответ/],
    ['200, но это не ответ модели', 200, 'совсем другое', /не API модели/],
  ];
  for (const [name, apiStatus, body, expected] of cases) {
    await t.test(name, async () => {
      llmReply = (res) => replyJson(res, apiStatus, body);
      const { status, data } = await ask(app, { question: 'Тест' });
      assert.equal(status, 502);
      assert.match(data.error, expected);
    });
  }
});

test('таймаут срабатывает и до ответа, и посреди него', async (t) => {
  const slowApp = await startApp({ LLM_TIMEOUT_MS: '150' });

  await t.test('модель молчит', async () => {
    llmReply = () => {};
    const { status, data } = await ask(slowApp, { question: 'Тест' });
    assert.equal(status, 504);
    assert.match(data.error, /не ответила/);
  });

  await t.test('модель начала отвечать и зависла', async () => {
    llmReply = (res) => {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.write('{"choices": [');
    };
    const { status } = await ask(slowApp, { question: 'Тест' });
    assert.equal(status, 504);
  });
});

test('если браузер закрыл соединение, запрос к модели отменяется', { timeout: 5000 }, async () => {
  const llmGotRequest = Promise.withResolvers();
  const llmConnectionClosed = Promise.withResolvers();
  llmReply = (res) => {
    res.on('close', llmConnectionClosed.resolve);
    llmGotRequest.resolve();
  };

  const browser = new AbortController();
  const answer = fetch(`${app}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question: 'Тест' }),
    signal: browser.signal,
  });
  await llmGotRequest.promise;
  browser.abort();

  await assert.rejects(answer);
  await llmConnectionClosed.promise; // если запрос не отменится, тест упадёт по таймауту
});

test('неверный ввод отклоняется до обращения к модели', async (t) => {
  const cases = [
    ['пустой вопрос', { question: '   ' }],
    ['вопрос не строка', { question: 42 }],
    ['слишком длинный вопрос', { question: 'я'.repeat(LIMITS.question + 1) }],
    ['температура больше 1', { question: 'Тест', temperature: 1.1 }],
    ['отрицательная температура', { question: 'Тест', temperature: -0.1 }],
    ['температура строкой', { question: 'Тест', temperature: '0.5' }],
    ['температура null', { question: 'Тест', temperature: null }],
    ['длина меньше границы', { question: 'Тест', maxTokens: LIMITS.minTokens - 1 }],
    ['длина больше границы', { question: 'Тест', maxTokens: LIMITS.maxTokens + 1 }],
    ['дробная длина', { question: 'Тест', maxTokens: 100.5 }],
    ['длина строкой', { question: 'Тест', maxTokens: '100' }],
    ['история не массив', { question: 'Тест', history: 'привет' }],
    ['в истории мусор', { question: 'Тест', history: [null] }],
    ['тело null', 'null'],
    ['не JSON', 'привет'],
  ];
  for (const [name, body] of cases) {
    await t.test(name, async () => {
      const { status, data } = await ask(app, body);
      assert.equal(status, 400);
      assert.match(data.error, /[а-яё]/i);
      assert.equal(llmRequests.length, 0);
    });
  }
});

test('граничные значения принимаются', async () => {
  const smallest = await ask(app, { question: 'я', temperature: 0, maxTokens: LIMITS.minTokens });
  const biggest = await ask(app, { question: 'я'.repeat(LIMITS.question), temperature: 1, maxTokens: LIMITS.maxTokens });

  assert.equal(smallest.status, 200);
  assert.equal(biggest.status, 200);
});

test('слишком большое тело, чужой формат и чужой метод', async () => {
  const tooBig = await ask(app, { question: 'Тест', мусор: 'x'.repeat(LIMITS.bodyBytes) });
  const plainText = await fetch(`${app}/api/chat`, { method: 'POST', body: '{"question":"Тест"}' });
  const wrongMethod = await fetch(`${app}/api/chat`);

  assert.equal(tooBig.status, 413);
  assert.equal(plainText.status, 415);
  assert.equal(wrongMethod.status, 405);
  assert.equal(llmRequests.length, 0);
});

test('файлы за пределами public недоступны', async (t) => {
  const paths = [
    '/server.js', '/.env', '/../server.js', '/../.env', '/public/../server.js',
    '/%2e%2e/server.js', '/..%2fserver.js', '/..%5cserver.js', '//etc/passwd', '/%00', '/%',
  ];
  for (const rawPath of paths) {
    await t.test(rawPath, async () => {
      const { status, text } = await getRaw(app, rawPath);
      assert.equal(status, 404);
      assert.ok(!text.includes('require('));
    });
  }
});

test('границы полей на странице совпадают с проверками сервера', () => {
  const html = fs.readFileSync(path.join(__dirname, 'public', 'index.html'), 'utf8');

  assert.ok(html.includes(`data-max-length="${LIMITS.question}"`));
  assert.ok(html.includes(`min="${LIMITS.minTokens}" max="${LIMITS.maxTokens}"`));
});
