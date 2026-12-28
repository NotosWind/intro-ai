"""Лабораторная 4. Прогон промптов на настоящей модели.

Скрипт читает промпты и тестовые данные из JSON-файлов рядом с собой,
отправляет их в OpenAI-совместимый API и пишет отчёты
task1_results.md и task2_result.md.

Запуск:
    python run_prompts.py            # оба задания
    python run_prompts.py --task 1   # только анализ отзывов
    python run_prompts.py --task 2   # только цепочка для описания товара

Адрес, модель и ключ берутся из переменных окружения:
    LLM_BASE_URL (по умолчанию http://localhost:11434/v1, локальная Ollama)
    LLM_MODEL    (по умолчанию gemma3:4b)
    LLM_API_KEY  (локальной Ollama ключ не нужен)
    LLM_TIMEOUT  (сколько секунд ждать один ответ, по умолчанию 300)
"""

import argparse
import json
import os
import re
import sys
from datetime import date
from pathlib import Path

import requests

HERE = Path(__file__).parent
BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
MODEL = os.getenv("LLM_MODEL", "gemma3:4b")
API_KEY = os.getenv("LLM_API_KEY", "")
TIMEOUT = os.getenv("LLM_TIMEOUT", "300")


class LLMError(Exception):
    """Ошибка, которую можно показать пользователю без трассировки."""


# ---------- Общие функции ----------

def ask(system, user, params, seed=1):
    """Отправляет один запрос и возвращает (текст ответа, обрезан ли он по длине)."""
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": params["temperature"],
        "max_tokens": params["max_tokens"],
        # С фиксированным seed прогон можно повторить и получить похожий результат
        "seed": seed,
    }
    if not API_KEY.isascii():
        raise LLMError("В LLM_API_KEY есть русские буквы. Вставьте настоящий ключ вместо заглушки.")
    headers = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}
    try:
        timeout = float(TIMEOUT)
    except ValueError:
        raise LLMError(f"LLM_TIMEOUT должен быть числом секунд, а сейчас это «{TIMEOUT}».")
    try:
        response = requests.post(
            f"{BASE_URL}/chat/completions",
            json=body,
            headers=headers,
            timeout=timeout,
        )
    except requests.Timeout:
        raise LLMError("Модель не ответила вовремя. Увеличьте LLM_TIMEOUT или повторите запуск.")
    except requests.RequestException as error:
        raise LLMError(
            f"Не удалось связаться с {BASE_URL} ({type(error).__name__}).\n"
            "Если модель локальная, проверьте, что Ollama запущена (ollama serve). "
            "Если нет, проверьте LLM_BASE_URL и интернет."
        )

    if response.status_code in (401, 403):
        raise LLMError(f"Сервер отказал в доступе ({response.status_code}). Проверьте LLM_API_KEY.")
    if response.status_code == 404:
        raise LLMError(
            f"Сервер не нашёл модель «{MODEL}» или адрес {BASE_URL}. "
            f"Для Ollama модель скачивается командой: ollama pull {MODEL}"
        )
    if not response.ok:
        raise LLMError(f"Сервер вернул ошибку {response.status_code}: {response.text[:300]}")

    try:
        choice = response.json()["choices"][0]
        text = choice["message"]["content"] or ""
    except (ValueError, KeyError, IndexError, TypeError):
        raise LLMError(f"Ответ сервера не похож на OpenAI-совместимый: {response.text[:300]}")
    return text.strip(), choice.get("finish_reason") == "length"


def fill(template, **values):
    # Не str.format: в промптах есть фигурные скобки JSON, format на них сломается
    for name, value in values.items():
        template = template.replace("{" + name + "}", value)
    return template


def load_json(name):
    try:
        return json.loads((HERE / name).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise LLMError(f"Не найден файл {name}. Он должен лежать рядом со скриптом.")
    except json.JSONDecodeError as error:
        raise LLMError(f"В файле {name} ошибка JSON: {error}")


def found(pattern, text):
    return re.search(pattern, text, re.IGNORECASE) is not None


def report_header(title):
    lines = [
        f"# {title}",
        "",
        "Файл создан скриптом `run_prompts.py`, ответы модели приведены без правок.",
        "",
        f"- Модель: `{MODEL}`",
        f"- Адрес API: `{BASE_URL}`",
        f"- Дата прогона: {date.today():%d.%m.%Y}",
    ]
    if "localhost" in BASE_URL or "127.0.0.1" in BASE_URL:
        lines.append("- Это локальный запуск. ChatGPT и YandexGPT эти ответы не давали.")
    return lines + [""]


def block(text):
    # Четыре обратные кавычки, потому что внутри ответа или промпта могут встретиться три
    return ["````text", text, "````", ""]


def prompt_for_copy(name, system, user):
    return [f"**{name}, system**", "", *block(system), f"**{name}, user**", "", *block(user)]


# ---------- Задание 1. Анализ отзывов ----------

def parse_word(answer, tonalities):
    """v1: в ответе ожидается одно слово."""
    word = answer.strip(" .*\n").lower()
    if word not in tonalities:
        return None, f"вместо одного слова из списка получено: «{answer[:60]}...»".replace("\n", " ")
    return {"tonality": word, "advantages": [], "disadvantages": []}, ""


def parse_text(answer, tonalities):
    """v2: обычный текст, поэтому тональность и пункты приходится искать по виду строк."""
    match = re.search(r"тональность\W+(\w+)", answer, re.IGNORECASE)
    if not match or match.group(1).lower() not in tonalities:
        return None, "в тексте не нашлась строка с тональностью"
    points = re.findall(r"^\s*[-*•]\s+(.+)$", answer, re.MULTILINE)
    # Вместо пустого списка модель пишет словами «Нет» или «Не указаны»
    points = [p for p in points if not re.match(r"(нет|не указан\w*|отсутству\w+)\W*$", p, re.IGNORECASE)]
    return {"tonality": match.group(1).lower(), "advantages": points, "disadvantages": []}, ""


def parse_json(answer, tonalities):
    """v3: строгий JSON. Проверяется и синтаксис, и схема."""
    note = ""
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", answer, re.DOTALL)
    if fenced:
        # Данные внутри целы, поэтому разбираем их, но нарушение формата записываем в отчёт
        answer, note = fenced.group(1), "ответ обёрнут в ```"
    try:
        data = json.loads(answer)
    except json.JSONDecodeError as error:
        return None, f"модель вернула не JSON ({error.msg})"
    if not isinstance(data, dict) or set(data) != {"tonality", "advantages", "disadvantages"}:
        return None, "набор ключей не совпадает со схемой"
    if data["tonality"] not in tonalities:
        return None, f"недопустимая тональность: {data['tonality']}"
    for key in ("advantages", "disadvantages"):
        points = data[key]
        if not isinstance(points, list) or not all(isinstance(p, str) and p.strip() for p in points):
            return None, f"{key} должен быть списком непустых строк"
    return data, note


PARSERS = {"word": parse_word, "text": parse_text, "json": parse_json}


def compare_points(expected, points):
    """Возвращает (найденные ожидаемые, пропущенные ожидаемые, лишние пункты модели)."""
    hit = [name for name, pattern in expected.items() if any(found(pattern, p) for p in points)]
    missed = [name for name in expected if name not in hit]
    extra = [p for p in points if not any(found(pattern, p) for pattern in expected.values())]
    return hit, missed, extra


def run_task1():
    config = load_json("task1_prompts.json")
    reviews = load_json("test_reviews.json")["reviews"]
    prompts = config["prompts"]
    results = {}

    for prompt in prompts:
        for review in reviews:
            print(f"Задание 1: {prompt['id']}, отзыв {review['id']}", flush=True)
            answer, cut = ask(prompt["system"], fill(prompt["user"], review=review["text"]), prompt["params"])
            data, note = PARSERS[prompt["output"]](answer, config["tonality_values"])
            if cut:
                note = f"{note}; ответ обрезан по max_tokens".strip("; ")
            results[prompt["id"], review["id"]] = {"answer": answer, "data": data, "note": note}

    lines = report_header("Задание 1. Анализ отзывов")
    lines += summary_table(prompts, reviews, results)
    lines += tonality_table(prompts, reviews, results)
    lines += mismatch_list(prompts, reviews, results)
    lines += ["## Ответы модели", ""]
    for review in reviews:
        lines += [f"### {review['id']}: {review['case']}", "", f"> {review['text']}", ""]
        for prompt in prompts:
            lines += [f"{prompt['id']}:", "", *block(results[prompt["id"], review["id"]]["answer"])]
    lines += ["## Промпты для копирования", "", "Вместо `{review}` нужно вставить текст отзыва.", ""]
    for prompt in prompts:
        lines += prompt_for_copy(prompt["id"], prompt["system"], prompt["user"])
    save("task1_results.md", lines)


def summary_table(prompts, reviews, results):
    lines = [
        "## Итог по версиям",
        "",
        "Настройка (tuning) - отзывы, на которых промпт дорабатывался. Контроль (control) - отзывы, "
        "которые при доработке не использовались. Пункты сверяются с ожидаемыми по ключевым словам, "
        "поэтому «лишние» стоит перечитать глазами: там бывают и выдумки, и верные детали, которых нет в разметке.",
        "",
        "| Версия | Тональность, настройка | Тональность, контроль | Тональность, всего "
        "| Преимущества: найдено / лишних | Недостатки: найдено / лишних | Формат соблюдён |",
        "|---|---|---|---|---|---|---|",
    ]
    for prompt in prompts:
        rows = [(review, results[prompt["id"], review["id"]]) for review in reviews]

        def tonality_score(group=None):
            chosen = [(rv, rs) for rv, rs in rows if group in (None, rv["group"])]
            good = sum(rs["data"] is not None and rs["data"]["tonality"] == rv["expected_tonality"] for rv, rs in chosen)
            return f"{good} из {len(chosen)}"

        def points_score(key):
            hit = total = extra = 0
            for rv, rs in rows:
                points = rs["data"][key] if rs["data"] else []
                hit_now, _, extra_now = compare_points(rv["expected_" + key], points)
                hit, extra, total = hit + len(hit_now), extra + len(extra_now), total + len(rv["expected_" + key])
            return f"{hit} из {total} / {extra}"

        advantages = points_score("advantages") if prompt["output"] != "word" else "не извлекает"
        disadvantages = points_score("disadvantages") if prompt["output"] == "json" else "не извлекает"
        clean = sum(rs["data"] is not None and not rs["note"] for _, rs in rows)
        lines.append(
            f"| {prompt['id']} | {tonality_score('tuning')} | {tonality_score('control')} | {tonality_score()} "
            f"| {advantages} | {disadvantages} | {clean} из {len(rows)} |"
        )
    return lines + [""]


def tonality_table(prompts, reviews, results):
    lines = [
        "## Тональность по отзывам",
        "",
        "| Отзыв | Группа | Случай | Ожидалось | " + " | ".join(p["id"] for p in prompts) + " |",
        "|" + "---|" * (4 + len(prompts)),
    ]
    for review in reviews:
        cells = []
        for prompt in prompts:
            data = results[prompt["id"], review["id"]]["data"]
            tonality = data["tonality"] if data else "ответ не разобран"
            cells.append(tonality if tonality == review["expected_tonality"] else f"**{tonality}** (ошибка)")
        lines.append(
            f"| {review['id']} | {review['group']} | {review['case']} | {review['expected_tonality']} | "
            + " | ".join(cells) + " |"
        )
    return lines + [""]


def mismatch_list(prompts, reviews, results):
    lines = ["## Все расхождения с ожиданием", ""]
    for prompt in prompts:
        problems = []
        for review in reviews:
            result = results[prompt["id"], review["id"]]
            if result["note"]:
                problems.append(f"{review['id']}: {result['note']}")
            if result["data"] is None:
                continue
            if result["data"]["tonality"] != review["expected_tonality"]:
                problems.append(
                    f"{review['id']}: тональность «{result['data']['tonality']}» вместо «{review['expected_tonality']}»"
                )
            # Недостатки спрашивает только v3, а v1 не спрашивает и преимущества
            keys = {"word": [], "text": ["advantages"], "json": ["advantages", "disadvantages"]}[prompt["output"]]
            for key in keys:
                name = {"advantages": "преимущества", "disadvantages": "недостатки"}[key]
                _, missed, extra = compare_points(review["expected_" + key], result["data"][key])
                if missed:
                    problems.append(f"{review['id']}: {name}, пропущено: {'; '.join(missed)}")
                if extra:
                    problems.append(f"{review['id']}: {name}, лишнее: {'; '.join(extra)}")
        lines += [f"**{prompt['id']}**", ""]
        lines += [f"- {problem}" for problem in problems] or ["- расхождений нет"]
        lines.append("")
    return lines


# ---------- Задание 2. Цепочка для описания товара ----------

def check_text(text, sample, checks, max_length):
    """Ищет в тексте то, чего нет в образце. Возвращает список проблем."""
    problems = []
    unknown = sorted(set(re.findall(r"\d+", text)) - set(re.findall(r"\d+", sample)))
    if unknown:
        problems.append("числа, которых нет в образце: " + ", ".join(unknown))
    for name, pattern in checks["invented"].items():
        words = dict.fromkeys(m.group(0).lower() for m in re.finditer(pattern, text, re.IGNORECASE))
        if words:
            problems.append(f"{name}: {', '.join(words)}")
    # Время работы без условия вводит покупателя в заблуждение, хотя само число верное
    for sentence in re.split(r"[.!?]\s|\n", text):
        if found(checks["conditional_number"], sentence) and not found(checks["condition"], sentence):
            problems.append("время работы без условия про минимальную яркость")
            break
    if len(text) > max_length:
        problems.append(f"длина {len(text)} при лимите {max_length}")
    return problems


def missing_facts(text, required):
    return [name for name, pattern in required.items() if not found(pattern, text)]


def run_task2():
    config = load_json("task2_prompts.json")
    sample = (HERE / "task2_sample.txt").read_text(encoding="utf-8").strip()
    checks = config["checks"]
    facts_step, headline_step, description_step = config["chain"]

    print("Задание 2: ключевые факты", flush=True)
    facts, _ = ask(facts_step["system"], fill(facts_step["user"], text=sample), facts_step["params"])

    # Заголовок: два промпта на трёх температурах, чтобы увидеть, что влияет сильнее
    headlines = {}
    for version in ("first_version", "final"):
        system = headline_step["system"] if version == "final" else headline_step["first_version"]["system"]
        for temperature in config["temperature_test"]["values"]:
            params = {**headline_step["params"], "temperature": temperature}
            for seed in range(1, config["temperature_test"]["runs"] + 1):
                print(f"Задание 2: заголовок, {version}, температура {temperature}, запуск {seed}", flush=True)
                text, _ = ask(system, fill(headline_step["user"], facts=facts), params, seed)
                headlines.setdefault((version, temperature), []).append(text)

    limit = headline_step["max_length"]
    candidates = headlines["final", headline_step["params"]["temperature"]]
    good = [h for h in candidates if not check_text(h, sample, checks, limit)]
    # Если проверку не прошёл ни один вариант, берём первый, а проблема всё равно попадёт в отчёт
    headline = good[0] if good else candidates[0]

    descriptions = {}
    for version in ("first_version", "final"):
        system = description_step["system"] if version == "final" else description_step["first_version"]["system"]
        for seed in range(1, config["description_runs"] + 1):
            print(f"Задание 2: описание, {version}, запуск {seed}", flush=True)
            text, cut = ask(
                system, fill(description_step["user"], headline=headline, facts=facts), description_step["params"], seed
            )
            problems = check_text(text, sample, checks, description_step["max_length"])
            if cut:
                problems.append("ответ обрезан по max_tokens")
            descriptions.setdefault(version, []).append(
                {"text": text, "problems": problems, "missing": missing_facts(text, checks["required_facts"])}
            )

    # В итог идёт вариант без замечаний, а среди таких самый полный
    best = min(descriptions["final"], key=lambda d: (len(d["problems"]), len(d["missing"])))

    lines = report_header("Задание 2. Маркетинговое описание товара")
    lines += ["## Итоговый результат", "", f"### {headline}", "", best["text"], ""]
    lines += ["Замечания проверки: " + ("; ".join(best["problems"]) or "нет") + ".", ""]
    lines += ["Не упомянуто: " + ("; ".join(best["missing"]) or "ничего из списка проверки") + ".", ""]
    lines += final_config_table(config["chain"])
    lines += ["## Шаг 0. Образец текста", "", "Товар придуман для этой работы.", "", *block(sample)]
    lines += ["## Шаг 1. Ключевые факты", "", *block(facts)]
    lost = missing_facts(facts, checks["required_facts"])
    total = len(checks["required_facts"])
    lines += [f"Сохранено фактов: {total - len(lost)} из {total}. Потеряно: {'; '.join(lost) or 'ничего'}.", ""]
    lines += temperature_section(config, headlines, sample, checks, limit)
    lines += [f"В описание пошёл первый заголовок без замечаний при рабочей температуре: «{headline}».", ""]
    lines += description_section(descriptions, description_step["first_version"]["system"])
    lines += ["## Промпты для копирования", "", "Вместо `{text}` вставляется образец, вместо `{facts}` и `{headline}` - ответы шагов 1 и 2.", ""]
    for step in config["chain"]:
        lines += prompt_for_copy(step["id"], step["system"], step["user"])
    save("task2_result.md", lines)


def final_config_table(chain):
    lines = [
        "## Конфигурация цепочки",
        "",
        "| Шаг | Вход | Температура | max_tokens | Почему так |",
        "|---|---|---|---|---|",
    ]
    for step in chain:
        params = step["params"]
        lines.append(f"| {step['id']} | {step['input']} | {params['temperature']} | {params['max_tokens']} | {step['why']} |")
    return lines + [""]


def temperature_section(config, headlines, sample, checks, limit):
    lines = ["## Шаг 2. Заголовок и температура", ""]
    names = {"first_version": "Первая версия промпта, без ограничений", "final": "Итоговая версия промпта"}
    for version, name in names.items():
        lines += [f"### {name}", ""]
        if version == "first_version":
            lines += [f"Промпт: «{config['chain'][1]['first_version']['system']}»", ""]
        lines += [
            "| Температура | Разных вариантов | Заголовки (в скобках число повторов) | Замечания проверки |",
            "|---|---|---|---|",
        ]
        for temperature in config["temperature_test"]["values"]:
            texts = headlines[version, temperature]
            unique = list(dict.fromkeys(texts))
            shown, notes = [], []
            for number, text in enumerate(unique, 1):
                flat = text.replace("\n", " / ").replace("|", "\\|")
                shown.append(f"{number}. {flat} ({texts.count(text)})")
                problems = check_text(text, sample, checks, limit)
                if problems:
                    notes.append(f"{number}: " + "; ".join(problems).replace("\n", " ").replace("|", "\\|"))
            lines.append(
                f"| {temperature} | {len(unique)} из {len(texts)} | {'<br>'.join(shown)} | {'<br>'.join(notes) or 'нет'} |"
            )
        lines.append("")
    return lines


def description_section(descriptions, first_prompt):
    lines = [
        "## Шаг 3. Описание",
        "",
        "Проверка ищет числа не из образца, типичные рекламные выдумки по списку слов и время работы без условия. "
        "Новую выдумку, которой нет в списке, она не заметит, поэтому тексты нужно ещё и читать.",
        "",
        "| Версия промпта | Описаний без замечаний |",
        "|---|---|",
    ]
    names = {"first_version": "Первая версия", "final": "Итоговая версия"}
    for version, name in names.items():
        items = descriptions[version]
        lines.append(f"| {name} | {sum(not d['problems'] for d in items)} из {len(items)} |")
    lines += ["", f"Промпт первой версии: «{first_prompt}» Итоговый промпт приведён в конце файла.", ""]
    for version, name in names.items():
        for number, item in enumerate(descriptions[version], 1):
            lines += [f"### {name}, запуск {number}", "", *block(item["text"])]
            lines += ["Замечания: " + ("; ".join(item["problems"]) or "нет") + ".", ""]
            lines += ["Не упомянуто: " + ("; ".join(item["missing"]) or "ничего") + ".", ""]
    return lines


# ---------- Запуск ----------

def save(name, lines):
    (HERE / name).write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"Готово: {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Прогон промптов лабораторной 4")
    parser.add_argument("--task", choices=["1", "2"], help="номер задания, без него выполняются оба")
    task = parser.parse_args().task
    print(f"Модель {MODEL}, адрес {BASE_URL}")
    try:
        if task != "2":
            run_task1()
        if task != "1":
            run_task2()
    except LLMError as error:
        sys.exit(f"Ошибка: {error}")


if __name__ == "__main__":
    main()
