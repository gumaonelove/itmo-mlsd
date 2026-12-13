# DD Verifier

[![lint](https://github.com/gumaonelove/itmo-mlsd/actions/workflows/lint.yml/badge.svg)](https://github.com/gumaonelove/itmo-mlsd/actions/workflows/lint.yml)

**Автоматическая проверка утверждений стартапа по его документам и данным для due diligence венчурного фонда.**

Проект курса ML System Design (ИТМО, магистратура, 2026).

## Проблема

Аналитик венчурного фонда получает питч-дек и пресс-релизы стартапа, который привлекает раунд. Ему нужно понять, где компания говорит правду, где преувеличивает, а где ошибается.

Пример: Pantrio, B2B SaaS для учёта запасов в ресторанах, раунд Series A. Компания заявляет: «ARR вырос в 3 раза». Аналитик проверяет это по базе инвойсов, когортам и меморандуму CFO. Вручную такая проверка занимает дни, поэтому многие утверждения принимаются на веру.

## Решение

DD Verifier принимает документы стартапа и data room и строит **реестр утверждений**:

```text
питч-дек, пресс-релизы ─┐
                         ├─► извлечение утверждений ─► план проверки ─► расчёт по данным ─► вердикт + доказательства
data room (инвойсы,     ─┘        (LLM)                  (LLM)            (SQL, без LLM)        (вердикт: правила P5 в коде;
когорты, меморандум CFO)                                                                         объяснение: LLM-верификатор)
```

По каждому утверждению реестр содержит:

- вердикт: `SUPPORTED`, `EXAGGERATED`, `CONTRADICTED`, `NOT_ENOUGH_DATA` или `UNVERIFIABLE`;
- пересчитанное значение и отклонение от заявленного;
- доказательства: SQL-расчёт и цитаты со ссылкой на страницу;
- черновик вопроса фаундерам (отправляет аналитик).

Числа считает только детерминированный код. LLM отвечает за язык: извлекает утверждения, выбирает метрику и объясняет результат. Финальное решение остаётся за аналитиком.

Подробности: **[дизайн-документ](docs/ml_system_design_doc.md)**.

## Статус

| ДЗ | Содержание | Ветка | Статус |
| --- | --- | --- | --- |
| 1 | Сетап репозитория (ruff, pre-commit, CI); дизайн-документ: цели, требования, скоуп, предпосылки, постановка задачи, блок-схема | `hw_1` | принято ([PR #1](https://github.com/gumaonelove/itmo-mlsd/pull/1)) |
| 2 | EDA (названия KPI в проспектах SEC, реальная выгрузка инвойсов, синтетический data room); онтология метрик, библиотека метрик, генератор синтетики с каталогом расхождений; дизайн-документ v0.4: раздел [2.3 «Этапы решения задачи»](docs/ml_system_design_doc.md#23-этапы-решения-задачи) | `hw_2` | принято ([PR #2](https://github.com/gumaonelove/itmo-mlsd/pull/2)) |
| 3 | Предобработка документов; бейзлайны (константа, правила B0, «LLM в лоб» B1) и MVP-пайплайн; оценка на dev и стресс-тест на перефразированных документах; дизайн-документ v0.7: раздел [3 «Подготовка пилота»](docs/ml_system_design_doc.md#3-подготовка-пилота) | `hw_3` | принято ([PR #3](https://github.com/gumaonelove/itmo-mlsd/pull/3)) |
| 4 | Сервис инференса: HTTP API (FastAPI), очередь сделок и воркеры, перепроверка утверждения аналитиком, отчёт, Docker; нагрузочное тестирование; дизайн-документ v0.8: раздел [4 «Внедрение»](docs/ml_system_design_doc.md#4-внедрение) | `hw_4` | на ревью |
| 5+ | Golden set v1 и финальная оценка на holdout (гейт G1), анализ ошибок, калибровка уверенности | `hw_n` | — |

Где смотреть ДЗ №4:

- раздел дизайн-документа: [4 «Внедрение»](docs/ml_system_design_doc.md#4-внедрение) — архитектура и API (4.1), инфраструктура (4.2), требования и нагрузочное тестирование (4.3), безопасность, издержки, интеграции, риски (4.4–4.8);
- код сервиса: [`src/dd_verifier/service/`](src/dd_verifier/service/) (`app.py` — API, `worker.py` — воркер, `store.py` — сделки и очередь, `engine.py` — прогон и перепроверка, `report.py` — отчёт), настройки — [`configs/service.yaml`](configs/service.yaml), тесты — [`tests/test_service.py`](tests/test_service.py);
- развёртывание: [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml);
- нагрузочное тестирование: сценарии в [`loadtest/`](loadtest/), результаты и графики — [`reports/load/README.md`](reports/load/README.md).

Где смотреть ДЗ №3:

- результаты и выводы: [`reports/experiments/README.md`](reports/experiments/README.md), полные таблицы — [`reports/experiments/hw3_dev_tables.md`](reports/experiments/hw3_dev_tables.md);
- код: предобработка и системы — [`src/dd_verifier/pipeline/`](src/dd_verifier/pipeline/) (`preprocess.py`, `b0.py`, `b1.py`, `mvp/`), оценка — [`src/dd_verifier/evaluation/`](src/dd_verifier/evaluation/), раннер экспериментов — [`src/dd_verifier/experiments/`](src/dd_verifier/experiments/), конфигурации — [`configs/experiments.yaml`](configs/experiments.yaml);
- раздел о пилоте: [дизайн-документ, раздел 3](docs/ml_system_design_doc.md#3-подготовка-пилота); итоги этапа 2 — [там же, «Результат этапа 2»](docs/ml_system_design_doc.md#результат-этапа-2).

Где смотреть ДЗ №2:

- сводка EDA и главные находки: [`reports/eda/README.md`](reports/eda/README.md). Ноутбуки хранятся без выводов ячеек (хук `nbstripout`), поэтому числа, графики и выводы смотрите в отчётах;
- отчёты: [01 — названия KPI в проспектах SEC](reports/eda/01_sec_claims.md), [02 — реальная выгрузка инвойсов как прокси биллинга](reports/eda/02_billing_proxy.md), [03 — синтетический data room](reports/eda/03_synthetic_dataroom.md);
- реальные случаи завышения метрик для каталога: [`docs/real_world_cases.md`](docs/real_world_cases.md);
- карточка данных: [`data/README.md`](data/README.md);
- этапы решения задачи: [дизайн-документ, раздел 2.3](docs/ml_system_design_doc.md#23-этапы-решения-задачи).

Не готово:

- финальная оценка на holdout и решение по гейту G1: holdout закрыт до заморозки golden set v1 (этап 3 дизайн-документа), метрики ДЗ №3 — только dev;
- вторая часть EDA 01 — корпус KPI-предложений из проспектов SEC (квалификаторы, периоды, определения). Частоты терминов и список проспектов уже есть; для скачивания документов архив SEC требует контакт в User-Agent, его задаёт автор (см. ниже).

## Структура репозитория

```text
.
├── docs/
│   ├── ml_system_design_doc.md   # дизайн-документ ML-системы
│   └── real_world_cases.md       # реальные случаи завышения метрик → каталог расхождений
├── configs/
│   ├── service.yaml              # настройки сервиса инференса: модель, потолки, лимиты входа
│   ├── ontology.yaml             # онтология метрик: определения, варианты компании, допуски P5
│   ├── discrepancy_catalog.yaml  # каталог посаженных расхождений D01–D11, H01–H04, N01–N02, U01, F01
│   ├── synth.yaml                # 15 синтетических компаний (dev / holdout), seed, шум
│   ├── b0_keywords.yaml          # словарь бейзлайна B0: ключевые слова → метрики онтологии
│   └── experiments.yaml          # конфигурации экспериментов этапа 2
├── src/dd_verifier/
│   ├── metrics/                  # библиотека метрик (pandas + SQL для DuckDB) и правила допусков
│   ├── data/                     # загрузчики data room и 25 проверок качества
│   ├── synth/                    # генератор синтетического data room (CLI: python -m dd_verifier.synth)
│   ├── pipeline/                 # предобработка, бейзлайны B0 и B1, MVP-пайплайн, LLM-клиент с кэшем
│   ├── evaluation/               # сопоставление с эталоном, метрики, функция потерь, бутстреп
│   ├── experiments/              # раннер экспериментов и отчёт (CLI: python -m dd_verifier.experiments)
│   └── service/                  # сервис инференса: API, очередь, воркер, CLI (python -m dd_verifier.service)
├── tests/                        # pytest: метрики, генератор, предобработка, системы, оценка
├── loadtest/                     # нагрузочное тестирование сервиса: locust, конвейер, объём data room
├── deploy/                       # конфигурация Prometheus для docker compose
├── scripts/                      # скачивание реальных данных, сборка стресс-сплита dev_paraphrase
│   └── audit/                    # независимый пересчёт эталона dev вне библиотеки (pandas и SQL)
├── experiments/
│   ├── llm_cache/                # кэш ответов LLM: эксперименты воспроизводятся без доступа к моделям
│   └── registry.jsonl            # реестр экспериментов: конфиг, хэши данных и кода, метрики
├── notebooks/                    # ноутбуки EDA (выводы очищаются при коммите)
├── reports/
│   ├── eda/                      # отчёты EDA с выводами
│   ├── experiments/              # результаты бейзлайнов и MVP на dev (ДЗ №3)
│   ├── load/                     # нагрузочное тестирование сервиса (ДЗ №4)
│   └── figures/                  # графики EDA
├── data/
│   ├── README.md                 # карточка данных
│   ├── reference/                # небольшие производные данные (в git): EDA, перефразированные документы
│   ├── synthetic/                # генерируется, в git не попадает
│   └── external/                 # скачивается скриптами, в git не попадает
├── .github/workflows/            # CI на каждый пуш: lint.yml (pre-commit) и tests.yml (pytest)
├── .pre-commit-config.yaml       # хуки: ruff, базовые проверки, uv-lock, nbstripout
├── Dockerfile, docker-compose.yml  # образ сервиса и локальное развёртывание
├── pyproject.toml                # метаданные, зависимости, настройки ruff
├── uv.lock                       # зафиксированные версии зависимостей
├── CONTRIBUTING.md               # как пользоваться линтерами и git-процесс
└── README.md
```

## Быстрый старт для разработки

Нужен [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone git@github.com:gumaonelove/itmo-mlsd.git
cd itmo-mlsd
uv sync                               # окружение + dev-зависимости
uv run pre-commit install             # git-хук перед каждым коммитом
uv run pre-commit run --all-files     # прогнать все проверки вручную
```

Подробнее о линтерах, хуках и git-процессе: [CONTRIBUTING.md](CONTRIBUTING.md).

## Как воспроизвести данные и EDA

Из корня репозитория:

```bash
uv sync
# синтетический data room: 15 компаний за ~4 с → data/synthetic/
uv run python -m dd_verifier.synth --config configs/synth.yaml --out data/synthetic
uv run pytest -q                      # 278 тестов: метрики, допуски, загрузчики, генератор, системы, оценка, сервис
# реальная выгрузка инвойсов UCI Online Retail II (CC BY 4.0): ~2,5 мин → data/external/
uv run python scripts/fetch_online_retail.py
# ноутбуки EDA; графики пишутся в reports/figures/
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_sec_claims.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_eda_billing_proxy.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/03_eda_synthetic_dataroom.ipynb
# корпус предложений SEC (вторая часть EDA 01): нужен свой контакт в User-Agent, только через переменную окружения
SEC_USER_AGENT="Имя Фамилия e-mail" uv run python scripts/fetch_sec_claims.py
```

Разработка и EDA читают только `data/synthetic/dev/*` и агрегаты `data/synthetic/holdout_summary.json`. Каталоги holdout-компаний не открываются до финальной оценки.

## Как воспроизвести эксперименты ДЗ №3

```bash
uv sync
uv run python -m dd_verifier.synth --config configs/synth.yaml --out data/synthetic   # данные (если ещё нет)
uv run python scripts/build_paraphrase_split.py        # стресс-сплит dev_paraphrase из data/reference/paraphrase/
uv run python -m dd_verifier.experiments run --replay-only   # все конфигурации → reports/experiments/
```

`--replay-only` берёт ответы LLM из кэша `experiments/llm_cache/` и не обращается к моделям: прогон занимает около 4 минут (в основном бутстреп) и не требует ключей. Без этого флага конфигурации с локальной моделью (`mvp_fs3_glm*`) при промахе кэша вызывают [Ollama](https://ollama.com/) на `localhost:11434`. Как получены ответы Claude и какие у этого ограничения — в [`reports/experiments/README.md`](reports/experiments/README.md).

Эксперименты читают только dev-компании. Holdout остаётся закрытым до заморозки golden set v1 (этап 3 дизайн-документа).

## Как запустить сервис инференса (ДЗ №4)

```bash
uv sync
uv run python -m dd_verifier.synth --config configs/synth.yaml --out data/synthetic   # few-shot примеры (dev)
uv run python -m dd_verifier.service all --port 8000   # API + воркер в одном процессе
```

В другом терминале — отправить сделку и забрать результат:

```bash
uv run python -m dd_verifier.service pack data/synthetic/dev/pantrio /tmp/pantrio.zip
curl -s -F file=@/tmp/pantrio.zip -F company_id=pantrio localhost:8000/v1/deals   # → {"deal_id": ..., "status": "queued"}
curl -s localhost:8000/v1/deals/<deal_id>            # status: done, статистика прогона
curl -s localhost:8000/v1/deals/<deal_id>/report     # отчёт аналитику (Markdown)
curl -s -X POST -H 'Content-Type: application/json' -d '{"period_start": "2025-06"}' \
  localhost:8000/v1/deals/<deal_id>/claims/c004/recheck   # FR6: перепроверка с правкой аналитика
```

По умолчанию модель — Claude в режиме `replay`: ответы берутся из кэша `experiments/llm_cache/`, поэтому dev-компании прогоняются без сети и ключей. Для новой сделки нужна живая модель: `DDV_MODEL=deepseek-flash` (DeepSeek V4.1 Flash по API, ключ `DEEPSEEK_API_KEY` в окружении или в `.env`, см. `.env.example`) или `DDV_MODEL=glm-4.7-flash` (локально через [Ollama](https://ollama.com/) на `localhost:11434`). Модель можно задать и на сделку: поле `model` в `POST /v1/deals`. Swagger — на `localhost:8000/docs`. В Docker: `docker compose up -d --build` (API на `:8000`, воркер отдельным контейнером, `--scale worker=N`). Без HTTP: `uv run python -m dd_verifier.service verify data/synthetic/dev/pantrio --report report.md`.

## Процесс сдачи ДЗ

Каждое ДЗ — отдельная ветка `hw_<n>` и Pull Request в `main`. В reviewers добавляются ментор и два кросс-ревьюера. Мерж после аппрува и зелёного CI.

## Автор

Булат Гумеров · [@gumaonelove](https://github.com/gumaonelove)
