# Нагрузочное тестирование сервиса DD Verifier (ДЗ №4)

Выводы и требования — в [дизайн-документе, 4.3](../../docs/ml_system_design_doc.md#43-требования-к-работе-системы). Здесь — как воспроизвести и где сырые данные.

## Стенд

Apple M4 Max (16 ядер CPU, 48 ГБ RAM), macOS. **Питание от батареи, режим энергосбережения**: вызовы GLM в нём примерно в 2,1 раза медленнее, чем в ДЗ №3 при тех же токенах (18,8 против 8,8 с на извлечение). Сервис запущен процессами без Docker, генератор нагрузки на той же машине. Каждый прогон — на чистом рабочем каталоге.

## Сценарии и воспроизведение

Из корня репозитория, после `uv sync` и генерации синтетики (`python -m dd_verifier.synth`):

| Сценарий | Команда | Сырые результаты |
| --- | --- | --- |
| A. API: смесь запросов аналитика, ступени 10 → 800 пользователей, 1 и 4 процесса uvicorn | `bash loadtest/run_bench.sh api` | `a_api_w{1,4}_stats*.csv` (locust), `a_api_w{1,4}.metrics.txt` (Prometheus после прогона) |
| A'. Предел 4 процессов: 800 → 3 200 пользователей | `bash loadtest/run_bench.sh api-high` | `a_api_w4_high_stats*.csv` |
| B. Конвейер: 24 сделки по 286 тыс. строк инвойсов, 1/2/4 воркера | `bash loadtest/run_bench.sh pipeline` | `b_pipeline_w{1,2,4}.json` |
| C. LLM: 5 dev-компаний, пустой кэш: GLM-4.7-flash (Ollama), 1 и 2 сделки параллельно; DeepSeek V4.1 Flash (API), 1 и 5 | `bash loadtest/run_bench.sh llm`; `MODEL=deepseek-flash CONC="1 5" bash loadtest/run_bench.sh llm` (ключ — `DEEPSEEK_API_KEY` в окружении или `.env`); качество — `uv run python loadtest/eval_registries.py <workdir>` | `c_llm_<модель>_c<N>.json`, `c_quality.json` |
| D. Объём data room: 9,5 тыс. → 2 млн строк инвойсов | `uv run python loadtest/scale_dataroom.py --factors 1 10 30 60 105 210 --out reports/load/d_scale.json` | `d_scale.json` |
| Сводка и графики | `uv run python loadtest/plot_results.py` | [`summary.md`](summary.md), `reports/figures/hw4_load_*.png` |

Файлы сценариев: [`locustfile.py`](../../loadtest/locustfile.py) (A), [`pipeline_load.py`](../../loadtest/pipeline_load.py) (B, C и подготовка сделок), [`scale_dataroom.py`](../../loadtest/scale_dataroom.py) (D), [`run_bench.sh`](../../loadtest/run_bench.sh) (запуск сервиса и прогонов).

## Графики

![API](../figures/hw4_load_api.png)

![Конвейер и объём data room](../figures/hw4_load_pipeline.png)

## Что нашёл тест

Первый прогон сценария C выявил ошибку в очереди: `rename` сохраняет время изменения файла, поэтому задача, которая ждала в очереди дольше аренды (120 с), сразу после захвата выглядела как просроченная, возвращалась в очередь и прогонялась второй раз. Исправлено: захват идёт через временное имя со свежей отметкой аренды, а дубль задачи уже готовой сделки пропускается. Добавлены регрессионные тесты (`tests/test_service.py`), сценарий C перезапущен. Сценарии A, B и D ошибку не затрагивали: там ожидание в очереди было меньше 25 с.
