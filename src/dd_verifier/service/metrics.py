"""Метрики Prometheus сервиса (мониторинг: дизайн-документ 3.3 и 4.3)."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

HTTP_REQUESTS = Counter(
    "ddv_http_requests_total", "HTTP-запросы к API", ["method", "route", "status"]
)
HTTP_LATENCY = Histogram(
    "ddv_http_request_seconds",
    "Время ответа API",
    ["method", "route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)
DEALS_SUBMITTED = Counter("ddv_deals_submitted_total", "Принятые сделки", ["created"])
DEALS_FINISHED = Counter("ddv_deals_finished_total", "Завершённые сделки", ["status"])
DEAL_SECONDS = Histogram(
    "ddv_deal_seconds",
    "Время прогона сделки воркером",
    buckets=(1, 2, 5, 10, 30, 60, 120, 300, 600, 1800, 3600),
)
QUEUE_WAIT = Histogram(
    "ddv_queue_wait_seconds",
    "Ожидание сделки в очереди",
    buckets=(0.1, 0.5, 1, 5, 10, 30, 60, 300, 900, 3600),
)
LLM_CALLS = Counter("ddv_llm_calls_total", "Вызовы LLM", ["model", "source"])
LLM_TOKENS = Counter("ddv_llm_tokens_total", "Токены LLM", ["model", "direction"])
DEAL_USD = Counter("ddv_llm_usd_total", "Оценка стоимости LLM, $", ["model"])
CLAIM_VERDICTS = Counter("ddv_claim_verdicts_total", "Вердикты утверждений", ["verdict"])
QUEUE_DEPTH = Gauge(
    "ddv_queue_depth", "Задачи в очереди", ["state"], multiprocess_mode="mostrecent"
)
RECHECKS = Counter("ddv_rechecks_total", "Перепроверки утверждений аналитиком (FR6)")
