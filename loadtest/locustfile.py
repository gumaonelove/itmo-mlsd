"""Нагрузочный тест API (сценарий A, дизайн-документ 4.3): работа аналитиков с готовыми сделками.

Смесь запросов повторяет работу аналитика с реестром: статус и реестр сделки, отчёт,
перепроверка утверждения (FR6) и повторная отправка архива (идемпотентный ответ).
Число пользователей растёт ступенями (`STEPS`), чтобы найти точку насыщения.

    uv run locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 --headless \
        --csv reports/load/api_w1 --csv-full-history

Перед запуском в сервисе должны быть готовые сделки (см. loadtest/pipeline_load.py prepare).
"""

from __future__ import annotations

import os
import random
from pathlib import Path

from locust import HttpUser, LoadTestShape, between, events, task

# (пользователей, секунд на ступени)
STEPS = [
    tuple(int(x) for x in s.split(":"))
    for s in os.environ.get("DDV_STEPS", "10:40,50:40,100:40,200:40,400:40,800:40").split(",")
]
SPAWN_RATE = float(os.environ.get("DDV_SPAWN_RATE", "100"))
ZIP = os.environ.get("DDV_ZIP")  # архив для повторной отправки (идемпотентный ответ)
DEALS: list[dict] = []


@events.test_start.add_listener
def load_deals(environment, **_):
    """Список готовых сделок и их утверждений — один раз на процесс locust."""
    import requests

    host = environment.host
    for d in requests.get(f"{host}/v1/deals", params={"limit": 100}, timeout=10).json():
        if d["status"] not in ("done", "partial"):
            continue
        rows = requests.get(f"{host}/v1/deals/{d['deal_id']}/registry", timeout=10).json()
        numeric = [r["claim_id"] for r in rows if r.get("metric_id")]
        DEALS.append({"id": d["deal_id"], "claims": numeric or [r["claim_id"] for r in rows]})
    if not DEALS:
        raise RuntimeError("в сервисе нет готовых сделок: запустите pipeline_load.py prepare")


class Analyst(HttpUser):
    """Аналитик: между действиями думает 0,5–1,5 с (≈ 1 запрос в секунду на пользователя)."""

    wait_time = between(0.5, 1.5)

    def on_start(self) -> None:
        self.zip = Path(ZIP).read_bytes() if ZIP else None

    def _deal(self) -> dict:
        return random.choice(DEALS)

    @task(35)
    def status(self) -> None:
        self.client.get(f"/v1/deals/{self._deal()['id']}", name="GET /v1/deals/{id}")

    @task(30)
    def registry(self) -> None:
        self.client.get(f"/v1/deals/{self._deal()['id']}/registry", name="GET /registry")

    @task(15)
    def report(self) -> None:
        self.client.get(f"/v1/deals/{self._deal()['id']}/report", name="GET /report")

    @task(15)
    def recheck(self) -> None:
        d = self._deal()
        month = random.choice(["2025-09", "2025-10", "2025-11", "2025-12"])
        self.client.post(
            f"/v1/deals/{d['id']}/claims/{random.choice(d['claims'])}/recheck",
            json={"period_end": month, "comment": "load test"},
            headers={"X-Analyst": "locust"},
            name="POST /recheck",
        )

    @task(5)
    def resubmit(self) -> None:
        if self.zip is None:
            return
        self.client.post(
            "/v1/deals",
            files={"file": ("deal.zip", self.zip, "application/zip")},
            data={"company_id": "tallybird"},
            name="POST /v1/deals (dup)",
        )


class Steps(LoadTestShape):
    """Ступенчатый рост числа пользователей."""

    def tick(self):
        t = self.get_run_time()
        elapsed = 0
        for users, seconds in STEPS:
            elapsed += seconds
            if t < elapsed:
                return users, SPAWN_RATE
        return None
