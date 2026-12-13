"""Воркер: берёт сделки из файловой очереди и прогоняет MVP-пайплайн.

Процессы воркеров независимы от API и друг от друга; масштабирование — числом процессов
(`docker compose up --scale worker=N`) и `worker_concurrency` внутри процесса. Задача
захватывается атомарно, во время прогона аренда продлевается heartbeat-ом; упавшая задача
повторяется до `max_attempts` раз, затем сделка получает статус failed.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor

from dd_verifier.service import metrics as m
from dd_verifier.service.engine import Engine
from dd_verifier.service.report import render_report
from dd_verifier.service.settings import Settings
from dd_verifier.service.store import DealStore, now

log = logging.getLogger("dd_verifier.worker")


class Worker:
    def __init__(
        self,
        settings: Settings,
        store: DealStore | None = None,
        engine: Engine | None = None,
        concurrency: int | None = None,
    ) -> None:
        self.settings = settings
        self.store = store or DealStore(settings)
        self.engine = engine or Engine(settings)
        self.concurrency = max(1, int(concurrency or settings.worker_concurrency))
        self.worker_id = f"{os.uname().nodename}:{os.getpid()}"
        self._active: set[str] = set()
        self._lock = threading.Lock()

    # --- одна сделка ------------------------------------------------------------------------

    def process(self, deal_id: str) -> str:
        """Прогнать сделку (она уже захвачена из очереди). Вернуть итоговый статус."""
        store = self.store
        deal = store.get(deal_id)
        if deal["status"] in ("done", "partial"):
            # дубль задачи уже готовой сделки (например, после возврата аренды): не считаем заново
            store.event(deal_id, "duplicate_skipped", worker=self.worker_id)
            store.release(deal_id)
            return deal["status"]
        attempts = int(deal.get("attempts", 0)) + 1
        started = now()
        m.QUEUE_WAIT.observe(max(0.0, started - float(deal.get("updated_at") or started)))
        store.update(
            deal_id, status="running", attempts=attempts, started_at=started, worker=self.worker_id
        )
        store.event(deal_id, "started", worker=self.worker_id, attempt=attempts)
        t0 = time.monotonic()
        try:
            rows, stats, warnings = self.engine.run_deal(
                store.deal_dir(deal_id) / "input",
                deal["company_id"],
                deal.get("model"),
                deal.get("pipeline"),
            )
        except Exception as exc:
            log.exception("deal %s failed", deal_id)
            err = f"{type(exc).__name__}: {exc}"
            if attempts < self.settings.max_attempts:
                store.update(deal_id, status="queued", error=err)
                store.event(deal_id, "retry", error=err, trace=traceback.format_exc(limit=5))
                store.release(deal_id)
                store.enqueue(deal_id)
                return "queued"
            store.update(deal_id, status="failed", error=err, finished_at=now())
            store.event(deal_id, "failed", error=err)
            store.release(deal_id)
            m.DEALS_FINISHED.labels("failed").inc()
            return "failed"

        status = "partial" if warnings else "done"
        store.save_registry(deal_id, rows)
        deal = store.update(
            deal_id,
            status=status,
            finished_at=now(),
            stats=stats,
            warnings=list(deal.get("warnings") or []) + warnings,
            error=None,
        )
        (store.deal_dir(deal_id) / "report.md").write_text(
            render_report(deal, rows), encoding="utf-8"
        )
        store.event(deal_id, "finished", status=status, stats=stats)
        store.release(deal_id)

        model = deal.get("model") or ""
        m.DEALS_FINISHED.labels(status).inc()
        m.DEAL_SECONDS.observe(time.monotonic() - t0)
        m.LLM_CALLS.labels(model, "cache").inc(stats["llm_cache_hits"])
        m.LLM_CALLS.labels(model, "backend").inc(
            stats["llm_calls"] - stats["llm_cache_hits"] - stats["llm_pending"]
        )
        m.LLM_TOKENS.labels(model, "input").inc(stats["input_tokens"])
        m.LLM_TOKENS.labels(model, "output").inc(stats["output_tokens"])
        m.DEAL_USD.labels(model).inc(stats["usd_estimate"])
        for verdict, n in stats["verdicts"].items():
            m.CLAIM_VERDICTS.labels(verdict).inc(n)
        return status

    # --- цикл -------------------------------------------------------------------------------

    def _heartbeat_loop(self, stop: threading.Event) -> None:
        period = max(1.0, self.settings.lease_seconds / 4)
        while not stop.wait(period):
            with self._lock:
                active = list(self._active)
            for deal_id in active:
                self.store.heartbeat(deal_id)

    def _run(self, deal_id: str) -> None:
        try:
            self.process(deal_id)
        finally:
            with self._lock:
                self._active.discard(deal_id)

    def run_once(self) -> str | None:
        """Взять и синхронно обработать одну задачу (тесты, CLI)."""
        self.store.requeue_stale()
        deal_id = self.store.claim()
        if deal_id is None:
            return None
        with self._lock:
            self._active.add(deal_id)
        self._run(deal_id)
        return deal_id

    def serve(self, stop: threading.Event | None = None) -> None:
        stop = stop or threading.Event()
        hb = threading.Thread(target=self._heartbeat_loop, args=(stop,), daemon=True)
        hb.start()
        log.info("worker %s: concurrency=%d", self.worker_id, self.concurrency)
        futures: list[Future] = []
        last_reap = 0.0
        with ThreadPoolExecutor(max_workers=self.concurrency, thread_name_prefix="deal") as pool:
            while not stop.is_set():
                futures = [f for f in futures if not f.done()]
                if time.monotonic() - last_reap > self.settings.lease_seconds / 2:
                    self.store.requeue_stale()
                    last_reap = time.monotonic()
                if len(futures) < self.concurrency:
                    deal_id = self.store.claim()
                    if deal_id is not None:
                        with self._lock:
                            self._active.add(deal_id)
                        futures.append(pool.submit(self._run, deal_id))
                        continue
                stop.wait(self.settings.poll_interval)
