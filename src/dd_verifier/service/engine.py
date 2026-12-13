"""Инференс по одной сделке: MVP-пайплайн, потолки бюджета, реестр и перепроверка (FR6).

Модуль не знает про HTTP и очередь: его вызывают воркер (полный прогон), API (перепроверка
одного утверждения) и CLI `verify` (офлайн-прогон по каталогу).
"""

from __future__ import annotations

import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dd_verifier.data import load_data_room, load_documents
from dd_verifier.metrics import load_ontology
from dd_verifier.metrics.core import DataRoom
from dd_verifier.pipeline import mvp
from dd_verifier.pipeline.llm import CachedClient, LLMCache, LLMRequest, make_backend
from dd_verifier.pipeline.mvp.retrieve import find_definition
from dd_verifier.pipeline.mvp.verdict import confidence, explain, judge
from dd_verifier.pipeline.schema import (
    ALL_VERDICTS,
    CLAIM_TYPES,
    FLAG_VERDICTS,
    NUMERIC_TYPES,
    QUALIFIERS,
    RunContext,
)
from dd_verifier.service.settings import Settings

PERIOD_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
EDITABLE = ("claim_type", "metric_id", "claimed_value", "unit", "qualifier")
PERIODS = ("period_start", "period_end")


@dataclass
class BudgetedClient:
    """Обёртка LLM-клиента с потолками времени и $ на сделку (1.2, 3.3).

    После превышения потолка вызовы не выполняются: `complete` возвращает None, MVP пропускает
    шаг (документ без извлечения не даёт строк), а сделка получает статус partial с причиной.
    """

    inner: CachedClient
    budget_seconds: float
    budget_usd: float
    price_in: float
    price_out: float
    started: float = field(default_factory=time.monotonic)
    exceeded: str | None = None
    skipped: int = 0

    @property
    def model(self) -> str:
        return self.inner.model

    @property
    def usd(self) -> float:
        s = self.inner.stats
        return s.input_tokens * self.price_in / 1e6 + s.output_tokens * self.price_out / 1e6

    def _check(self) -> None:
        if self.exceeded:
            return
        if time.monotonic() - self.started > self.budget_seconds:
            self.exceeded = f"потолок времени {self.budget_seconds:g} с"
        elif self.usd > self.budget_usd:
            self.exceeded = f"потолок ${self.budget_usd:g}"

    def complete(self, req: LLMRequest) -> dict[str, Any] | None:
        self._check()
        if self.exceeded:
            self.skipped += 1
            return None
        return self.inner.complete(req)


class Engine:
    """Общие для всех сделок ресурсы процесса: кэши LLM по моделям и пул few-shot примеров."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._caches: dict[str, LLMCache] = {}
        self._lock = threading.Lock()
        root = Path(settings.fewshot_root)
        self.fewshot_pool = (
            sorted(d for d in root.iterdir() if (d / "gold" / "claims.jsonl").exists())
            if root.exists()
            else []
        )
        self.metric_ids = {m["id"] for m in load_ontology()["metrics"]}

    def _client(self, model: str) -> CachedClient:
        mcfg = self.settings.model_config(model)
        client = CachedClient(
            model=model,
            backend=make_backend(mcfg, self.settings.ollama_host),
            cache_dir=self.settings.llm_cache_dir,
            backend_model=mcfg.get("ollama_name") or mcfg.get("api_model"),
        )
        # Один кэш на модель в процессе: не перечитывать JSONL на каждую сделку.
        with self._lock:
            client.cache = self._caches.setdefault(model, client.cache)
        return client

    def run_deal(
        self,
        input_dir: Path,
        company_id: str,
        model: str | None = None,
        pipeline: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
        """Полный прогон: (строки реестра, статистика, предупреждения)."""
        model = model or self.settings.model
        cfg = dict(self.settings.pipeline if pipeline is None else pipeline)
        t0 = time.monotonic()
        # цена модели из её описания, иначе общая (для оценки $ и потолка бюджета)
        price = self.settings.model_config(model).get("price_per_mtok") or {}
        price = {**self.settings.price_per_mtok, **price}
        client = BudgetedClient(
            self._client(model),
            budget_seconds=self.settings.budget_seconds,
            budget_usd=self.settings.budget_usd,
            price_in=float(price.get("input", 0.0)),
            price_out=float(price.get("output", 0.0)),
        )
        ctx = RunContext(
            llm=client,
            run=0,
            config=cfg,
            # leave-one-company-out и в эксплуатации: свою компанию в примеры не берём
            fewshot_dirs=[d for d in self.fewshot_pool if d.name != company_id],
        )
        preds = mvp.predict_company(Path(input_dir), ctx)
        rows = []
        for i, p in enumerate(preds, start=1):
            row = p.to_dict()
            row.update(claim_id=f"c{i:03d}", company_id=company_id, model=model)
            rows.append(row)

        warnings: list[str] = []
        inner = client.inner
        if inner.pending:
            warnings.append(
                f"нет {len(inner.pending)} ответов LLM в кэше (replay): часть документов "
                "не обработана"
            )
        if client.exceeded:
            warnings.append(f"сработал {client.exceeded}: пропущено {client.skipped} вызовов LLM")
        s = inner.stats
        verdicts = Counter(r["verdict"] for r in rows)
        stats = {
            "seconds": round(time.monotonic() - t0, 3),
            "n_claims": len(rows),
            "verdicts": dict(verdicts),
            "flags": sum(verdicts[v] for v in FLAG_VERDICTS),
            "llm_calls": s.calls,
            "llm_cache_hits": s.cache_hits,
            "llm_pending": s.pending,
            "llm_seconds": round(s.seconds, 2),
            "input_tokens": s.input_tokens,
            "output_tokens": s.output_tokens,
            "usd_estimate": round(client.usd, 4),
            "budget_exceeded": client.exceeded,
        }
        return rows, stats, warnings

    # --- FR6: перепроверка одного утверждения без LLM -----------------------------------------

    def validate_overrides(self, overrides: dict[str, Any]) -> None:
        ct = overrides.get("claim_type")
        if ct is not None and ct not in CLAIM_TYPES:
            raise ValueError(f"claim_type: одно из {CLAIM_TYPES}")
        mid = overrides.get("metric_id")
        if mid is not None and mid not in self.metric_ids:
            raise ValueError(f"metric_id {mid!r} нет в онтологии")
        q = overrides.get("qualifier")
        if "qualifier" in overrides and q not in QUALIFIERS:
            raise ValueError(f"qualifier: одно из {QUALIFIERS}")
        for k in PERIODS:
            v = overrides.get(k)
            if v is not None and not PERIOD_RE.match(str(v)):
                raise ValueError(f"{k}: формат YYYY-MM")
        v = overrides.get("verdict")
        if v is not None and v not in ALL_VERDICTS:
            raise ValueError(f"verdict: одно из {ALL_VERDICTS}")

    def recheck(
        self, dr: DataRoom, memo: str | None, row: dict[str, Any], overrides: dict[str, Any]
    ) -> dict[str, Any]:
        """Пересчитать утверждение с правками аналитика с шага сопоставления (FR6).

        Параметры расчёта (метрика, период, значение) меняют расчёт — вердикт снова дают
        правила P5 в коде. Явный `verdict` аналитика записывается рядом как `analyst_verdict`
        и не подменяет вердикт системы: в логе правок видно, где человек с ней не согласился.
        """
        self.validate_overrides(overrides)
        c = {k: row.get(k) for k in (*EDITABLE, *PERIODS, "doc", "location", "quote")}
        for k in (*EDITABLE, *PERIODS):
            if k in overrides:
                c[k] = overrides[k]
        c["evidence"] = {}
        c = judge(dr, c)
        if c.get("metric_id") and c["claim_type"] in NUMERIC_TYPES:
            c["evidence"]["definition"] = find_definition(
                memo, c["metric_id"], None, int(self.settings.pipeline.get("bm25_k", 2))
            )
        new = dict(row)
        for k in (
            *EDITABLE,
            *PERIODS,
            "verdict",
            "computed_value",
            "delta",
            "company_variant",
            "evidence",
        ):
            new[k] = c.get(k)
        new["explanation"] = explain(c)
        new["confidence"] = confidence(c)
        new["edited"] = True
        if overrides.get("verdict"):
            new["analyst_verdict"] = overrides["verdict"]
        return new


def load_deal_inputs(input_dir: Path) -> tuple[DataRoom, str | None]:
    """Data room и меморандум сделки (для перепроверки)."""
    dr = load_data_room(input_dir)
    return dr, load_documents(input_dir).get(mvp.MEMO)
