"""Шаг 3 MVP: сопоставление числовых утверждений с онтологией (LLM, аналог function calling).

LLM выбирает metric_id, тип утверждения и период; код проверяет ответ и приводит период к
конвенции библиотеки метрик (те же правила, что `metrics.compute` / `default_start`).
"""

from __future__ import annotations

import re
from typing import Any

from dd_verifier.metrics import add_months, load_ontology
from dd_verifier.pipeline.llm import LLMClient, LLMRequest
from dd_verifier.pipeline.mvp.prompts import build_map_prompt, map_schema, map_system
from dd_verifier.pipeline.schema import NUMERIC_TYPES

TAG = "mvp.map"
PERIOD_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
GROWABLE = {"mrr", "arr", "active_customers", "acv"}  # уровни, рост которых считает библиотека
FLOW = {"revenue", "logo_churn"}
RETENTION = {"nrr", "grr"}


def _period(x: Any) -> str | None:
    return x if isinstance(x, str) and PERIOD_RE.match(x) else None


def map_request(doc: str, claims: list[dict], default_end: str, run: int) -> LLMRequest:
    return LLMRequest(
        tag=TAG,
        system=map_system(default_end),
        prompt=build_map_prompt(doc, claims, default_end),
        schema=map_schema(),
        run=run,
    )


def map_document(
    llm: LLMClient, doc: str, claims: list[dict], default_end: str, run: int
) -> list[dict | None] | None:
    """Ответ сопоставления по индексам утверждений; None — ответа ещё нет."""
    if not claims:
        return []
    resp = llm.complete(map_request(doc, claims, default_end, run))
    if resp is None:
        return None
    out: list[dict | None] = [None] * len(claims)
    for row in resp.get("mappings") or []:
        i = row.get("index") if isinstance(row, dict) else None
        if isinstance(i, int) and 0 <= i < len(claims) and out[i] is None:
            out[i] = row
    return out


def resolve_period(
    metric_id: str, ctype: str, claim: dict, llm_start: Any, llm_end: Any, default_end: str
) -> tuple[str | None, str]:
    """(period_start, period_end) по конвенции метрики.

    Конец: явный период из текста (парсер) → ответ LLM → период по умолчанию (P4).
    Начало: по виду метрики из текста; если текст не задаёт начала — ответ LLM, иначе
    `default_start` библиотеки.
    """
    end = (
        claim["text_period_end"]
        if claim.get("explicit_period")
        else _period(llm_end) or default_end
    )
    end = min(end, default_end) if not claim.get("is_future") else end
    t0 = claim.get("text_period_start") if claim.get("explicit_period") else None
    if ctype == "growth":
        if claim.get("yoy"):
            return add_months(end, -12), end
        base = add_months(t0, -1) if t0 else _period(llm_start)  # «in 2025» → база 2024-12
        if base is None or base >= end:  # вырожденное окно (база ≥ конца) — 12 месяцев
            llm = _period(llm_start)
            base = llm if llm and llm < end else add_months(end, -12)
        return base, end
    if metric_id in FLOW:
        if claim.get("yoy"):
            return add_months(end, -11), end
        if t0:
            return t0, end
        # Текст называет месяц без диапазона ('in December 2025'): начало — ответ LLM
        # (месяц или 12 месяцев), а не всегда 12 месяцев; без периода в тексте — как раньше.
        s = _period(llm_start) if claim.get("explicit_period") else None
        if s and add_months(end, -11) <= s <= end:
            return s, end
        return add_months(end, -11), end
    if metric_id in RETENTION:
        return add_months(end, -12), end
    return None, end


def apply_mapping(claim: dict, row: dict | None, default_end: str) -> dict:
    """Утверждение + ответ сопоставления → слоты для библиотеки метрик."""
    c = dict(claim)
    ids = {m["id"]: m for m in load_ontology()["metrics"]}
    metric_id = row.get("metric_id") if row else None
    if metric_id not in ids:
        c.update(claim_type="out_of_ontology", metric_id=None)
        c["period_start"], c["period_end"] = None, c["text_period_end"] or default_end
        c["map_reason"] = "метрика не сопоставлена с онтологией"
        return c
    ctype = row.get("claim_type") if row.get("claim_type") in NUMERIC_TYPES else c["claim_type"]
    if metric_id == "arr_growth":
        ctype = "growth"
    elif ctype == "growth" and metric_id == "arr":
        metric_id = "arr_growth"
    elif ctype == "growth" and metric_id not in GROWABLE:
        # Рост доли/потока библиотека не считает: не сравниваем множитель как уровень.
        c.update(claim_type="out_of_ontology", metric_id=None)
        c["period_start"], c["period_end"] = None, c["text_period_end"] or default_end
        c["map_reason"] = "рост метрики не поддерживается библиотекой"
        return c
    c["claim_type"], c["metric_id"] = ctype, metric_id
    c["period_start"], c["period_end"] = resolve_period(
        metric_id, ctype, c, row.get("period_start"), row.get("period_end"), default_end
    )
    unit = ids[metric_id]["unit"]
    c["unit"] = "x" if ctype == "growth" else ("share" if unit.startswith("share") else unit)
    c["llm_period"] = [row.get("period_start"), row.get("period_end")]
    return c
