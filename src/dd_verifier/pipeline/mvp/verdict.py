"""Шаги 5–7 MVP: расчёт и вердикт (код), атрибуция варианта, объяснение, уверенность.

Уверенность (упрощённые сигналы этапа 4), произведение множителей, начиная с 1.0:
- ×0.6 — сэмплы извлечения расходились в слотах; ×agreement — утверждение есть не во всех;
- ×0.8 — цитата починена (не точная подстрока ответа LLM);
- ×0.7 — |δ| у порога P5: в пределах ±25% от нижнего или верхнего порога;
- ×0.8 — метрика не сопоставлена с онтологией (NOT_ENOUGH_DATA по решению LLM);
- ×0.8 — цитата встречается в нескольких местах документа: ссылка на слайд неоднозначна.
"""

from __future__ import annotations

from dd_verifier.metrics import (
    NotEnoughData,
    evaluate_claim,
    load_ontology,
    metric_sql,
    tolerance_for,
)
from dd_verifier.metrics.core import DataRoom
from dd_verifier.pipeline.schema import FLAG_VERDICTS, NUMERIC_TYPES

NEAR_THRESHOLD = 0.25


def _variants(metric_id: str) -> list[str]:
    for m in load_ontology()["metrics"]:
        if m["id"] == metric_id:
            return [v["variant_id"] for v in m.get("company_variants") or []]
    return []


def attribute_variant(dr: DataRoom, claim: dict) -> tuple[str | None, float | None]:
    """Вариант компании, воспроизводящий заявленное в пределах нижнего порога P5 (ближайший)."""
    best: tuple[float, str, float] | None = None
    for v in _variants(claim["metric_id"]):
        try:
            chk = evaluate_claim(dr, claim, variant=v)
        except (KeyError, ValueError, NotEnoughData):
            continue
        if chk.verdict == "SUPPORTED" and chk.actual is not None:
            size = abs(chk.delta) if chk.delta is not None else 0.0
            if best is None or size < best[0]:
                best = (size, v, chk.actual)
    return (best[1], best[2]) if best else (None, None)


def _fmt(value: float | None, unit: str | None) -> str:
    if value is None:
        return "—"
    if unit == "USD":
        return f"${value:,.0f}"
    if unit == "x":
        return f"×{value:.2f}"
    if unit == "share":
        return f"{value * 100:.1f}%"
    return f"{value:g}"


def _fmt_delta(metric_id: str, delta: float | None, as_growth: bool) -> str:
    if delta is None:
        return ""
    tol = tolerance_for(kind="growth") if as_growth else tolerance_for(metric_id)
    return f"{delta:+.2f} п.п." if tol.mode == "pp" else f"{delta:+.1%}"


def explain(c: dict) -> str:
    """Объяснение по шаблону: все числа подставляет код."""
    verdict, ctype = c["verdict"], c["claim_type"]
    if ctype == "customer_mention":
        return (
            f"Клиент «{c['claimed_value']}»: {c['evidence'].get('reason', '')}; вердикт {verdict}."
        )
    if verdict in ("UNVERIFIABLE", "FACTUAL_OUT_OF_SCOPE") or c.get("computed_value") is None:
        return f"{verdict}: {c['evidence'].get('reason', '')}."
    unit = c.get("unit")
    as_growth = ctype == "growth"
    text = (
        f"Заявлено {_fmt(c['claimed_value'], unit)}, по стандартному определению "
        f"{_fmt(c['computed_value'], unit)} (δ {_fmt_delta(c['metric_id'], c['delta'], as_growth)})"
        f" → {verdict}"
    )
    if c.get("company_variant"):
        text += (
            f"; вариант компании {c['company_variant']} даёт {_fmt(c.get('variant_value'), unit)}"
        )
        defs = c["evidence"].get("definition") or []
        if defs:
            text += f" — определение в меморандуме, стр. {defs[0]['page']}: «{defs[0]['text']}»"
    return text + "."


def confidence(c: dict) -> float:
    """Сигналы уверенности (см. докстринг модуля)."""
    conf = 1.0
    if c.get("slots_disagree"):
        conf *= 0.6
    conf *= float(c.get("agreement", 1.0))
    if c.get("repaired"):
        conf *= 0.8
    if c.get("map_reason"):
        conf *= 0.8
    if c.get("location_candidates"):
        conf *= 0.8
    delta, metric_id = c.get("delta"), c.get("metric_id")
    if delta is not None and metric_id and c["claim_type"] in NUMERIC_TYPES:
        tol = (
            tolerance_for(kind="growth")
            if c["claim_type"] == "growth"
            else tolerance_for(metric_id)
        )
        size = abs(delta)
        if any(abs(size - t) <= NEAR_THRESHOLD * t for t in (tol.lower, tol.upper)):
            conf *= 0.7
    return round(conf, 3)


def judge(dr: DataRoom, c: dict) -> dict:
    """Вердикт, значение, δ, атрибуция и evidence для нормализованного утверждения."""
    c = dict(c)
    c.setdefault("evidence", {})
    c.update(computed_value=None, delta=None, company_variant=None, variant_value=None)
    ev = c["evidence"]
    ctype = c["claim_type"]
    if ctype == "out_of_ontology":
        c["verdict"] = "NOT_ENOUGH_DATA"
        ev["reason"] = c.get("map_reason") or "метрика вне онтологии"
        return c
    if ctype == "customer_mention" and not c.get("claimed_value"):
        c["verdict"] = "NOT_ENOUGH_DATA"
        ev["reason"] = "имя клиента не извлечено"
        return c
    claim = {
        k: c.get(k)
        for k in ("claim_type", "metric_id", "claimed_value", "qualifier", "period_start")
    }
    claim["period_end"] = c.get("period_end")
    try:
        if ctype in NUMERIC_TYPES and c.get("claimed_value") is None:
            raise ValueError("число не извлечено")
        chk = evaluate_claim(dr, claim)
    except (KeyError, ValueError, TypeError, NotEnoughData) as exc:
        c["verdict"] = "NOT_ENOUGH_DATA"
        ev["reason"] = f"ошибка расчёта: {exc}"
        return c
    c["verdict"] = chk.verdict
    c["computed_value"], c["delta"] = chk.actual, chk.delta
    ev["reason"] = chk.reason
    if chk.result is not None:
        ev["calc"] = chk.result.explain()
        as_growth = ctype == "growth" and c["metric_id"] != "arr_growth"
        try:
            ev["sql"] = metric_sql(
                c["metric_id"], c["period_end"], c.get("period_start"), as_growth=as_growth
            )
        except (KeyError, ValueError):
            ev["sql"] = None
        if chk.verdict in FLAG_VERDICTS:
            c["company_variant"], c["variant_value"] = attribute_variant(dr, claim)
    return c


__all__ = ["attribute_variant", "confidence", "explain", "judge"]
