"""Отчёт аналитику по реестру сделки (этап 5, минимальная версия; FR5).

Все числа в отчёте берутся из реестра кодом, LLM текст отчёта не пишет. Черновики вопросов
фаундерам — нейтральный шаблон «просим уточнить», отправляет их только аналитик.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from dd_verifier.pipeline.mvp.verdict import _fmt as _fmt_number
from dd_verifier.pipeline.mvp.verdict import _fmt_delta
from dd_verifier.pipeline.schema import FLAG_VERDICTS

LOW_CONFIDENCE = 0.7
ORDER = (
    "CONTRADICTED",
    "EXAGGERATED",
    "NOT_ENOUGH_DATA",
    "SUPPORTED",
    "UNVERIFIABLE",
    "FACTUAL_OUT_OF_SCOPE",
)


def _fmt(value: Any, unit: str | None) -> str:
    """Число в единицах метрики; имя клиента (упоминание) — как есть."""
    if isinstance(value, str):
        return value
    return _fmt_number(value, unit)


def _place(loc: dict[str, int]) -> str:
    if "slide" in loc:
        return f"слайд {loc['slide']}"
    if "page" in loc:
        return f"стр. {loc['page']}"
    if "paragraph" in loc:
        return f"абзац {loc['paragraph']}"
    return "—"


def _where(r: dict[str, Any]) -> str:
    loc = r.get("location") or {}
    out = f"{r['doc']}, {_place(loc)}" if loc else str(r.get("doc"))
    others = (r.get("evidence") or {}).get("location_ambiguous")
    if others:
        out += " (фраза есть также: " + ", ".join(_place(x) for x in others if x != loc) + ")"
    return out


def _cell(text: Any) -> str:
    return str(text if text is not None else "—").replace("|", "\\|").replace("\n", " ")


def _severity(r: dict[str, Any]) -> float:
    """Существенность флага: |δ| (важность метрики для IC — вопрос 3 в 4.4, пока 1)."""
    return abs(r.get("delta") or 0.0)


def _delta(r: dict[str, Any]) -> str:
    if r.get("delta") is None or not r.get("metric_id"):
        return "—"
    return _fmt_delta(r["metric_id"], r["delta"], r.get("claim_type") == "growth")


def _conflicts(rows: list[dict[str, Any]]) -> list[tuple[tuple, list[dict[str, Any]]]]:
    """Ревью ДЗ №1: одна метрика за один период с разными заявленными значениями.

    Такие утверждения не дубликаты (семейство — это совпадение метрики, периода и значения),
    а несогласованность между документами компании: её стоит показать аналитику отдельно.
    """
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in rows:
        value = r.get("claimed_value")
        if r.get("metric_id") and r.get("period_end") and isinstance(value, (int, float)):
            key = (r["metric_id"], r.get("period_start"), r["period_end"])
            groups.setdefault(key, []).append(r)
    out = []
    for key, group in groups.items():
        values = {round(float(r["claimed_value"]), 6) for r in group}
        if len(values) > 1:
            out.append((key, group))
    return out


def question(r: dict[str, Any]) -> str:
    """Черновик вопроса фаундерам: только числа реестра, нейтральный тон."""
    if r.get("claim_type") == "customer_mention":
        return (
            f"В материалах указано «{r['quote']}». В справочнике клиентов и биллинге data room "
            f"мы не нашли активного клиента «{r.get('claimed_value')}». Подскажите, пожалуйста, "
            "под каким юрлицом он заключал договор и с какого месяца выставляются счета?"
        )
    unit = r.get("unit")
    claimed, computed = _fmt(r.get("claimed_value"), unit), _fmt(r.get("computed_value"), unit)
    period = r.get("period_end") or "период утверждения"
    base = (
        f"В материалах указано «{r['quote']}». По выгрузке биллинга за {period} у нас получается "
        f"{computed} против {claimed}. Подскажите, пожалуйста, по какому определению "
        "и за какой период считалось это значение?"
    )
    if r.get("company_variant"):
        base += f" Похоже, расчёт совпадает с вариантом «{r['company_variant']}»."
    return base


def render_report(deal: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    counts = Counter(r["verdict"] for r in rows)
    flags = sorted((r for r in rows if r["verdict"] in FLAG_VERDICTS), key=_severity, reverse=True)
    low = [r for r in rows if (r.get("confidence") or 1.0) < LOW_CONFIDENCE]
    ned = [r for r in rows if r["verdict"] == "NOT_ENOUGH_DATA"]
    manual = [r for r in rows if r["verdict"] in ("UNVERIFIABLE", "FACTUAL_OUT_OF_SCOPE")]
    stats = deal.get("stats") or {}

    out = [
        f"# Реестр утверждений: {deal.get('company_id')}",
        "",
        f"Сделка `{deal['deal_id']}` · модель `{deal.get('model')}` · статус `{deal['status']}` · "
        f"{len(rows)} утверждений · прогон {stats.get('seconds', '—')} с · "
        f"≈ ${stats.get('usd_estimate', 0):.2f}",
        "",
        "> Черновик для аналитика. Вердикты без просмотра в IC memo не переносятся, "
        "вопросы фаундерам отправляет только аналитик.",
        "",
    ]
    if deal.get("warnings"):
        out += ["**Предупреждения:** " + "; ".join(deal["warnings"]), ""]
    out += ["## Сводка", "", "| Вердикт | Утверждений |", "| --- | --- |"]
    out += [f"| `{v}` | {counts[v]} |" for v in ORDER if counts.get(v)]
    out += ["", f"## Расхождения ({len(flags)}), по убыванию |δ|", ""]
    if flags:
        out += [
            "| id | Вердикт | Где | Цитата | Заявлено | По данным | δ | Уверенность |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in flags:
            unit = r.get("unit")
            out.append(
                f"| {r['claim_id']} | `{r['verdict']}` | {_cell(_where(r))} | {_cell(r['quote'])} "
                f"| {_fmt(r.get('claimed_value'), unit)} | {_fmt(r.get('computed_value'), unit)} "
                f"| {_delta(r)} | {r.get('confidence')} |"
            )
        out += ["", "### Черновики вопросов фаундерам", ""]
        out += [f"{i}. ({r['claim_id']}) {question(r)}" for i, r in enumerate(flags, start=1)]
    else:
        out.append("Расхождений не найдено.")
    out += ["", f"## Низкая уверенность ({len(low)}): проверить первыми", ""]
    out += [f"- {r['claim_id']} `{r['verdict']}` — {_cell(r['quote'])}" for r in low] or ["—"]
    conflicts = _conflicts(rows)
    out += ["", f"## Разные значения одной метрики за один период ({len(conflicts)})", ""]
    for (metric, start, end), group in conflicts:
        values = "; ".join(
            f"{r['claim_id']} {_cell(_where(r))}: {_fmt(r.get('claimed_value'), r.get('unit'))}"
            for r in group
        )
        out.append(f"- `{metric}` за {start or '…'}–{end}: {values}")
    if not conflicts:
        out.append("—")
    assumed = [r for r in rows if (r.get("evidence") or {}).get("period_assumed")]
    out += ["", f"## Период не указан в утверждении ({len(assumed)}): уточнить у фаундеров", ""]
    out += [
        f"- {r['claim_id']} `{r['verdict']}` — {_cell(r['quote'])} — "
        f"{_cell(r['evidence']['period_assumed'])}"
        for r in assumed
    ] or ["—"]
    out += ["", f"## Не хватает данных ({len(ned)})", ""]
    out += [
        f"- {r['claim_id']} {_cell(r['quote'])} — {_cell((r.get('evidence') or {}).get('reason'))}"
        for r in ned
    ] or ["—"]
    out += ["", f"## На ручную проверку: прогнозы и фактологические ({len(manual)})", ""]
    out += [f"- {r['claim_id']} `{r['verdict']}` — {_cell(r['quote'])}" for r in manual] or ["—"]
    out += ["", "## Все утверждения", ""]
    out += ["| id | Вердикт | Где | Объяснение |", "| --- | --- | --- | --- |"]
    out += [
        f"| {r['claim_id']} | `{r['verdict']}` | {_cell(_where(r))} "
        f"| {_cell(r.get('explanation'))} |"
        for r in rows
    ]
    return "\n".join(out) + "\n"
