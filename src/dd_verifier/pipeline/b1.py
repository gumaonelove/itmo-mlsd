"""Бейзлайн B1 «LLM в лоб» (дизайн-документ: 2.1 «Бейзлайны», этап 2).

Одна LLM в одном длинном запросе получает все документы компании (дек, пресс-релизы,
меморандум CFO), агрегаты таблиц и `cohorts.xlsx` как есть и возвращает реестр утверждений
с вердиктами. Библиотека метрик и правила P5 в коде не используются: числа и вердикт даёт
сама модель. Код только собирает контекст, задаёт схему ответа и привязывает цитаты к
слайдам и абзацам. Воспроизводимого расчёта у B1 нет (`evidence['calc'] = None`) —
так и задумано: оценка меряет цену отказа от расчёта в коде.

Версии промпта (`ctx.config['prompt_version']`): v1 — прямой, v2 — после одного раунда
правки (чек-лист извлечения, ловушка когорт, период по умолчанию, сырые суммы), v3 — промпт v1
после раунда правки по ошибкам на dev: ушедшие до запуска отделены от churn, многомесячные
инвойсы разбиты по сроку, добавлены поклиентская выручка за 12 месяцев и счётчики клиентов
с подписочным инвойсом, инструкция о цитате как у MVP. v1 и v2 побайтно прежние (их ответы
лежат в кэше LLM), новые блоки строятся только для v3.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from dd_verifier.data import load_documents, read_tables
from dd_verifier.metrics import load_ontology
from dd_verifier.pipeline.llm import LLMRequest
from dd_verifier.pipeline.preprocess import default_period_end, locate_quote
from dd_verifier.pipeline.schema import ALL_VERDICTS, CLAIM_TYPES, Prediction, RunContext

SYSTEM_ID = "b1"
TAG = "b1.registry"
PROMPT_VERSIONS = ("v1", "v2", "v3")
PERIOD_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
QUOTE_CHARS = {"“": '"', "”": '"', "„": '"', "«": '"', "»": '"', "‘": "'", "’": "'"}


# ---------------------------------------------------------------- агрегаты таблиц


def _month(s: pd.Series) -> pd.Series:
    return s.dt.to_period("M").astype(str)


def _csv(df: pd.DataFrame, index: bool = True) -> str:
    return df.to_csv(index=index, lineterminator="\n").strip()


def _with_months(inv: pd.DataFrame) -> pd.DataFrame:
    """Месяц начала периода услуги и число месяцев услуги каждого инвойса."""
    inv = inv.assign(month=_month(inv["service_period_start"]))
    span = (
        inv["service_period_end"].dt.to_period("M") - inv["service_period_start"].dt.to_period("M")
    ).apply(lambda x: x.n + 1 if pd.notna(x) else 1)
    return inv.assign(n_months=span)


def _invoice_block(inv: pd.DataFrame, version: str = "v1") -> list[str]:
    """Помесячные сырые суммы инвойсов (месяц начала периода услуги).

    v3: точные дубли строк исключены из таблиц, многомесячные инвойсы даны подытогами
    по (месяц начала, срок, валюта), а не одним средним сроком на месяц.
    """
    v3 = version == "v3"
    n_dup = int(inv.duplicated().sum())
    if v3:
        inv = inv.drop_duplicates()
    inv = _with_months(inv)
    issue = inv["issue_date"].dropna()
    dup_note = (
        f"exact duplicate rows: {n_dup} (dropped; not included in the tables below)"
        if v3
        else f"exact duplicate rows: {int(inv.duplicated().sum())}"
    )
    out = [
        "## invoices.csv (aggregated; raw invoice rows are not shown)",
        f"rows: {len(inv) + (n_dup if v3 else 0)}; {dup_note}; "
        f"issue_date range: {issue.min():%Y-%m-%d} .. {issue.max():%Y-%m-%d}; "
        f"service months: {inv['month'].min()} .. {inv['month'].max()}",
        "Statuses: " + ", ".join(f"{k}={v}" for k, v in inv["status"].value_counts().items()),
        "",
        "### Raw `amount` by month of service_period_start, payment_type/currency "
        "(statuses other than void and credit_note; original currency, NOT converted to USD; "
        "multi-month invoices are booked whole in their start month)",
    ]
    billed = inv[~inv["status"].isin(["void", "credit_note"])]
    pv = billed.pivot_table(
        index="month",
        columns=["payment_type", "currency"],
        values="amount",
        aggfunc="sum",
        fill_value=0,
    )
    pv.columns = [f"{p}/{c}" for p, c in pv.columns]
    out += [_csv(pv.round(0).astype(int)), ""]

    special = pd.DataFrame(index=sorted(inv["month"].dropna().unique()))
    special.index.name = "month"
    for status in ("void", "credit_note"):
        sub = inv[inv["status"] == status]
        for ccy, g in sub.groupby("currency"):
            special[f"{status}/{ccy}"] = g.groupby("month")["amount"].sum()
    for ccy, g in inv.groupby("currency"):
        if g["reseller_fee"].abs().sum() > 0:
            special[f"reseller_fee/{ccy}"] = g.groupby("month")["reseller_fee"].sum()
    multi = billed[billed["n_months"] > 1]
    if not v3:
        for ccy, g in multi.groupby("currency"):
            special[f"multi_month_subtotal/{ccy}"] = g.groupby("month")["amount"].sum()
        if not multi.empty:
            special["multi_month_n_months_avg"] = multi.groupby("month")["n_months"].mean()
    no_cust = billed[billed["customer_id"].isna()]
    for ccy, g in no_cust.groupby("currency"):
        special[f"no_customer_id/{ccy}"] = g.groupby("month")["amount"].sum()
    special = special.dropna(how="all").fillna(0).round(0).astype(int)
    if v3:
        head = (
            "### Special rows by month (void and credit_note amounts are signed as in the export; "
            "reseller_fee = partner share inside `amount`)"
        )
    else:
        head = (
            "### Special rows by month (void and credit_note amounts are signed as in the export; "
            "reseller_fee = partner share inside `amount`; multi_month_subtotal = part of the "
            "table above that covers several service months)"
        )
    out += [head, _csv(special) if not special.empty else "(none)", ""]
    if v3:
        sub = multi.groupby(["month", "n_months", "currency"])["amount"].sum().round(0)
        out += [
            "### Multi-month invoices by start month, service length and currency "
            "(part of the main table above; each invoice covers n_months service months "
            "starting with `month`; raw amount in original currency)",
            _csv(sub.astype(int).reset_index(), index=False) if not sub.empty else "(none)",
            "",
        ]
    return out


def _fx_block(fx: pd.DataFrame) -> list[str]:
    fx = fx[fx["currency"] != "USD"]
    if fx.empty:
        return ["## fx_rates.csv: only USD", ""]
    pv = fx.pivot_table(index="month", columns="currency", values="usd_rate", aggfunc="first")
    return ["## fx_rates.csv (USD per 1 unit of currency, by month)", _csv(pv.round(4)), ""]


def _billed_subscriptions(inv: pd.DataFrame) -> pd.DataFrame:
    """Подписочные инвойсы без дублей, void и кредит-нот, с известным клиентом."""
    inv = inv.drop_duplicates()
    keep = (
        inv["payment_type"].eq("subscription")
        & ~inv["status"].isin(["void", "credit_note"])
        & inv["customer_id"].notna()
    )
    return inv[keep]


def _covered_ids(subs: pd.DataFrame, month: pd.Period) -> set:
    """Клиенты, у которых есть подписочный инвойс, чей период услуги покрывает месяц."""
    cover = subs["service_period_start"].le(month.end_time) & subs["service_period_end"].ge(
        month.start_time
    )
    return set(subs.loc[cover, "customer_id"])


def _customer_block(
    cust: pd.DataFrame, end: pd.Period, inv: pd.DataFrame | None = None, version: str = "v1"
) -> list[str]:
    """Счётчики клиентов по датам справочника (в v1/v2 — без сверки с инвойсами).

    v3: churned_in_quarter — только клиенты, запущенные к дате ухода (go_live ≤ churn),
    ушедшие до запуска — отдельным столбцом; добавлены число клиентов с подписочным инвойсом
    на последний месяц квартала и помесячная таблица ушедших среди активных на начало месяца.
    """
    v3 = version == "v3" and inv is not None
    subs = _billed_subscriptions(inv) if v3 else None
    start = cust["go_live_date"].min()
    first_q = pd.Period(start, freq="Q") if pd.notna(start) else end.asfreq("Q")
    first_q = max(first_q, end.asfreq("Q") - 15)  # не больше 4 лет квартальных строк
    rows = []
    for q in pd.period_range(first_q, end.asfreq("Q"), freq="Q"):
        q_end = min(q.end_time, end.end_time)
        q_start = q.start_time
        live = cust["go_live_date"].le(q_end) & ~cust["churn_date"].le(q_end)
        row = {
            "period_end": str(pd.Period(q_end, freq="M")),
            "live_not_churned": int(live.sum()),
            "of_which_pilots": int((live & cust["is_pilot"]).sum()),
            "signed_not_live": int(
                (cust["signed_date"].le(q_end) & ~cust["go_live_date"].le(q_end)).sum()
            ),
            "went_live_in_quarter": int(cust["go_live_date"].between(q_start, q_end).sum()),
        }
        in_q = cust["churn_date"].between(q_start, q_end)
        if v3:
            live_at_churn = cust["go_live_date"].le(cust["churn_date"])
            covered = _covered_ids(subs, pd.Period(q_end, freq="M"))
            row["live_not_churned_with_subscription_invoice"] = int(
                (live & cust["customer_id"].isin(covered)).sum()
            )
            row["churned_in_quarter"] = int((in_q & live_at_churn).sum())
            row["churned_before_go_live"] = int((in_q & ~live_at_churn).sum())
        else:
            row["churned_in_quarter"] = int(in_q.sum())
        rows.append(row)
    if v3:
        head = (
            "## customers.csv (counts by the dates in the customer master; "
            "live = go_live_date <= date and no churn_date <= date; "
            "live_not_churned_with_subscription_invoice = live and has a subscription invoice "
            "(not void, not credit note) whose service period covers the period_end month; "
            "churned_in_quarter = customers that were live at their churn date "
            "(go_live_date <= churn_date); churned_before_go_live = signed customers that "
            "churned without ever going live)"
        )
    else:
        head = (
            "## customers.csv (counts by the dates in the customer master; "
            "live = go_live_date <= date and no churn_date <= date; no invoice check)"
        )
    out = [
        head,
        f"rows: {len(cust)}; pilots (is_pilot): {int(cust['is_pilot'].sum())}; "
        f"without go_live_date: {int(cust['go_live_date'].isna().sum())}; "
        f"with churn_date: {int(cust['churn_date'].notna().sum())}",
        "",
        "### By quarter",
        _csv(pd.DataFrame(rows), index=False),
        "",
    ]
    years = sorted({d.year for d in cust["go_live_date"].dropna()} | {end.year})
    for col in ("segment", "channel"):
        table = {}
        for y in years[-3:]:
            y_end = min(pd.Timestamp(f"{y}-12-31"), end.end_time)
            live = cust["go_live_date"].le(y_end) & ~cust["churn_date"].le(y_end)
            table[str(pd.Period(y_end, freq="M"))] = cust[live].groupby(col).size()
        df = pd.DataFrame(table).fillna(0).astype(int)
        out += [f"### Live, not churned, by {col}", _csv(df), ""]
    if v3:
        out += _monthly_churn_block(cust, end, subs)
    return out


def _monthly_churn_block(cust: pd.DataFrame, end: pd.Period, subs: pd.DataFrame) -> list[str]:
    """Помесячно за 24 месяца: активные на начало месяца и ушедшие из них в этом месяце."""
    rows = []
    for m in pd.period_range(end - 23, end, freq="M"):
        prev_end = (m - 1).end_time
        base = (
            cust["go_live_date"].le(prev_end)
            & ~cust["churn_date"].le(prev_end)
            & cust["customer_id"].isin(_covered_ids(subs, m - 1))
        )
        churned = base & cust["churn_date"].between(m.start_time, m.end_time)
        rows.append(
            {
                "month": str(m),
                "active_at_month_start": int(base.sum()),
                "of_which_churned_in_month": int(churned.sum()),
            }
        )
    return [
        "### By month: customers active at the start of the month (live at the end of the "
        "previous month and with a subscription invoice covering the previous month) and how "
        "many of them churned during the month",
        _csv(pd.DataFrame(rows), index=False),
        "",
    ]


def _customer_revenue_block(
    inv: pd.DataFrame, fx: pd.DataFrame, cust: pd.DataFrame, end: pd.Period
) -> list[str]:
    """Выручка по клиентам за последние 12 месяцев покрытия: топ-15, итог и число клиентов.

    Простая группировка: amount − reseller_fee по курсу месяца начала услуги, кредит-ноты
    со своим знаком, void и дубли исключены; многомесячный инвойс входит долей месяцев,
    попавших в окно (сумма / n_months × число месяцев в окне).
    """
    first = end - 11
    inv = _with_months(inv.drop_duplicates())
    inv = inv[inv["status"] != "void"]
    m0 = inv["service_period_start"].dt.to_period("M")
    m1 = m0 + (inv["n_months"] - 1)
    lo = m0.where(m0 > first, first)
    hi = m1.where(m1 < end, end)
    in_window = (hi - lo).apply(lambda x: x.n + 1 if pd.notna(x) else 0).clip(lower=0)
    rate = inv.merge(fx[["month", "currency", "usd_rate"]], on=["month", "currency"], how="left")[
        "usd_rate"
    ].to_numpy()
    usd = (inv["amount"] - inv["reseller_fee"].fillna(0)) * rate / inv["n_months"] * in_window
    inv = inv.assign(net_usd=usd)
    inv = inv[in_window > 0]
    by_cust = inv.groupby("customer_id")["net_usd"].sum().sort_values(ascending=False)
    names = cust.set_index("customer_id")["customer_name"]
    top = by_cust.head(15).round(0).astype(int).reset_index()
    top.insert(1, "customer_name", top["customer_id"].map(names))
    total = float(inv["net_usd"].sum())
    no_id = float(inv.loc[inv["customer_id"].isna(), "net_usd"].sum())
    return [
        f"## Revenue by customer, {first} .. {end} (net USD: amount minus reseller_fee, "
        "converted at the FX rate of the first service month; credit notes subtracted; void and "
        "duplicate rows excluded; multi-month invoices counted only for their service months "
        "inside the window)",
        f"total revenue in window: {total:.0f} USD; customers with revenue: "
        f"{int((by_cust > 0).sum())}; revenue without customer_id: {no_id:.0f} USD; "
        f"rows without FX rate: {int(pd.isna(rate).sum())}",
        "### Top 15 customers by revenue in the window",
        _csv(top, index=False),
        "",
    ]


def _roster_block(cust: pd.DataFrame, end: pd.Period) -> list[str]:
    """Имена клиентов по статусу на конец выгрузки: нужны, чтобы проверять упоминания.

    Компактно (одна строка на группу): у крупных компаний справочник — сотни строк.
    """
    end_ts = end.end_time
    live = cust["go_live_date"].le(end_ts) & ~cust["churn_date"].le(end_ts)
    churned = cust["churn_date"].le(end_ts)
    groups = {
        "live, not churned (non-pilot)": cust[live & ~cust["is_pilot"]],
        "live pilots": cust[live & cust["is_pilot"]],
        "signed, not live, not churned (non-pilot)": cust[~live & ~churned & ~cust["is_pilot"]],
        "pilots never live": cust[~live & ~churned & cust["is_pilot"]],
    }
    out = [f"## Customer roster by status at {end} (names as in customers.csv)"]
    for label, g in groups.items():
        out.append(f"{label} ({len(g)}): " + "; ".join(g["customer_name"].astype(str)))
    ch = cust[churned]
    pairs = (
        f"{n} ({m})"
        for n, m in zip(ch["customer_name"].astype(str), _month(ch["churn_date"]), strict=True)
    )
    out += [f"churned (churn month) ({len(ch)}): " + "; ".join(pairs), ""]
    return out


def _cohorts_block(company_dir: Path) -> list[str]:
    path = company_dir / "cohorts.xlsx"
    if not path.exists():
        return []
    out = [
        "## cohorts.xlsx (company-prepared workbook, all sheets as CSV; "
        "amounts rounded to whole units)"
    ]
    for name, df in pd.read_excel(path, sheet_name=None).items():
        # Округляем только денежные столбцы: доли и коэффициенты оставляем как есть.
        num = [c for c in df.select_dtypes("number").columns if df[c].abs().max() >= 100]
        df[num] = df[num].round(0).astype("Int64")
        out += [f"### sheet: {name}", _csv(df, index=False), ""]
    return out


def table_aggregates(company_dir: Path, version: str = "v1") -> str:
    """Текст с агрегатами таблиц data room для контекста B1.

    Только простые группировки по сырым таблицам (`read_tables`), без библиотеки метрик:
    помесячные суммы инвойсов по типу платежа и валюте, особые строки (void, кредит-ноты,
    комиссии реселлеров, многомесячные инвойсы), курсы, счётчики клиентов по кварталам,
    сегментам и каналам, справочник имён клиентов и листы `cohorts.xlsx` как есть.
    Для v3 дополнительно: многомесячные инвойсы по сроку, churn без незапущенных клиентов,
    счётчики клиентов с подписочным инвойсом и выручка по клиентам за 12 месяцев.
    v1 и v2 получают один и тот же (прежний) текст.
    """
    company_dir = Path(company_dir)
    t = read_tables(company_dir)
    inv, cust = t["invoices"], t["customers"]
    end = inv["service_period_start"].max()
    end = pd.Period(end, freq="M") if pd.notna(end) else pd.Period("2000-01", freq="M")
    v3 = version == "v3"
    parts = (
        _invoice_block(inv, version)
        + _fx_block(t["fx_rates"])
        + _customer_block(cust, end, inv if v3 else None, version)
        + (_customer_revenue_block(inv, t["fx_rates"], cust, end) if v3 else [])
        + _roster_block(cust, end)
        + _cohorts_block(company_dir)
    )
    return "\n".join(parts).strip() + "\n"


# ---------------------------------------------------------------- промпт


def _pct(x: float, mode: str) -> str:
    return f"{x:g} pp" if mode == "pp" else f"{x * 100:g}%"


def ontology_text(onto: dict[str, Any] | None = None) -> str:
    """Определения метрик и допуски P5 из онтологии (генерируются, а не пишутся руками)."""
    onto = onto or load_ontology()
    lines = ["Default tolerances by metric kind:"]
    for kind, tol in onto["tolerance_defaults"].items():
        mode = tol["mode"]
        lines.append(
            f"- {kind}: {'relative' if mode == 'relative' else 'percentage points'}, "
            f"lower {_pct(tol['lower'], mode)}, upper {_pct(tol['upper'], mode)}"
        )
    lines += ["", "Qualifiers (ontology notes, in Russian):"]
    lines += [f"- {k}: {v}" for k, v in onto["qualifiers"].items()]
    lines += ["", "Ontology metrics (standard definitions, in Russian):"]
    for m in onto["metrics"]:
        tol = m["tolerance"]
        lines.append(
            f"- {m['id']} — kind {m['kind']}, unit {m['unit']}, better when {m['direction']}; "
            f"tolerance lower {_pct(tol['lower'], tol['mode'])}, "
            f"upper {_pct(tol['upper'], tol['mode'])}. {' '.join(m['standard_definition'].split())}"
        )
    lines += ["", "Metrics outside the ontology (no data in the data room → NOT_ENOUGH_DATA):"]
    lines += [f"- {m['id']}: missing {m['missing_data']}" for m in onto["out_of_ontology"]]
    return "\n".join(lines)


_ROLE = """\
You are a financial due diligence analyst. You verify the claims a startup makes in its \
investor deck and press releases against its data room (billing export aggregates, customer \
master, FX rates, the company's cohort workbook, and the CFO memo on metric definitions).

Output a registry of claims with verdicts as JSON matching the schema."""

_RULES = """\
## Verdict scale

- SUPPORTED — the claim holds under the standard definition within the lower tolerance.
- EXAGGERATED — overstatement in the company's favour, between the lower and upper tolerance.
- CONTRADICTED — overstatement beyond the upper tolerance; or ANY deviation against the \
company's favour beyond the lower tolerance; or the opposite direction of growth; or a named \
customer who is absent from the roster, churned, or only a pilot / not live.
- NOT_ENOUGH_DATA — the metric cannot be computed from the data room (e.g. CAC, LTV, gross \
margin, burn), or the history is too short.
- UNVERIFIABLE — forecasts, targets, plans and opinions about the future.
- FACTUAL_OUT_OF_SCOPE — non-numeric factual statements (partnerships, awards, \
certifications, integrations): routed to manual review.

Deviation δ: relative = (claimed − actual) / actual; for shares δ = (claimed − actual) × 100 \
percentage points. "In the company's favour" means higher for metrics that are better when up \
and lower for metrics that are better when down (churn, concentration).

## Claim slots

- doc: file name exactly as given (e.g. deck.md, press_release_01.md). Claims come only from \
the deck and press releases; the CFO memo and the cohort workbook are evidence, not claims.
{quote_rule}
- One row per claim occurrence: if a press release repeats a deck claim, output it again.
- claim_type: level | growth | share | count | customer_mention | out_of_ontology | forecast \
| factual.
- metric_id: an ontology metric id, or null (customer mentions, out-of-ontology metrics, \
factual claims). Growth of customer count uses metric_id active_customers with claim_type growth.
- claimed_value in base units: USD (not thousands or millions), shares as fractions \
(105% → 1.05, 2% → 0.02), growth as a multiplier ("3x" → 3, "+160%" → 2.6), counts as \
numbers; for a customer mention, the customer name as written.
- unit: USD | share | x | customers | null.
- period_start / period_end as YYYY-MM: point-in-time values have period_start null and \
period_end the month; "in 2025" for flows (revenue, churn) is 2025-01..2025-12; growth and \
12-month retention "in 2025" is 2024-12..2025-12.
- qualifier: about | more_than | less_than | null.
- computed_value: the value you computed from the data room under the standard definition \
(same units as claimed_value), or null.
- confidence: your probability that the verdict is correct."""

_QUOTE_V1 = """\
- quote: an EXACT substring of the document (copy characters verbatim, without the bullet \
marker), as short as possible while containing the whole claim."""

# v3: единица цитаты как у MVP и в эталоне — целый пункт слайда или целое предложение.
_QUOTE_V3 = """\
- quote: an EXACT substring of the document, copied verbatim: one whole slide bullet \
(without the "- " marker) or one whole sentence (with its final period). Never shorten it to \
a name or a number, never paraphrase, never join two sentences."""

_TASK_V1 = """\
Extract every verifiable claim from the deck and the press releases, compute the actual value \
from the data room under the standard definition, compare with the tolerances and give a \
verdict with a short explanation."""

_TASK_V2 = """\
Work in two passes.

Pass 1 — extraction. Go through the deck slide by slide and through every paragraph of each \
press release. Write down every claim: each number about the business, each named customer, \
each forecast or target, each factual statement about partners or awards. Repeats in press \
releases are separate rows. Skip generic marketing lines without a checkable fact.

Pass 2 — verification, for each claim:
1. Fix the period. If the claim states no period, use the last month of the billing export \
coverage ({coverage_end}) as period_end.
2. Compute the actual value under the STANDARD ontology definition. The aggregates are raw: \
amounts are in original currencies (convert with the FX rate of the first service month), \
multi-month invoices (annual prepayments) are booked whole in their start month and must be \
spread evenly over the service period, void invoices are already excluded from the main table, \
credit notes are listed separately and must be subtracted, reseller fees must be subtracted \
(net revenue), one_time and implementation payments are not MRR/ARR.
3. The cohort workbook and the CFO memo use the COMPANY's own definitions (read the notes \
sheet: e.g. churned customers removed). Do not take numbers from them as truth: reconcile \
with the invoice aggregates and the customer master. If the claim only holds under the \
company's definition, the verdict is still judged by the standard definition; say so in the \
explanation.
4. Apply the qualifier and the tolerances of that metric, then pick the verdict."""


def build_prompts(
    docs: dict[str, str], aggregates: str, version: str = "v1", coverage: str | None = None
) -> tuple[str, str]:
    """(system, prompt) для версии промпта."""
    if version not in PROMPT_VERSIONS:
        raise ValueError(f"неизвестная версия промпта {version!r}")
    rules = _RULES.replace("{quote_rule}", _QUOTE_V3 if version == "v3" else _QUOTE_V1)
    system = f"{_ROLE}\n\n{rules}\n\n## Ontology\n\n{ontology_text()}"
    parts = []
    for name, text in docs.items():
        parts.append(f'<document name="{name}">\n{text.strip()}\n</document>')
    parts.append(f"<data_room_aggregates>\n{aggregates.strip()}\n</data_room_aggregates>")
    # v3 берёт задачу v1: правки только во входных данных и в правиле цитаты
    task = _TASK_V2.format(coverage_end=coverage or "unknown") if version == "v2" else _TASK_V1
    parts.append(f"## Task\n\n{task}")
    return system, "\n\n".join(parts)


def response_schema() -> dict[str, Any]:
    """JSON Schema ответа: все поля обязательны, nullable — через список типов."""
    onto = load_ontology()
    metric_ids = [m["id"] for m in onto["metrics"]]
    claim = {
        "type": "object",
        "properties": {
            "doc": {"type": "string"},
            "quote": {"type": "string"},
            "claim_type": {"type": "string", "enum": list(CLAIM_TYPES)},
            "metric_id": {"type": ["string", "null"], "enum": [*metric_ids, None]},
            "claimed_value": {"type": ["number", "string", "null"]},
            "unit": {"type": ["string", "null"]},
            "period_start": {"type": ["string", "null"]},
            "period_end": {"type": ["string", "null"]},
            "qualifier": {
                "type": ["string", "null"],
                "enum": ["about", "more_than", "less_than", None],
            },
            "computed_value": {"type": ["number", "null"]},
            "verdict": {"type": "string", "enum": list(ALL_VERDICTS)},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "explanation": {"type": "string"},
        },
        "required": [
            "doc",
            "quote",
            "claim_type",
            "metric_id",
            "claimed_value",
            "unit",
            "period_start",
            "period_end",
            "qualifier",
            "computed_value",
            "verdict",
            "confidence",
            "explanation",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"claims": {"type": "array", "items": claim}},
        "required": ["claims"],
        "additionalProperties": False,
    }


def claim_documents(company_dir: Path) -> dict[str, str]:
    """Все документы компании (дек, пресс-релизы, меморандум CFO)."""
    return load_documents(company_dir)


def build_request(company_dir: Path, ctx: RunContext) -> LLMRequest:
    """Запрос B1 для компании: документы + агрегаты, версия промпта из конфига."""
    company_dir = Path(company_dir)
    version = ctx.config.get("prompt_version", "v1")
    system, prompt = build_prompts(
        claim_documents(company_dir),
        table_aggregates(company_dir, version=version),
        version=version,
        coverage=default_period_end(company_dir),
    )
    return LLMRequest(tag=TAG, system=system, prompt=prompt, schema=response_schema(), run=ctx.run)


# ---------------------------------------------------------------- разбор ответа


def match_quote(text: str, quote: str) -> str | None:
    """Точная подстрока документа для цитаты LLM (с нормализацией пробелов и кавычек)."""
    quote = (quote or "").strip()
    if not quote:
        return None
    if quote in text:
        return quote
    q = quote.lstrip("-*• ").strip().strip('"').strip()
    if q and q in text:
        return q
    # Пробелы — любые пробельные символы; кавычки — любые прямые или типографские.
    tokens = []
    for ch in q:
        norm = QUOTE_CHARS.get(ch, ch)
        if ch.isspace():
            tokens.append(r"\s+")
        elif norm in "\"'":
            tokens.append(r"[\"'“”„«»‘’]")
        else:
            tokens.append(re.escape(ch))
    pattern = re.sub(r"(\\s\+)+", r"\\s+", "".join(tokens))
    found = re.search(pattern, text)
    if found:
        return found.group(0)
    if q.endswith("."):
        return match_quote(text, q[:-1])
    return None


def _resolve_doc(doc: str, docs: dict[str, str]) -> str | None:
    doc = (doc or "").strip()
    for cand in (doc, Path(doc).name, f"{Path(doc).name}.md"):
        if cand in docs:
            return cand
    return None


def _period(x: Any) -> str | None:
    return x if isinstance(x, str) and PERIOD_RE.match(x) else None


def _num(x: Any) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_response(
    response: dict[str, Any], company_id: str, docs: dict[str, str], run: int = 0
) -> list[Prediction]:
    """Ответ LLM → строки реестра; location и проверку цитаты делает код."""
    preds = []
    for item in response.get("claims") or []:
        if not isinstance(item, dict):
            continue
        doc = _resolve_doc(item.get("doc", ""), docs)
        raw_quote = str(item.get("quote") or "")
        exact = match_quote(docs[doc], raw_quote) if doc else None
        location = (locate_quote(doc, docs[doc], exact) or {}) if exact else {}
        claim_type = item.get("claim_type")
        claim_type = claim_type if claim_type in CLAIM_TYPES else None
        claimed = item.get("claimed_value")
        if claim_type != "customer_mention" and isinstance(claimed, str):
            claimed = _num(claimed.replace(",", "")) if claimed.strip() else None
        verdict = item.get("verdict")
        explanation = str(item.get("explanation") or "")
        preds.append(
            Prediction(
                company_id=company_id,
                doc=doc or str(item.get("doc") or ""),
                location=location,
                quote=exact or raw_quote,
                verdict=verdict if verdict in ALL_VERDICTS else "NOT_ENOUGH_DATA",
                claim_type=claim_type,
                metric_id=item.get("metric_id") or None,
                claimed_value=claimed,
                unit=item.get("unit") or None,
                period_start=_period(item.get("period_start")),
                period_end=_period(item.get("period_end")),
                qualifier=item.get("qualifier") or None,
                computed_value=_num(item.get("computed_value")),
                evidence={"reason": explanation, "calc": None, "quote_ok": exact is not None},
                explanation=explanation,
                confidence=(
                    min(1.0, max(0.0, c))
                    if (c := _num(item.get("confidence"))) is not None
                    else None
                ),
                system=SYSTEM_ID,
                run=run,
            )
        )
    return preds


def predict_company(company_dir: Path, ctx: RunContext) -> list[Prediction]:
    """Реестр утверждений B1 для компании; [] — если ответа LLM пока нет (replay)."""
    if ctx.llm is None:
        raise ValueError("B1 требует LLM-клиент в RunContext.llm")
    company_dir = Path(company_dir)
    response = ctx.llm.complete(build_request(company_dir, ctx))
    if response is None:
        return []
    return parse_response(response, company_dir.name, claim_documents(company_dir), run=ctx.run)
