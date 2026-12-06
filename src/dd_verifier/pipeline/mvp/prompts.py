"""Промпты и JSON-схемы MVP: извлечение утверждений и сопоставление с онтологией.

Перечень метрик для сопоставления генерируется из `configs/ontology.yaml` (бизнес-ограничение
1.2: определения руками в промпт не зашиваются). Few-shot примеры для извлечения берутся только
из других dev-компаний (`ctx.fewshot_dirs`), выбор детерминирован по seed.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from dd_verifier.data import load_documents, split_blocks, split_slides
from dd_verifier.metrics import load_ontology
from dd_verifier.pipeline.preprocess import find_numbers
from dd_verifier.pipeline.schema import CLAIM_TYPES, NUMERIC_TYPES

UNITS = ("USD", "x", "share", "customers")
QUALIFIER_ENUM = ["about", "more_than", "less_than", None]


# ---------------------------------------------------------------- схемы ответов


def extract_schema() -> dict[str, Any]:
    """Схема ответа извлечения: все поля обязательны, nullable — через список типов."""
    claim = {
        "type": "object",
        "properties": {
            "quote": {"type": "string"},
            "claim_type": {"type": "string", "enum": list(CLAIM_TYPES)},
            "metric_name": {"type": ["string", "null"]},
            "value_text": {"type": ["string", "null"]},
            "claimed_value": {"type": ["number", "string", "null"]},
            "unit": {"type": ["string", "null"], "enum": [*UNITS, None]},
            "qualifier": {"type": ["string", "null"], "enum": QUALIFIER_ENUM},
            "period_text": {"type": ["string", "null"]},
        },
        "required": [
            "quote",
            "claim_type",
            "metric_name",
            "value_text",
            "claimed_value",
            "unit",
            "qualifier",
            "period_text",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"claims": {"type": "array", "items": claim}},
        "required": ["claims"],
        "additionalProperties": False,
    }


def map_schema() -> dict[str, Any]:
    """Схема ответа сопоставления: по одной строке на утверждение (по индексу)."""
    ids = [m["id"] for m in load_ontology()["metrics"]]
    row = {
        "type": "object",
        "properties": {
            "index": {"type": "integer"},
            "metric_id": {"type": ["string", "null"], "enum": [*ids, None]},
            "claim_type": {"type": "string", "enum": list(NUMERIC_TYPES)},
            "period_start": {"type": ["string", "null"]},
            "period_end": {"type": "string"},
        },
        "required": ["index", "metric_id", "claim_type", "period_start", "period_end"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"mappings": {"type": "array", "items": row}},
        "required": ["mappings"],
        "additionalProperties": False,
    }


# ---------------------------------------------------------------- извлечение

EXTRACT_SYSTEM = """\
You extract checkable claims from a startup's investor materials (a pitch deck or a press \
release) for financial due diligence. You do not judge whether claims are true: you only \
find them and fill structured slots. Output JSON matching the schema.

## Claim types

- level — a value of a business metric at a date or over a period (ARR, MRR, revenue, ACV).
- growth — a change of a metric over a period, stated as a multiple or a percent increase \
("ARR grew 3x", "+160% ARR", "customer count up 2.5x").
- share — a ratio or percentage metric (churn, net/gross revenue retention, revenue \
concentration).
- count — a number of customers / accounts / users.
- customer_mention — a named customer said to use the product ("Customers include X", \
"X rolled out <product>"). One row per named customer.
- out_of_ontology — a numeric business metric that cannot be computed from billing data \
(LTV/CAC, CAC payback, gross margin, burn multiple, NPS and similar).
- forecast — a target, plan, projection or opinion about the future ("on track to reach", \
"will", "expects"), with or without a number.
- factual — a non-numeric checkable fact: partnerships, integrations, awards, certifications.

## What to extract

Every verifiable statement of the types above. Do NOT extract marketing lines without a \
checkable fact ("trusted by teams", "Series A investor presentation", "Errors eat into \
margins"), the headline, the dateline, the boilerplate "About" section, or quotes of opinion \
by executives. Every occurrence is a separate row: if the same claim appears twice, output it \
twice.

## Slots

- quote: an EXACT substring of the document, copied verbatim — one slide bullet (without the \
"- " marker) or one sentence (with its final period). Never paraphrase or join two sentences.
- metric_name: the metric as named in the text ("ARR", "logo churn"), null for customer \
mentions and factual claims.
- value_text: the number exactly as written ("3x", "$1.35 million", "< 2%", "120+"), or null.
- claimed_value in base units: USD as a plain number ($500K → 500000); shares as fractions \
(34% → 0.34); growth as a multiplier (3x → 3.0, "+160%" → 2.6, "grew 14%" → 1.14); counts \
as numbers; for customer_mention, the customer name exactly as written; null for factual.
- unit: USD | x | share | customers | null.
- qualifier: about (about, approximately, ~, nearly), more_than (more than, over, at least, \
N+), less_than (less than, under, below, <), or null.
- period_text: the period as written ("in 2025", "Q3 2025", "year over year", "at the end \
of 2024", "monthly"), or null if none."""


def _period_text(quote: str) -> str | None:
    """Период, как он назван в цитате (для few-shot примеров)."""
    pat = re.compile(
        r"(?:(?:in|during|for|by|as of|at the end of|by the end of|end of)\s+)?"
        r"(?:Q[1-4]\s+|H[12]\s+|(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+(?:\d{1,2},\s+)?)?(?:FY\s?)?20\d\d"
        r"|year over year|YoY|monthly|trailing 12-month",
        re.I,
    )
    m = pat.search(quote)
    return m.group(0) if m else None


# Как метрики называют в тексте — только для оформления few-shot примеров из эталона.
_METRIC_NAME_RE = re.compile(
    r"net revenue retention|gross revenue retention|logo churn|churn|LTV/CAC|CAC payback|"
    r"gross margin|burn multiple|ten largest customers|top-10 customer concentration|"
    r"average customer contract|customer count|\b(?:ARR|MRR|NRR|GRR|ACV)\b|revenue|"
    r"paying [a-z]+(?: [a-z]+)?|[a-z]+ (?:groups|teams|clinics|breweries|customers)",
    re.I,
)


def _example_row(g: dict) -> dict[str, Any]:
    """Строка эталона → строка ответа извлечения (пример для few-shot)."""
    quote, ctype, value = g["quote"], g["claim_type"], g.get("claimed_value")
    value_text = metric_name = None
    if ctype not in ("customer_mention", "factual"):
        nums = find_numbers(quote)
        value_text = nums[0].raw if nums else None
        m = _METRIC_NAME_RE.search(quote)
        metric_name = m.group(0) if m else g.get("metric_id")
    return {
        "quote": quote,
        "claim_type": ctype,
        "metric_name": metric_name,
        "value_text": value_text,
        "claimed_value": value,
        "unit": g.get("unit") if g.get("unit") in UNITS else None,
        "qualifier": g.get("qualifier"),
        "period_text": None if ctype in ("customer_mention", "factual") else _period_text(quote),
    }


def _gold_rows(company_dir: Path) -> list[dict]:
    path = Path(company_dir) / "gold" / "claims.jsonl"
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def fewshot_candidates(company_dir: Path) -> list[dict[str, Any]]:
    """Кандидаты в примеры: слайд дека или пресс-релиз целиком + эталонные строки по нему."""
    company_dir = Path(company_dir)
    docs = load_documents(company_dir)
    gold = _gold_rows(company_dir)
    out = []
    for doc, text in docs.items():
        if doc == "deck.md":
            for s in split_slides(text):
                rows = [
                    g for g in gold if g["doc"] == doc and g["location"].get("slide") == s["slide"]
                ]
                if rows:
                    frag = f"<!-- slide: {s['slide']} -->\n{s['text']}"
                    out.append(
                        {"company": company_dir.name, "doc": doc, "text": frag, "rows": rows}
                    )
        elif doc.startswith("press_release"):
            rows = [g for g in gold if g["doc"] == doc]
            if rows:
                # Пресс-релиз без раздела «About» — короче и без шаблонного текста.
                pars = split_blocks(text)
                cut = next((i for i, p in enumerate(pars) if p.startswith("## About")), len(pars))
                frag = "\n\n".join(pars[:cut])
                rows = [g for g in rows if g["quote"] in frag]
                if rows:
                    out.append(
                        {"company": company_dir.name, "doc": doc, "text": frag, "rows": rows}
                    )
    return out


def select_fewshot(fewshot_dirs: list[Path], n: int, seed: int = 0) -> list[dict[str, Any]]:
    """Детерминированный выбор n примеров из других компаний, покрывающих разные типы утверждений.

    Жадно: на каждом шаге — кандидат, добавляющий больше новых типов; при равенстве —
    из ещё не использованной компании; затем порядок перемешивания по seed.
    """
    if n <= 0:
        return []
    cands = [c for d in sorted(Path(x) for x in fewshot_dirs) for c in fewshot_candidates(d)]
    random.Random(seed).shuffle(cands)
    chosen: list[dict] = []
    types: set[str] = set()
    companies: set[str] = set()
    while cands and len(chosen) < n:

        def score(c: dict, types=types, companies=companies) -> tuple[int, int]:
            new = len({g["claim_type"] for g in c["rows"]} - types)
            return new, int(c["company"] not in companies)

        best = max(range(len(cands)), key=lambda i: score(cands[i]))  # первый максимум
        c = cands.pop(best)
        chosen.append(c)
        types |= {g["claim_type"] for g in c["rows"]}
        companies.add(c["company"])
    return chosen


def build_extract_prompt(doc: str, text: str, examples: list[dict[str, Any]]) -> str:
    """Сообщение для извлечения: примеры ДОКУМЕНТ→JSON, затем документ."""
    parts = []
    for i, ex in enumerate(examples, 1):
        answer = {"claims": [_example_row(g) for g in ex["rows"]]}
        parts.append(
            f'## Example {i}\n\n<document name="{ex["doc"]}">\n{ex["text"].strip()}\n</document>'
            f"\n\nAnswer:\n{json.dumps(answer, ensure_ascii=False)}"
        )
    parts.append(
        f'## Task\n\nExtract the claims from this document.\n\n<document name="{doc}">\n'
        f"{text.strip()}\n</document>"
    )
    return "\n\n".join(parts)


# ---------------------------------------------------------------- сопоставление

PERIOD_RULES = """\
## Period conventions (how the metric library reads period_start / period_end)

All periods are months 'YYYY-MM'; a value "at a month" means at the end of that month.
- Point-in-time metrics ({point}): period_start = null, period_end = the month of the value \
("at the end of 2024" → 2024-12; "in December 2025" → 2025-12; "in 2025" → 2025-12).
- Flow metrics over a period ({flow}): period_start = FIRST month of the period, period_end = \
last month ("in 2025" → 2025-01..2025-12; "Q3 2025" → 2025-07..2025-09). A churn rate stated \
"monthly" without a period is the average over the 12 months to the default period end.
- Growth (arr_growth, or claim_type growth of any point-in-time metric): period_start = the \
BASE month the growth is measured from, period_end = the final month ("in 2025" → \
2024-12..2025-12; "Q3 2025" → 2025-06..2025-09; "year over year" → 12 months before the end).
- 12-month retention ({retention}): period_start = the cohort month, 12 months before \
period_end ("in December 2025" or "in 2025" → 2024-12..2025-12).
- No period in the text: period_end = the default period end {default_end} (the last month \
covered by the billing export)."""

MAP_SYSTEM = """\
You map claims extracted from investor materials to a metric ontology, like choosing a \
function and its arguments in function calling. The value is computed later by a tested \
metric library; you only pick metric_id, claim_type and the period. Output JSON matching the \
schema, one row per input claim, with the same index.

Rules:
- metric_id must be an ontology id below, or null if the metric is not in the ontology or \
cannot be computed from billing data (then the claim is NOT_ENOUGH_DATA).
- claim_type: level (a USD value), count (a number of customers), share (a ratio), growth \
(a multiplier over a period). ARR growth is metric_id arr_growth with claim_type growth; \
growth of the customer count is metric_id active_customers with claim_type growth.
- Revenue for a period is revenue, not ARR; annualized recurring revenue is arr; average \
contract value is acv; revenue share of the largest customers is top10_concentration.

## Ontology metrics (generated from configs/ontology.yaml; definitions in Russian)

{catalog}

{rules}"""


def _flat(s: str) -> str:
    return " ".join(str(s).split())


def ontology_catalog(onto: dict[str, Any] | None = None) -> str:
    """Перечень метрик и вариантов из онтологии для промпта сопоставления."""
    onto = onto or load_ontology()
    lines = []
    for m in onto["metrics"]:
        lines.append(
            f"- {m['id']} — {m['name_ru']}; kind {m['kind']}, unit {m['unit']}. "
            f"Formula: {_flat(m['formula'])}. Standard: {_flat(m['standard_definition'])}"
        )
        for v in m.get("company_variants") or []:
            lines.append(f"  - company variant {v['variant_id']}: {_flat(v['description'])}")
    lines += ["", "Outside the ontology (metric_id null):"]
    lines += [f"- {m['id']} — {m['name_ru']}" for m in onto.get("out_of_ontology", [])]
    return "\n".join(lines)


def period_rules(default_end: str, onto: dict[str, Any] | None = None) -> str:
    """Конвенции периода по видам метрик (те же, что в `metrics.compute` / `default_start`)."""
    onto = onto or load_ontology()
    ids = {m["id"]: m for m in onto["metrics"]}
    retention = [i for i in ("nrr", "grr") if i in ids]
    flow = [i for i in ("revenue", "logo_churn") if i in ids]
    point = [i for i in ids if i not in {*retention, *flow, "arr_growth"}]
    return PERIOD_RULES.format(
        point=", ".join(point),
        flow=", ".join(flow),
        retention=", ".join(retention),
        default_end=default_end,
    )


def map_system(default_end: str) -> str:
    return MAP_SYSTEM.format(catalog=ontology_catalog(), rules=period_rules(default_end))


def build_map_prompt(doc: str, claims: list[dict[str, Any]], default_end: str) -> str:
    """Сообщение сопоставления: пронумерованные числовые утверждения документа."""
    rows = [
        {
            "index": i,
            "quote": c["quote"],
            "claim_type": c["claim_type"],
            "metric_name": c.get("metric_name"),
            "value_text": c.get("value_text"),
            "claimed_value": c.get("claimed_value"),
            "unit": c.get("unit"),
            "period_text": c.get("period_text"),
        }
        for i, c in enumerate(claims)
    ]
    return f"Document: {doc}. Default period end: {default_end}.\n\nClaims:\n" + "\n".join(
        json.dumps(r, ensure_ascii=False) for r in rows
    )
