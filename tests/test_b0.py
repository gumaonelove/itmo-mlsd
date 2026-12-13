"""Бейзлайн B0: извлечение по словарю, типы утверждений, периоды и сквозной прогон."""

from __future__ import annotations

import pytest

from dd_verifier.pipeline.b0 import (
    Draft,
    _period_for,
    extract_customers,
    extract_numeric,
    keyword_hits,
    load_keywords,
    predict_company,
)
from dd_verifier.pipeline.schema import RunContext


def _one(text: str) -> Draft:
    drafts = extract_numeric(text)
    assert len(drafts) == 1, drafts
    return drafts[0]


@pytest.mark.parametrize(
    ("text", "ctype", "metric", "value", "qualifier"),
    [
        ("$2.6M ARR at the end of 2025", "level", "arr", 2.6e6, None),
        ("MRR of $175K at the end of 2025", "level", "mrr", 175e3, None),
        ("Revenue of $1.35 million in 2025", "level", "revenue", 1.35e6, None),
        ("ARR grew 3x in 2025", "growth", "arr_growth", 3.0, None),
        ("ARR grew 14% in Q3 2025", "growth", "arr_growth", 1.14, None),
        ("Customer count up 2.5x year over year", "growth", "active_customers", 2.5, None),
        ("Net revenue retention of over 105% in December 2025", "share", "nrr", 1.05, "more_than"),
        ("Dollar-based net retention rate of 118%", "share", "nrr", 1.18, None),
        ("GRR: more than 70% in 2025", "share", "grr", 0.7, "more_than"),
        ("Logo churn < 2% monthly", "share", "logo_churn", 0.02, "less_than"),
        (
            "Top-10 customer concentration: 34% of trailing 12-month revenue",
            "share",
            "top10_concentration",
            0.34,
            None,
        ),
        (
            "The ten largest customers account for 23% of revenue.",
            "share",
            "top10_concentration",
            0.23,
            None,
        ),
        ("Average contract value of $64K at the end of 2025", "level", "acv", 64e3, None),
        (
            "Over 1,200 customers at the end of 2024",
            "count",
            "active_customers",
            1200.0,
            "more_than",
        ),
        ("LTV/CAC of 5.2x", "out_of_ontology", None, 5.2, None),
        ("Burn multiple of 1.6x", "out_of_ontology", None, 1.6, None),
        ("Gross margin of 78%", "out_of_ontology", None, 0.78, None),
    ],
)
def test_extract_numeric(text, ctype, metric, value, qualifier):
    d = _one(text)
    assert d.claim_type == ctype
    assert d.metric_id == metric
    assert d.claimed_value == pytest.approx(value)
    assert d.qualifier == qualifier


@pytest.mark.parametrize(
    "text",
    [
        "Founded in 2019 by two engineers",  # год — не утверждение
        "ARR definitions changed in 2024",  # год рядом с метрикой
        "Customers since 2021",
        "Raising a Series A to scale sales and product",
        "Errors and manual work eat into thin margins",
        "Top-10 customers by revenue",  # «10» — часть названия метрики
        "Over the last 12 months we hired a sales team",  # длительность
        "Revenue grew strongly",  # метрика без числа
    ],
)
def test_extract_negative(text):
    assert extract_numeric(text) == []


def test_longest_keyword_wins():
    hits = keyword_hits("Net revenue retention of 84% in 2025", load_keywords())
    assert [h.label for h in hits] == ["nrr"]


def test_growth_verb_without_number():
    d = _one("We tripled ARR in 2025")
    assert (d.claim_type, d.metric_id, d.claimed_value) == ("growth", "arr_growth", 3.0)


def test_unit_mismatch_is_skipped():
    # Проценты у метрики уровня без слова роста — не утверждение B0.
    assert extract_numeric("Revenue of 40% from enterprise clients in 2025") == []


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("Customers include Glen Oven, Inc.", ["Glen Oven, Inc."]),
        (
            "Customers include Ember Cargo Group and Blue Fork LLC",
            ["Ember Cargo Group", "Blue Fork LLC"],
        ),
        (
            "RIVER EATERY COLLECTIVE recently rolled out Pantrio across its operations.",
            ["RIVER EATERY COLLECTIVE"],
        ),
        (
            "Fox Ledger Holdings, Inc. runs its operations on Tallybird",
            ["Fox Ledger Holdings, Inc."],
        ),
        ("Olive Plate Inc. selected Pantrio to replace spreadsheets.", ["Olive Plate Inc."]),
        ("The company now runs on Pantrio", []),
        ("Pantrio selected a new auditor", []),  # само название компании — не клиент
        ("Revenue of $500K in 2024", []),
    ],
)
def test_extract_customers(text, names):
    assert extract_customers(text, own_name="Pantrio") == names


def test_period_conventions():
    end = "2025-12"
    growth = Draft("growth", "arr_growth", 3.0, "x", None, "arr")
    assert _period_for(growth, "2025-01", end) == ("2024-12", end)  # «in 2025»
    assert _period_for(growth, "2025-07", "2025-09") == ("2025-06", "2025-09")  # «Q3 2025»
    assert _period_for(growth, None, end) == ("2024-12", end)
    assert _period_for(growth, "2024-12", end) == ("2024-12", end)  # YoY
    churn = Draft("share", "logo_churn", 0.02, "share", None, "logo_churn")
    assert _period_for(churn, None, end) == ("2025-01", end)
    nrr = Draft("share", "nrr", 1.2, "share", None, "nrr")
    assert _period_for(nrr, None, "2024-10") == ("2023-10", "2024-10")
    arr = Draft("level", "arr", 1e6, "USD", None, "arr")
    assert _period_for(arr, "2025-01", end) == (None, end)


DECK = """<!-- slide: 1 -->
# Acme

- Inventory software founded in 2019

<!-- slide: 2 -->
## Traction

- ARR of $20.2K at the end of May 2024
- 2 paying customers
- Customers include Blue Fork Group LLC and Golden Ladle Inc.
- LTV/CAC of 4x
- On track to reach $1M ARR by the end of 2026

<!-- slide: 3 -->
<!-- image-only -->
![Chart](images/slide_03.png)
"""

PRESS = """# Acme update

Oak Table selected Acme to replace spreadsheets. Acme was founded in 2020.
"""


@pytest.fixture
def company(tiny_tables, tmp_path):
    root = tmp_path / "acme"
    (root / "documents").mkdir(parents=True)
    for name, df in tiny_tables.items():
        df.to_csv(root / f"{name}.csv", index=False, date_format="%Y-%m-%d")
    (root / "documents" / "deck.md").write_text(DECK, encoding="utf-8")
    (root / "documents" / "press_release_01.md").write_text(PRESS, encoding="utf-8")
    (root / "documents" / "cfo_memo.md").write_text("ARR of $1M.\n", encoding="utf-8")
    return root


def test_predict_company_end_to_end(company):
    preds = predict_company(company, RunContext())
    got = {(p.doc, p.claim_type, p.metric_id, p.claimed_value): p for p in preds}
    assert len(got) == len(preds) == 7
    assert all(p.system == "b0" and p.doc != "cfo_memo.md" for p in preds)

    arr = got[("deck.md", "level", "arr", 20200.0)]
    assert arr.verdict == "SUPPORTED" and arr.computed_value == pytest.approx(20160.0)
    assert arr.period_end == "2024-05" and arr.location == {"slide": 2}
    assert arr.evidence["calc"] and arr.evidence["quote_ok"]

    assert got[("deck.md", "count", "active_customers", 2.0)].verdict == "SUPPORTED"
    names = {"Blue Fork Group LLC": "SUPPORTED", "Golden Ladle Inc.": "CONTRADICTED"}
    for name, verdict in names.items():
        assert got[("deck.md", "customer_mention", None, name)].verdict == verdict
    assert got[("deck.md", "out_of_ontology", None, 4.0)].verdict == "NOT_ENOUGH_DATA"
    fc = got[("deck.md", "forecast", "arr", 1e6)]
    assert fc.verdict == "UNVERIFIABLE" and fc.period_end == "2026-12"
    oak = got[("press_release_01.md", "customer_mention", None, "Oak Table")]
    assert oak.verdict == "CONTRADICTED" and oak.location == {"paragraph": 2}

    docs = {p.doc: (company / "documents" / p.doc).read_text() for p in preds}
    assert all(p.quote in docs[p.doc] for p in preds)


def test_calc_error_is_not_enough_data(company):
    # Период вне покрытия данными → NOT_ENOUGH_DATA с причиной, без исключения.
    deck = DECK.replace("at the end of May 2024", "at the end of 2021")
    (company / "documents" / "deck.md").write_text(deck, encoding="utf-8")
    preds = predict_company(company, RunContext())
    arr = next(p for p in preds if p.metric_id == "arr" and p.claim_type == "level")
    assert arr.verdict == "NOT_ENOUGH_DATA" and arr.evidence["reason"]
