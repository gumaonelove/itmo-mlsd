"""Предобработка документов: блоки, цитаты, числа и периоды (примеры из дизайн-документа)."""

from __future__ import annotations

import pytest

from dd_verifier.pipeline.preprocess import (
    default_period_end,
    find_numbers,
    iter_blocks,
    locate_quote,
    parse_period,
    percent_growth_to_multiplier,
)

DECK = """<!-- slide: 1 -->
# Pantrio

- Inventory management for restaurant groups
- Series A investor presentation

<!-- slide: 5 -->
<!-- image-only -->
![Product](images/slide_05.png)

<!-- slide: 6 -->
## Customers

- Customers include Glen Oven, Inc.
- 120+ restaurant groups use Pantrio every day
- 51 paying restaurant groups at the end of 2024

<!-- slide: 7 -->
## Traction

- ARR grew 3x in 2025
- Revenue of $1.35 million in 2025

<!-- slide: 8 -->
## Retention and unit economics

- Net revenue retention of over 105% in December 2025
- Logo churn < 2% monthly
- LTV/CAC of 5.2x
- Top-10 customer concentration: 34% of trailing 12-month revenue
"""

PRESS = """# Pantrio shares business update

AUSTIN, January 15, 2026 — Pantrio, the inventory management platform for restaurant groups, \
today shared an update on its business.

Pantrio grew ARR 3x in 2025.

The company reports LTV/CAC of 5.2x. Pantrio generated $500K in revenue in 2024.

River Plate Inc. recently rolled out Pantrio across its operations. Sales in the U.S. grew \
fast. Revenue hit $1.35 million.

"Our customers trust us with work they cannot afford to get wrong," said the CEO of Pantrio.
"""


def test_deck_blocks():
    blocks = iter_blocks("deck.md", DECK)
    assert all(b.text in DECK for b in blocks)
    texts = {b.text: b for b in blocks}
    assert texts["Customers include Glen Oven, Inc."].location == {"slide": 6}
    assert texts["Customers include Glen Oven, Inc."].kind == "bullet"
    assert texts["Traction"].kind == "heading"
    images = [b for b in blocks if b.image_only]
    assert len(images) == 1 and images[0].location == {"slide": 5}
    assert not any("<!--" in b.text for b in blocks)


def test_press_release_blocks():
    blocks = iter_blocks("press_release_01.md", PRESS)
    assert all(b.text in PRESS for b in blocks)
    assert blocks[0].kind == "heading" and blocks[0].location == {"paragraph": 1}
    by_par = {}
    for b in blocks:
        by_par.setdefault(b.location["paragraph"], []).append(b.text)
    assert by_par[3] == ["Pantrio grew ARR 3x in 2025."]
    assert by_par[4] == [
        "The company reports LTV/CAC of 5.2x.",
        "Pantrio generated $500K in revenue in 2024.",
    ]
    # 'Inc.', 'U.S.' и '$1.35' не рвут предложение.
    assert by_par[5] == [
        "River Plate Inc. recently rolled out Pantrio across its operations.",
        "Sales in the U.S. grew fast.",
        "Revenue hit $1.35 million.",
    ]
    assert len(by_par[6]) == 1


def test_locate_quote():
    assert locate_quote("deck.md", DECK, "LTV/CAC of 5.2x") == {"slide": 8}
    assert locate_quote("deck.md", DECK, "120+ restaurant groups use Pantrio every day") == {
        "slide": 6
    }
    assert locate_quote("p.md", PRESS, "Pantrio generated $500K in revenue in 2024.") == {
        "paragraph": 4
    }
    assert locate_quote("p.md", PRESS, "not in the document") is None


def _one(text: str):
    nums = find_numbers(text)
    assert len(nums) == 1, nums
    return nums[0]


@pytest.mark.parametrize(
    ("text", "value", "unit", "qualifier"),
    [
        ("Revenue of $1.65 million in 2025", 1_650_000.0, "USD", None),
        ("Revenue of $500K in 2024", 500_000.0, "USD", None),
        ("On track to reach $1.9M ARR by the end of 2026", 1_900_000.0, "USD", None),
        ("ARR grew 3x in 2025", 3.0, "x", None),
        ("120+ restaurant groups use Pantrio every day", 120.0, None, "more_than"),
        ("Logo churn < 2% monthly", 0.02, "share", "less_than"),
        ("Net revenue retention of over 105% in December 2025", 1.05, "share", "more_than"),
        ("Top-10 customer concentration: 34% of trailing 12-month revenue", 0.34, "share", None),
        ("~140 logistics teams use Routelane every day", 140.0, None, "about"),
        ("Monthly logo churn of less than 2.5% in 2025", 0.025, "share", "less_than"),
        ("Trusted by 1,250 accounting firms", 1250.0, None, None),
        ("Gross revenue retention exceeded 70% for 2025", 0.70, "share", "more_than"),
        ("Customer base exceeds 120 restaurant groups", 120.0, None, "more_than"),
        ("Greater than 120 restaurant groups", 120.0, None, "more_than"),
        ("ARR surpassed $2M", 2_000_000.0, "USD", "more_than"),
        ("ARR topped $2M", 2_000_000.0, "USD", "more_than"),
        ("120 or more restaurant groups", 120.0, None, "more_than"),
        ("No less than 120 restaurant groups", 120.0, None, "more_than"),
        ("Logo churn of no more than 2%", 0.02, "share", "less_than"),
        ("Logo churn of at most 2%", 0.02, "share", "less_than"),
        ("Fewer than 30 logos churned", 30.0, None, "less_than"),
    ],
)
def test_find_numbers(text, value, unit, qualifier):
    n = _one(text)
    assert n.value == pytest.approx(value)
    assert (n.unit, n.qualifier) == (unit, qualifier)
    assert text[n.start : n.end].strip() == n.raw


def test_signed_percent_growth():
    n = _one("Revenue +160% year over year")
    assert n.signed_percent and n.value == pytest.approx(1.6)
    assert percent_growth_to_multiplier(n.value) == pytest.approx(2.6)
    assert _one("ARR grew 14% in Q3 2025").signed_percent
    assert not _one("NRR: 98% at the end of 2025").signed_percent


def test_years_and_dates_skipped():
    assert find_numbers("AUSTIN, January 15, 2026 — Pantrio shared an update") == []
    assert find_numbers("The billing export covers 2023-01 to 2025-12.") == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Revenue of $1.35 million in 2025", ("2025-01", "2025-12", False)),
        ("51 paying restaurant groups at the end of 2024", (None, "2024-12", False)),
        ("NRR of 123% as of December 31, 2024", (None, "2024-12", False)),
        ("Net revenue retention of over 105% in December 2025", (None, "2025-12", False)),
        ("Customer count up 2.5x year over year", ("2024-12", "2025-12", False)),
        ("ARR grew 2.3x YoY", ("2024-12", "2025-12", False)),
        ("LTV/CAC of 5.2x", (None, "2025-12", False)),
        ("ARR grew 14% in Q3 2025", ("2025-07", "2025-09", False)),
        ("On track to reach $5.5 million ARR by the end of 2026", (None, "2026-12", True)),
        ("We expect 300 customers by 2028", (None, "2028-12", True)),
        ("We will double revenue", (None, "2025-12", True)),
        ("ARR rose 14% in the third quarter of 2025", ("2025-07", "2025-09", False)),
        ("Revenue in the first half of 2025", ("2025-01", "2025-06", False)),
        ("Second half 2024 revenue", ("2024-07", "2024-12", False)),
        ("NRR of 110% as of June of 2024", (None, "2024-06", False)),
        ("Churn of 1.5% in June of 2025", (None, "2025-06", False)),
        ("Full-year 2025 revenue of $2M", ("2025-01", "2025-12", False)),
        ("ARR grew 2.1x since the end of 2024", ("2025-01", "2025-12", False)),
        ("ARR grew 1.8x since December 2024", ("2025-01", "2025-12", False)),
        ("ARR grew from December 2024 to December 2025", ("2025-01", "2025-12", False)),
        ("between the end of 2024 and the end of 2025", ("2025-01", "2025-12", False)),
        ("Revenue from enterprise customers in 2025", ("2025-01", "2025-12", False)),
        ("ARR grew 2.3x year-over-year", ("2024-12", "2025-12", False)),
        ("ARR over the trailing twelve months", ("2024-12", "2025-12", False)),
    ],
)
def test_parse_period(text, expected):
    assert parse_period(text, "2025-12") == expected


def test_default_period_end(tiny_tables, tmp_path):
    for name, df in tiny_tables.items():
        df.to_csv(tmp_path / f"{name}.csv", index=False, date_format="%Y-%m-%d")
    assert default_period_end(tmp_path) == "2024-05"
