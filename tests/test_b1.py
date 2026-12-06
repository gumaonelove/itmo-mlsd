"""Бейзлайн B1: сборка запроса, разбор ответа фейковой LLM, поведение без ответа."""

from __future__ import annotations

import hashlib
import io

import pandas as pd
import pytest

from dd_verifier.pipeline import b1
from dd_verifier.pipeline.llm import LLMRequest
from dd_verifier.pipeline.schema import ALL_VERDICTS, CLAIM_TYPES, RunContext

DECK = """<!-- slide: 1 -->
# Acme

- Kitchen software

<!-- slide: 2 -->
## Traction

- ARR of $15K at the end of May 2024
- Customers include Blue Fork Group LLC
"""

PRESS = """# Acme shares update

AUSTIN, June 1, 2024 — Acme shared an update.

Acme reached ARR of $15K.

Acme became an official partner of Hopsheet.
"""

MEMO = """<!-- page: 1 -->
# Acme: CFO memo

ARR includes annualized implementation fees.
"""


class FakeLLM:
    """LLM с заранее заданным ответом; запоминает запросы."""

    model = "fake"

    def __init__(self, response):
        self.response = response
        self.requests: list[LLMRequest] = []

    def complete(self, req: LLMRequest):
        self.requests.append(req)
        return self.response


@pytest.fixture
def company(tiny_tables, tmp_path):
    """Каталог компании: таблицы из conftest, три документа и cohorts.xlsx."""
    root = tmp_path / "acme"
    (root / "documents").mkdir(parents=True)
    for name, df in tiny_tables.items():
        df.to_csv(root / f"{name}.csv", index=False, date_format="%Y-%m-%d")
    (root / "documents" / "deck.md").write_text(DECK, encoding="utf-8")
    (root / "documents" / "press_release_01.md").write_text(PRESS, encoding="utf-8")
    (root / "documents" / "cfo_memo.md").write_text(MEMO, encoding="utf-8")
    with pd.ExcelWriter(root / "cohorts.xlsx") as xw:
        pd.DataFrame(
            {"cohort_go_live_month": ["2024-02"], "2024-04": [1234.56], "2024-05": [1300.4]}
        ).to_excel(xw, sheet_name="cohort_mrr", index=False)
        pd.DataFrame({"note": ["Churned customers removed."]}).to_excel(
            xw, sheet_name="notes", index=False
        )
    return root


def _claim(**kw):
    base = {
        "doc": "deck.md",
        "quote": "ARR of $15K at the end of May 2024",
        "claim_type": "level",
        "metric_id": "arr",
        "claimed_value": 15000,
        "unit": "USD",
        "period_start": None,
        "period_end": "2024-05",
        "qualifier": None,
        "computed_value": 14280.0,
        "verdict": "SUPPORTED",
        "confidence": 0.8,
        "explanation": "MRR 1190 x 12",
    }
    return base | kw


def test_table_aggregates(company):
    text = b1.table_aggregates(company)
    # сырые суммы: годовая предоплата 12 000 EUR целиком в 2024-02, void и кредит-нота отдельно
    assert "subscription/EUR" in text
    assert "12000" in text
    assert "void/USD" in text and "credit_note/USD" in text
    assert "reseller_fee/USD" in text
    # клиенты: справочник имён по статусам и когорты как есть (суммы округлены)
    assert "Blue Fork Group LLC" in text
    assert "Golden Ladle Inc. (2024-04)" in text
    assert "pilots never live (1): Oak Table" in text
    assert "1235" in text and "Churned customers removed." in text
    # без библиотеки метрик: MRR/ARR в агрегатах не считаются
    assert "MRR" not in text and "ARR" not in text


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_build_request(company, version):
    req = b1.build_request(company, RunContext(run=2, config={"prompt_version": version}))
    assert req.tag == "b1.registry" and req.run == 2
    # все документы целиком и агрегаты
    for text in (DECK, PRESS, MEMO):
        assert text.strip() in req.prompt
    assert '<document name="press_release_01.md">' in req.prompt
    assert "<data_room_aggregates>" in req.prompt
    # шкала, пороги P5 и определения генерируются из онтологии
    for verdict in ALL_VERDICTS:
        assert verdict in req.system
    assert "lower 5%, upper 25%" in req.system
    assert "lower 1 pp, upper 3 pp" in req.system
    assert "- nrr — kind share" in req.system and "ltv_to_cac" in req.system
    # v2: чек-лист, ловушка когорт, период по умолчанию — конец выгрузки
    if version == "v2":
        assert "Pass 1" in req.prompt and "(2024-05)" in req.prompt
        assert "COMPANY's own definitions" in req.prompt
    else:
        assert "Pass 1" not in req.prompt


def test_prompt_versions_differ_and_unknown_fails(company):
    r1 = b1.build_request(company, RunContext())
    r2 = b1.build_request(company, RunContext(config={"prompt_version": "v2"}))
    assert r1.key("m") != r2.key("m")
    with pytest.raises(ValueError):
        b1.build_request(company, RunContext(config={"prompt_version": "v9"}))


def test_schema_all_required():
    schema = b1.response_schema()
    item = schema["properties"]["claims"]["items"]
    assert schema["type"] == "object"
    assert set(item["required"]) == set(item["properties"])
    assert item["properties"]["claim_type"]["enum"] == list(CLAIM_TYPES)
    assert None in item["properties"]["metric_id"]["enum"]


def test_predict_parses_response(company):
    response = {
        "claims": [
            _claim(),
            # повтор в пресс-релизе, документ без расширения
            _claim(doc="press_release_01", quote="Acme reached ARR of $15K."),
            # упоминание клиента с типографскими кавычками и лишними пробелами
            _claim(
                quote="Customers  include Blue Fork Group LLC",
                claim_type="customer_mention",
                metric_id=None,
                claimed_value="Blue Fork Group LLC",
                unit=None,
                computed_value=None,
            ),
            _claim(
                doc="press_release_01.md",
                quote="Acme is the market leader",
                claim_type="factual",
                metric_id=None,
                claimed_value=None,
                verdict="FACTUAL_OUT_OF_SCOPE",
                period_end="end of 2024",
                confidence=1.7,
            ),
        ]
    }
    llm = FakeLLM(response)
    preds = b1.predict_company(company, RunContext(llm=llm, run=1))
    assert len(llm.requests) == 1
    assert len(preds) == 4
    p0, p1, p2, p3 = preds
    assert (p0.system, p0.run, p0.company_id) == ("b1", 1, "acme")
    assert p0.location == {"slide": 2}
    assert p0.claimed_value == 15000 and p0.computed_value == 14280.0
    assert p0.evidence == {"reason": "MRR 1190 x 12", "calc": None, "quote_ok": True}
    assert p0.delta is None and p0.company_variant is None

    assert p1.doc == "press_release_01.md" and p1.location == {"paragraph": 3}
    assert p1.quote == "Acme reached ARR of $15K."

    assert p2.quote == "Customers include Blue Fork Group LLC"
    assert p2.location == {"slide": 2} and p2.evidence["quote_ok"] is True
    assert p2.claimed_value == "Blue Fork Group LLC"

    # не подстрока: location пустой, quote_ok = False; период вне формата → None
    assert p3.location == {} and p3.evidence["quote_ok"] is False
    assert p3.quote == "Acme is the market leader"
    assert p3.period_end is None and p3.confidence == 1.0


def test_predict_none_returns_empty(company):
    llm = FakeLLM(None)
    assert b1.predict_company(company, RunContext(llm=llm)) == []
    assert len(llm.requests) == 1


@pytest.mark.parametrize(
    ("text", "quote", "expected"),
    [
        ("- ARR of $15K now", "ARR of $15K", "ARR of $15K"),
        ("the “best” tool.", 'the "best" tool', "the “best” tool"),
        ("ARR\nof $15K", "ARR of $15K", "ARR\nof $15K"),
        ("ARR of $15K", "- ARR of $15K.", "ARR of $15K"),
        ("ARR of $15K", "ARR of $20K", None),
    ],
)
def test_match_quote(text, quote, expected):
    assert b1.match_quote(text, quote) == expected


# ---------------------------------------------------------------- версия v3

# sha256 текста агрегатов v1/v2 на фикстуре: v1 и v2 должны остаться побайтно прежними,
# иначе ответы LLM в кэше перестанут находиться.
AGG_V1_SHA256 = "27d484ca6e4d02f332ce2b9d9bb7e7149f5422eb6f765957b8f5c6d93504d915"
V3_ONLY = (
    "churned_before_go_live",
    "live_not_churned_with_subscription_invoice",
    "### By month: customers active at the start of the month",
    "## Revenue by customer",
    "### Multi-month invoices by start month, service length and currency",
)


def test_v1_v2_aggregates_unchanged(company):
    text = b1.table_aggregates(company)
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == AGG_V1_SHA256
    assert b1.table_aggregates(company, version="v2") == text
    assert "multi_month_subtotal/EUR" in text and "multi_month_n_months_avg" in text
    for marker in V3_ONLY:
        assert marker not in text
    for version in ("v1", "v2"):
        req = b1.build_request(company, RunContext(config={"prompt_version": version}))
        assert "as short as possible while containing the whole claim" in req.system
        assert "one whole slide bullet" not in req.system
        for marker in V3_ONLY:
            assert marker not in req.prompt


def test_v3_request(company):
    req = b1.build_request(company, RunContext(config={"prompt_version": "v3"}))
    r1 = b1.build_request(company, RunContext(config={"prompt_version": "v1"}))
    assert req.key("m") != r1.key("m")
    # задача как у v1, правило цитаты как у MVP
    assert "Pass 1" not in req.prompt and b1._TASK_V1 in req.prompt
    assert "one whole slide bullet" in req.system and "as short as possible" not in req.system
    for marker in V3_ONLY:
        assert marker in req.prompt
    # многомесячные инвойсы — по сроку, без среднего срока
    assert "multi_month_n_months_avg" not in req.prompt
    assert "2024-02,12,EUR,12000" in req.prompt


def test_v3_churn_and_revenue_blocks(tiny_tables, company):
    # клиент C6 подписал договор и ушёл, так и не запустившись
    cust = tiny_tables["customers"]
    extra = cust.iloc[[4]].assign(
        customer_id="C6",
        customer_name="Never Live Co",
        signed_date=pd.Timestamp("2024-01-05"),
        churn_date=pd.Timestamp("2024-04-15"),
    )
    pd.concat([cust, extra]).to_csv(company / "customers.csv", index=False, date_format="%Y-%m-%d")
    v1 = b1.table_aggregates(company)
    v3 = b1.table_aggregates(company, version="v3")

    def quarter(text):
        blk = text.split("### By quarter\n")[1].split("\n\n")[0]
        return pd.read_csv(io.StringIO(blk)).set_index("period_end")

    q1, q3 = quarter(v1), quarter(v3)
    # 2024-Q2: в v1 оба ушедших, в v3 — только запущенный C2, C6 — отдельно
    assert q1.loc["2024-05", "churned_in_quarter"] == 2
    assert q3.loc["2024-05", "churned_in_quarter"] == 1
    assert q3.loc["2024-05", "churned_before_go_live"] == 1
    # на 2024-03 живы C1, C2, C3; подписочный инвойс за март есть у всех троих
    assert q3.loc["2024-03", "live_not_churned"] == 3
    assert q3.loc["2024-03", "live_not_churned_with_subscription_invoice"] == 3

    # помесячно: в апреле 2024 на начало месяца активны C1, C2, C3, ушёл C2
    blk = v3.split("churned during the month\n")[1].split("\n\n")[0]
    monthly = pd.read_csv(io.StringIO(blk)).set_index("month")
    assert monthly.loc["2024-04"].tolist() == [3, 1]

    # выручка по клиентам за 2023-06..2024-05: C1 — 4 месяца по 1 200 $ подписки
    # + 2 000 $ внедрения + 300 $ обучения; C3 — net 400 + 360 + 480
    blk = v3.split("### Top 15 customers by revenue in the window\n")[1].split("\n\n")[0]
    top = pd.read_csv(io.StringIO(blk)).set_index("customer_id")["net_usd"]
    assert top["C1"] == 4 * 1200 + 2000 + 300
    assert top["C3"] == 1240
