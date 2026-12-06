"""MVP-пайплайн: сквозной прогон с фейковой LLM, цитаты, пропуски ответов, few-shot, BM25."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from dd_verifier.pipeline import mvp
from dd_verifier.pipeline.llm import LLMRequest
from dd_verifier.pipeline.mvp.extract import merge_samples, normalize, validate_quote
from dd_verifier.pipeline.mvp.mapping import apply_mapping, resolve_period
from dd_verifier.pipeline.mvp.prompts import select_fewshot
from dd_verifier.pipeline.mvp.retrieve import find_definition
from dd_verifier.pipeline.schema import RunContext
from dd_verifier.synth.generator import generate

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "synth.yaml"


@pytest.fixture(scope="module")
def dev_root(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("synthetic_mvp")
    generate(CONFIG, out, only=["pantrio", "routelane"])
    return out / "dev"


def _claim(quote, ctype, value=None, unit=None, qualifier=None, period=None, name=None, vt=None):
    return {
        "quote": quote,
        "claim_type": ctype,
        "metric_name": name,
        "value_text": vt,
        "claimed_value": value,
        "unit": unit,
        "qualifier": qualifier,
        "period_text": period,
    }


DECK_CLAIMS = [
    _claim("ARR grew 3x in 2025", "growth", 3.0, "x", period="in 2025", name="ARR", vt="3x"),
    _claim("Logo churn < 2% monthly", "share", 0.02, "share", "less_than", "monthly", "churn"),
    _claim("Customers include Glen Oven, Inc.", "customer_mention", "Glen Oven, Inc."),
    _claim("LTV/CAC of 5.2x", "out_of_ontology", 5.2, "x", name="LTV/CAC", vt="5.2x"),
    _claim("Pantrio grew ARR 4x in 2025", "growth", 4.0, "x"),  # нет в документе
    _claim("- Revenue of $1.35 million in 2025", "level", 1.35e6, "USD", period="in 2025"),
]
MAP_ROWS = {
    "ARR grew 3x in 2025": ("arr_growth", "growth", "2024-12", "2025-12"),
    "Logo churn < 2% monthly": ("logo_churn", "share", "2025-01", "2025-12"),
    "Revenue of $1.35 million in 2025": ("revenue", "level", "2025-01", "2025-12"),
}


class FakeLLM:
    """Отвечает по tag заготовленными dict; `none_tags` — теги без ответа (replay-промах)."""

    model = "fake"

    def __init__(self, none_tags=()):
        self.none_tags = set(none_tags)
        self.requests: list[LLMRequest] = []

    def complete(self, req: LLMRequest):
        self.requests.append(req)
        if req.tag in self.none_tags:
            return None
        if req.tag == "mvp.extract":
            doc = re.findall(r'<document name="([^"]+)">', req.prompt)[-1]
            return {"claims": DECK_CLAIMS if doc == "deck.md" else []}
        assert req.tag == "mvp.map"
        rows = []
        for line in req.prompt.split("Claims:\n", 1)[1].splitlines():
            i = int(re.search(r'"index": (\d+)', line).group(1))
            quote = re.search(r'"quote": "([^"]+)"', line).group(1)
            m, t, s, e = MAP_ROWS[quote]
            rows.append(
                {"index": i, "metric_id": m, "claim_type": t, "period_start": s, "period_end": e}
            )
        return {"mappings": rows}


def _run(dev_root, llm, **config):
    ctx = RunContext(llm=llm, config=config, fewshot_dirs=[dev_root / "routelane"])
    return {p.quote: p for p in mvp.predict_company(dev_root / "pantrio", ctx)}


def test_end_to_end_pantrio(dev_root):
    preds = _run(dev_root, FakeLLM())
    g = preds["ARR grew 3x in 2025"]
    assert (g.verdict, g.metric_id, g.claim_type) == ("EXAGGERATED", "arr_growth", "growth")
    assert (g.period_start, g.period_end, g.location) == ("2024-12", "2025-12", {"slide": 7})
    assert g.computed_value == pytest.approx(2.6, rel=0.03)
    assert g.delta == pytest.approx(0.15, abs=0.02)
    assert g.company_variant == "incl_one_time"
    assert "incl_one_time" in g.explanation and "стр. 3" in g.explanation
    assert g.evidence["calc"] and g.evidence["sql"]
    assert any("implementation" in d["text"] for d in g.evidence["definition"])
    assert (g.system, g.run) == ("mvp", 0)

    churn = preds["Logo churn < 2% monthly"]
    assert (churn.verdict, churn.qualifier) == ("CONTRADICTED", "less_than")
    assert churn.company_variant == "excl_pilots_and_small"
    assert preds["Customers include Glen Oven, Inc."].verdict == "CONTRADICTED"
    assert preds["LTV/CAC of 5.2x"].verdict == "NOT_ENOUGH_DATA"
    rev = preds["Revenue of $1.35 million in 2025"]  # цитата починена: снят маркер «- »
    assert rev.verdict == "SUPPORTED" and rev.confidence < 1.0
    assert "Pantrio grew ARR 4x in 2025" not in preds  # невалидная цитата отброшена
    assert all(0 < p.confidence <= 1 for p in preds.values())


def test_missing_responses_skip_calls(dev_root):
    assert _run(dev_root, FakeLLM(none_tags={"mvp.extract"})) == {}
    preds = _run(dev_root, FakeLLM(none_tags={"mvp.map"}))
    # Без сопоставления остаются только нечисловые утверждения.
    assert set(preds) == {"Customers include Glen Oven, Inc.", "LTV/CAC of 5.2x"}


def test_validate_quote_repair_and_drop():
    text = "<!-- slide: 1 -->\n## Traction\n\n- ARR grew 3x in 2025\n- Revenue of $1.35M in 2025\n"
    assert validate_quote("deck.md", text, "ARR grew 3x in 2025") == (
        "ARR grew 3x in 2025",
        {"slide": 1},
        False,
    )
    fixed = validate_quote("deck.md", text, "ARR grew 3x in 2025.")
    assert fixed is not None and fixed[0] == "ARR grew 3x in 2025" and fixed[2]
    assert validate_quote("deck.md", text, "Gross margin is 80%") is None


def test_self_consistency_majority():
    def c(q, v):
        return dict(_claim(q, "level", v), doc="d", location={}, repaired=False)

    merged = merge_samples([[c("A", 1.0), c("B", 2.0)], [c("A", 1.0)], [c("A", 5.0)]])
    assert [m["quote"] for m in merged] == ["A"]
    assert merged[0]["claimed_value"] == 1.0 and merged[0]["slots_disagree"]


def test_fewshot_deterministic_and_other_companies(dev_root):
    dirs = [dev_root / "routelane"]
    a, b = select_fewshot(dirs, 3, seed=0), select_fewshot(dirs, 3, seed=0)
    assert [x["text"] for x in a] == [x["text"] for x in b] and len(a) == 3
    assert {x["company"] for x in a} == {"routelane"}
    assert select_fewshot(dirs, 0) == []
    llm = FakeLLM()
    ctx = RunContext(llm=llm, fewshot_dirs=[dev_root / "pantrio", dev_root / "routelane"])
    mvp.predict_company(dev_root / "pantrio", ctx)
    extract = [r for r in llm.requests if r.tag == "mvp.extract"]
    examples = extract[0].prompt.split("## Task")[0]
    assert "Example 1" in examples and "Pantrio" not in examples  # без утечки своей компании


def test_n_samples_uses_run_offsets(dev_root):
    llm = FakeLLM()
    _run(dev_root, llm, n_samples=3, n_fewshot=0)
    runs = sorted({r.run for r in llm.requests if r.tag == "mvp.extract"})
    assert runs == [0, 1, 2]


def test_n_samples_runs_do_not_overlap(dev_root):
    """Сэмплы прогона 1 при n=3 — ключи 3..5, а не 1..3 (не пересекаются с прогоном 0)."""
    llm = FakeLLM()
    ctx = RunContext(
        llm=llm,
        config={"n_samples": 3, "n_fewshot": 0},
        fewshot_dirs=[dev_root / "routelane"],
        run=1,
    )
    mvp.predict_company(dev_root / "pantrio", ctx)
    runs = sorted({r.run for r in llm.requests if r.tag == "mvp.extract"})
    assert runs == [3, 4, 5]


def _norm(quote, ctype, value, unit, qualifier=None, period=None, vt=None):
    claim = _claim(quote, ctype, value, unit, qualifier, period, vt=vt)
    return normalize(dict(claim, doc="deck.md"), "2025-12")


def test_parser_qualifier_does_not_erase_llm():
    # Парсер нашёл число без квалификатора — остаётся квалификатор LLM.
    c = _norm("GRR above target: 70% for 2025", "share", 0.7, "share", "more_than", "for 2025")
    assert (c["claimed_value"], c["qualifier"], c["value_source"]) == (0.7, "more_than", "parser")
    # Парсер сам распознаёт 'exceeded'.
    c = _norm("Gross revenue retention exceeded 70% for 2025", "share", 0.7, "share", None)
    assert c["qualifier"] == "more_than"
    c = _norm("Customer base exceeded 120 restaurant groups", "count", 120, None, None)
    assert c["qualifier"] == "more_than"


def test_growth_single_number_unit_mismatch_keeps_llm():
    c = _norm("ARR doubled to $1.1M in 2025", "growth", 2.0, "x", period="in 2025", vt="doubled")
    assert (c["claimed_value"], c["value_source"]) == (2.0, "llm")
    c = _norm("ARR grew 3x in 2025", "growth", 3.0, "x", period="in 2025", vt="3x")
    assert (c["claimed_value"], c["value_source"]) == (3.0, "parser")


def test_hyphenated_yoy_uses_12_month_window():
    c = _norm("ARR grew 2.3x year-over-year", "growth", 2.3, "x", period="year-over-year")
    assert c["yoy"]
    assert resolve_period("arr_growth", "growth", c, None, None, "2025-12") == (
        "2024-12",
        "2025-12",
    )
    c = _norm("Logo churn of 2% over the past 12 months", "share", 0.02, "share",
              period="over the past 12 months")  # fmt: skip
    assert resolve_period("logo_churn", "share", c, None, None, "2025-12") == (
        "2025-01",
        "2025-12",
    )


def test_growth_since_date_window():
    c = _norm("ARR grew 2.1x since December 2024", "growth", 2.1, "x",
              period="since December 2024")  # fmt: skip
    assert resolve_period("arr_growth", "growth", c, "2024-12", "2025-12", "2025-12") == (
        "2024-12",
        "2025-12",
    )
    # Вырожденное окно (база ≥ конца) не возвращается.
    bad = {"explicit_period": True, "text_period_start": "2025-01", "text_period_end": "2024-12"}
    s, e = resolve_period("arr_growth", "growth", bad, None, None, "2025-12")
    assert s < e


def test_flow_single_month_prefers_llm_start():
    claim = {"explicit_period": True, "text_period_start": None, "text_period_end": "2025-12"}
    assert resolve_period("revenue", "level", claim, "2025-12", "2025-12", "2025-12") == (
        "2025-12",
        "2025-12",
    )
    # Без периода в тексте — по-прежнему 12 месяцев.
    none = {"explicit_period": False, "text_period_start": None, "text_period_end": "2025-12"}
    assert resolve_period("revenue", "level", none, "2023-01", "2025-12", "2025-12") == (
        "2025-01",
        "2025-12",
    )


def test_growth_of_non_growable_metric_not_enough_data():
    c = _norm("Revenue grew 1.5x in 2025", "growth", 1.5, "x", period="in 2025", vt="1.5x")
    row = {"metric_id": "revenue", "claim_type": "growth", "period_start": "2024-12",
           "period_end": "2025-12"}  # fmt: skip
    m = apply_mapping(c, row, "2025-12")
    assert m["claim_type"] == "out_of_ontology" and m["metric_id"] is None
    assert m["map_reason"] == "рост метрики не поддерживается библиотекой"


def test_bm25_definition():
    memo = (
        "<!-- page: 1 -->\n# Memo\n\nIntro text.\n\n<!-- page: 3 -->\n## ARR and MRR\n\n"
        "MRR is reported monthly.\n\nARR includes annualized implementation fees.\n"
    )
    hits = find_definition(memo, "arr", "ARR", k=1)
    assert hits == [{"page": 3, "text": "ARR includes annualized implementation fees."}]
