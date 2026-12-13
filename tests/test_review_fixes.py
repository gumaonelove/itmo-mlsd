"""Замечания кросс-ревью ДЗ №1–3, исправленные в ДЗ №4: регрессионные тесты."""

from __future__ import annotations

import json

import pytest

from dd_verifier.data.quality import run_quality_checks
from dd_verifier.metrics import DataRoom, NotEnoughData, compute
from dd_verifier.pipeline.llm import CachedClient, LLMRequest
from dd_verifier.pipeline.preprocess import locate_all
from dd_verifier.service.report import render_report

# --- ДЗ №2: потерянный при выгрузке месяц — «нет данных», а не MRR = 0 ----------------------


def _drop_month(dr: DataRoom, month: str) -> DataRoom:
    inv = dr.invoices.loc[dr.invoices["issue_date"].dt.strftime("%Y-%m") != month]
    return DataRoom(dr.customers, inv, dr.fx_rates)


def test_missing_month_inside_coverage_is_not_enough_data(tiny):
    assert tiny.missing_months == []
    holed = _drop_month(tiny, "2024-03")
    assert holed.coverage == tiny.coverage  # границы покрытия те же: дыра внутри
    assert holed.missing_months == ["2024-03"]
    with pytest.raises(NotEnoughData, match="2024-03"):
        compute(holed, "mrr", "2024-03")
    compute(holed, "mrr", "2024-05")  # соседние месяцы считаются как раньше


def test_quality_check_flags_missing_month(tiny_tables):
    def flagged(tables):
        q = run_quality_checks(tables)
        return int(q.loc[q["check"] == "months_without_invoices", "n_flagged"].iloc[0])

    assert flagged(tiny_tables) == 0
    inv = tiny_tables["invoices"]
    holed = dict(tiny_tables, invoices=inv.loc[inv["issue_date"].dt.strftime("%Y-%m") != "2024-03"])
    assert flagged(holed) == 1


def test_customer_not_found_with_incomplete_directory_is_not_enough_data(tiny):
    from dd_verifier.metrics import evaluate_claim

    claim = {
        "claim_type": "customer_mention",
        "claimed_value": "Nowhere Foods",
        "period_end": "2024-05",
    }
    assert evaluate_claim(tiny, claim).verdict == "CONTRADICTED"  # справочник полон
    inv = tiny.invoices.copy()
    inv.loc[inv.index[0], "customer_id"] = "C999"  # инвойс клиента, которого нет в справочнике
    partial = DataRoom(tiny.customers, inv, tiny.fx_rates)
    chk = evaluate_claim(partial, claim)
    assert chk.verdict == "NOT_ENOUGH_DATA" and "справочник неполный" in chk.reason


# --- ДЗ №2: онтология не привязана к структуре репозитория ------------------------------------


def test_ontology_path_env_override(tmp_path, monkeypatch):
    from dd_verifier.metrics.tolerance import ONTOLOGY_PATH, _ontology_path

    custom = tmp_path / "ontology.yaml"
    monkeypatch.setenv("DD_VERIFIER_ONTOLOGY", str(custom))
    assert _ontology_path() == custom
    monkeypatch.delenv("DD_VERIFIER_ONTOLOGY")
    assert _ontology_path() == ONTOLOGY_PATH and ONTOLOGY_PATH.exists()


# --- ДЗ №3: смена модели бэкенда или параметров генерации инвалидирует кэш ---------------------


class _Backend:
    def __init__(self, temperature=0.0):
        self.temperature = temperature
        self.calls = 0

    @property
    def params(self):
        return {"backend": "fake", "temperature": self.temperature}

    def generate(self, model, req):
        self.calls += 1
        return {"model": model, "t": self.temperature}, {"input_tokens": 1, "output_tokens": 1}


def test_cache_fingerprint_invalidates_on_backend_change(tmp_path):
    req = LLMRequest("t", "sys", "prompt", {"type": "object"})
    b = _Backend()
    c1 = CachedClient("m", backend=b, cache_dir=tmp_path, backend_model="weights-v1")
    assert c1.complete(req) == {"model": "weights-v1", "t": 0.0}
    c1.complete(req)
    assert b.calls == 1  # тот же отпечаток — попадание в кэш

    c2 = CachedClient("m", backend=b, cache_dir=tmp_path, backend_model="weights-v2")
    assert c2.complete(req)["model"] == "weights-v2" and c2.stats.stale == 1
    b_hot = _Backend(temperature=0.7)
    c3 = CachedClient("m", backend=b_hot, cache_dir=tmp_path, backend_model="weights-v2")
    assert c3.complete(req)["t"] == 0.7 and b_hot.calls == 1

    # replay без бэкенда отпечаток не сверяет; строки без отпечатка (до ДЗ №4) принимаются
    assert CachedClient("m", cache_dir=tmp_path).complete(req) is not None
    path = next(tmp_path.glob("*.jsonl"))
    legacy = [json.loads(x) for x in path.read_text().splitlines()]
    for row in legacy:
        row.pop("fingerprint", None)
    path.write_text("\n".join(json.dumps(r) for r in legacy) + "\n")
    b_new = _Backend(temperature=0.3)
    CachedClient("m", backend=b_new, cache_dir=tmp_path, backend_model="x").complete(req)
    assert b_new.calls == 0


# --- ДЗ №3: неоднозначная ссылка на слайд; ДЗ №1: допущение о периоде ---------------------------

DECK = """<!-- slide: 1 -->
# Overview
- ARR of $1.2 million in 2025

<!-- slide: 2 -->
# Traction
- ARR of $1.2 million in 2025
- 120+ customers
"""


def test_locate_all_finds_every_slide():
    assert locate_all("deck.md", DECK, "ARR of $1.2 million in 2025") == [
        {"slide": 1},
        {"slide": 2},
    ]
    assert locate_all("deck.md", DECK, "120+ customers") == [{"slide": 2}]
    text = "Para one says ARR.\n\nPara two says ARR."
    assert locate_all("pr.md", text, "says ARR") == [{"paragraph": 1}, {"paragraph": 2}]


def test_report_shows_assumed_period_and_ambiguous_location():
    rows = [
        {
            "claim_id": "c001",
            "doc": "deck.md",
            "location": {"slide": 1},
            "quote": "120+ customers",
            "verdict": "SUPPORTED",
            "claim_type": "count",
            "explanation": "ok",
            "confidence": 0.8,
            "evidence": {
                "period_assumed": "период в утверждении не указан: взят 2025-12 (P4)",
                "location_ambiguous": [{"slide": 1}, {"slide": 2}],
            },
        }
    ]
    deal = {"deal_id": "d", "company_id": "acme", "status": "done", "stats": {}}
    text = render_report(deal, rows)
    assert "Период не указан в утверждении (1)" in text and "взят 2025-12" in text
    assert "фраза есть также: слайд 2" in text


def test_location_accuracy_metric():
    from dd_verifier.evaluation.metrics import _pred_cols
    from dd_verifier.pipeline.schema import Prediction

    docs = {"deck.md": DECK}
    ok = Prediction("x", "deck.md", {"slide": 2}, "120+ customers", "SUPPORTED")
    wrong = Prediction("x", "deck.md", {"slide": 1}, "120+ customers", "SUPPORTED")
    assert _pred_cols(ok, docs)["location_ok"] is True
    cols = _pred_cols(wrong, docs)
    assert cols["quote_ok"] is True and cols["location_ok"] is False


def test_report_lists_conflicting_values():
    def row(cid, value, doc):
        return {
            "claim_id": cid,
            "doc": doc,
            "location": {"paragraph": 1},
            "quote": f"ARR of ${value}",
            "verdict": "SUPPORTED",
            "claim_type": "level",
            "metric_id": "arr",
            "claimed_value": value,
            "unit": "USD",
            "period_start": None,
            "period_end": "2025-12",
            "evidence": {},
        }

    deal = {"deal_id": "d", "company_id": "acme", "status": "done", "stats": {}}
    text = render_report(deal, [row("c001", 1.2e6, "deck.md"), row("c002", 1.5e6, "pr.md")])
    assert "Разные значения одной метрики за один период (1)" in text
    assert "$1,200,000" in text and "$1,500,000" in text
    same = render_report(deal, [row("c001", 1.2e6, "deck.md"), row("c002", 1.2e6, "pr.md")])
    assert "Разные значения одной метрики за один период (0)" in same
