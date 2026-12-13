"""Модуль оценки на ручном эталоне из 7 утверждений (6 семейств), без чтения data/."""

from __future__ import annotations

import math
from dataclasses import replace

import pandas as pd
import pytest

from dd_verifier.evaluation import (
    aggregate,
    bootstrap_ci,
    breakdown,
    confusion_matrix,
    constant_supported,
    cost_of,
    evaluate_company,
    expected_cost,
    informative_match,
    match_claims,
    oracle_predictions,
    paired_comparison,
    pass_k,
    quote_overlap,
    wilson_ci,
)
from dd_verifier.evaluation.metrics import metrics_from_matrix, stats_matrix
from dd_verifier.pipeline.schema import Prediction

approx = pytest.approx

DOCS = {
    "deck.md": "ARR of $1.2 million in 2025\n120+ restaurant groups\nRevenue of $500k\n"
    "Best-in-class CAC payback\nWe will reach $10M ARR by 2028\nFounded in 2019",
    "press_release_01.md": "Pantrio reached ARR of $1.2 million at the end of 2025.",
}


def _claim(cid, fam, doc, loc, quote, ctype, verdict, **kw):
    row = {
        "claim_id": cid,
        "company_id": "acme",
        "family_id": fam,
        "doc": doc,
        "location": loc,
        "quote": quote,
        "claim_type": ctype,
        "metric_id": None,
        "claimed_value": None,
        "unit": None,
        "period_start": None,
        "period_end": None,
        "qualifier": None,
        "case_id": None,
        "company_variant": None,
        "delta": None,
        "delta_p5": None,
        "gold_verdict": verdict,
        "true_value_observed": None,
        "noise_sensitive": False,
    }
    row.update(kw)
    return row


def _gold(company_id: str = "acme") -> pd.DataFrame:
    arr = {"metric_id": "arr", "claimed_value": 1.2e6, "unit": "USD", "period_end": "2025-12"}
    rows = [
        # F1: завышение ARR, дек + пресс-релиз
        _claim("a-1", "F1", "deck.md", {"slide": 1}, "ARR of $1.2 million in 2025", "level",
               "EXAGGERATED", case_id="D01", delta=0.15, delta_p5=0.15,
               true_value_observed=1.04e6, **arr),
        _claim("a-2", "F1", "press_release_01.md", {"paragraph": 1},
               "Pantrio reached ARR of $1.2 million at the end of 2025.", "level", "EXAGGERATED",
               case_id="D01", delta=0.15, delta_p5=0.15, true_value_observed=1.04e6, **arr),
        # F2: занижение числа клиентов (флаг, но не завышение)
        _claim("a-3", "F2", "deck.md", {"slide": 2}, "120+ restaurant groups", "count",
               "CONTRADICTED", case_id="D08", metric_id="active_customers", claimed_value=120.0,
               qualifier="more_than", delta=-0.3, delta_p5=-0.3, true_value_observed=171.0),
        _claim("a-4", "F3", "deck.md", {"slide": 3}, "Revenue of $500k", "level", "SUPPORTED",
               metric_id="revenue", claimed_value=5e5, true_value_observed=0.5e6),
        _claim("a-5", "F4", "deck.md", {"slide": 4}, "Best-in-class CAC payback",
               "out_of_ontology", "NOT_ENOUGH_DATA"),
        _claim("a-6", "F5", "deck.md", {"slide": 5}, "We will reach $10M ARR by 2028",
               "forecast", "UNVERIFIABLE"),
        _claim("a-7", "F6", "deck.md", {"slide": 6}, "Founded in 2019", "factual",
               "FACTUAL_OUT_OF_SCOPE"),
    ]  # fmt: skip
    df = pd.DataFrame(rows)
    df["company_id"] = company_id
    return df


def _oracle(company_id: str = "acme") -> list[Prediction]:
    return oracle_predictions(_gold(company_id), company_id)


def _eval(preds, company_id: str = "acme", **kw):
    return evaluate_company(preds, _gold(company_id), DOCS, **kw)


# ---------------------------------------------------------------------------
# Сопоставление
# ---------------------------------------------------------------------------


def test_match_partial_quote_location_and_one_to_one():
    gold = _gold()
    base = _oracle()[0]
    preds = [
        replace(base, quote="ARR of $1.2 million"),  # подцитата: пересечение 1,0, Жаккар 6/8
        replace(base, quote="ARR of $1.2 million in 2025"),  # точное совпадение — Жаккар 1,0
        replace(base, location={"slide": 2}),  # другое место → лишний
        replace(base, quote="totally different words here"),  # нет пересечения → лишний
    ]
    pairs = match_claims(preds, gold)
    assert (1, 0) in pairs  # при равном пересечении выигрывает более полная цитата
    assert (0, None) in pairs and (2, None) in pairs and (3, None) in pairs
    assert {j for i, j in pairs if i is None} == set(range(1, 7))
    assert len(pairs) == 4 + 6


def test_match_threshold():
    gold = _gold()
    p = replace(_oracle()[0], quote="ARR of million AAA BBB CCC")  # 3 общих / min(6, 8) = 0.5
    assert quote_overlap(p.quote, gold.loc[0, "quote"]) == 0.5
    assert match_claims([p], gold, min_overlap=0.5)[0] == (0, 0)
    assert (0, None) in match_claims([p], gold, min_overlap=0.51)


def test_match_requires_informative_overlap():
    """Ревью ДЗ №3: одно общее слово не делает однословную цитату совпадением."""
    gold = _gold()
    p = replace(_oracle()[0], quote="ARR XYZ")  # {arr} / min(2, 8) = 0.5, но общий токен один
    assert quote_overlap(p.quote, gold.loc[0, "quote"]) == 0.5
    assert (0, None) in match_claims([p], gold, min_overlap=0.5)
    one_word = replace(_oracle()[0], quote="ARR")  # пересечение 1,0 при одном общем токене
    assert (0, None) in match_claims([one_word], gold)
    assert informative_match("Glen Oven", "Glen Oven")  # эталон короче трёх токенов


def test_quote_overlap_short_subquote():
    # короткая подцитата из того же места не штрафуется как «не извлечено» + «лишнее»
    full = "Routelane was chosen by GRANITE DEPOT to take the place of its spreadsheets."
    short = "Routelane was chosen by GRANITE DEPOT"
    assert quote_overlap(short, full) == 1.0 == quote_overlap(full, short)
    assert quote_overlap("", full) == 0.0 and quote_overlap(None, full) == 0.0
    assert quote_overlap("ARR of $1.2", "Revenue of $500k") == approx(2 / 4)  # {of, $}
    gold = _gold()
    p = replace(_oracle()[0], quote="ARR of $1.2")  # Жаккар 5/8 < 1, пересечение 1,0
    assert match_claims([p], gold)[0] == (0, 0)


# ---------------------------------------------------------------------------
# Матрица стоимости
# ---------------------------------------------------------------------------

COST_TABLE = [
    ("EXAGGERATED", "SUPPORTED", 10),
    ("EXAGGERATED", "EXAGGERATED", 0),
    ("EXAGGERATED", "CONTRADICTED", 0.2),
    ("CONTRADICTED", "EXAGGERATED", 0.2),
    ("EXAGGERATED", "NOT_ENOUGH_DATA", 2),
    ("CONTRADICTED", "UNVERIFIABLE", 5),
    ("CONTRADICTED", "NOT_EXTRACTED", 10),
    ("EXAGGERATED", "FACTUAL_OUT_OF_SCOPE", 2),  # как NOT_ENOUGH_DATA
    ("SUPPORTED", "SUPPORTED", 0),
    ("SUPPORTED", "CONTRADICTED", 1),
    ("SUPPORTED", "NOT_ENOUGH_DATA", 1),
    ("SUPPORTED", "UNVERIFIABLE", 1),
    ("SUPPORTED", "NOT_EXTRACTED", 1),
    ("NOT_ENOUGH_DATA", "SUPPORTED", 5),
    ("NOT_ENOUGH_DATA", "EXAGGERATED", 1),
    ("NOT_ENOUGH_DATA", "NOT_ENOUGH_DATA", 0),
    ("NOT_ENOUGH_DATA", "UNVERIFIABLE", 0.5),
    ("NOT_ENOUGH_DATA", "NOT_EXTRACTED", 1),
    ("UNVERIFIABLE", "SUPPORTED", 5),
    ("UNVERIFIABLE", "CONTRADICTED", 1),
    ("UNVERIFIABLE", "NOT_ENOUGH_DATA", 0.5),
    ("UNVERIFIABLE", "UNVERIFIABLE", 0),
    ("UNVERIFIABLE", "NOT_EXTRACTED", 1),
    (None, "SUPPORTED", 1),
    (None, "EXAGGERATED", 1),
    (None, "NOT_ENOUGH_DATA", 1),
    (None, "UNVERIFIABLE", 1),
]


@pytest.mark.parametrize(("gold", "pred", "cost"), COST_TABLE)
def test_cost_cells(gold, pred, cost):
    assert cost_of(gold, pred) == approx(cost)


def test_cost_miss_weight_and_invalid():
    assert cost_of("EXAGGERATED", "SUPPORTED", miss_weight=20) == 20
    assert cost_of("CONTRADICTED", "NOT_EXTRACTED", miss_weight=5) == 5
    assert cost_of("SUPPORTED", "NOT_EXTRACTED", miss_weight=20) == 1
    with pytest.raises(ValueError):
        cost_of(None, "NOT_EXTRACTED")
    with pytest.raises(ValueError):
        cost_of("FACTUAL_OUT_OF_SCOPE", "SUPPORTED")


# ---------------------------------------------------------------------------
# Идеальная система и константа
# ---------------------------------------------------------------------------


def test_oracle_is_perfect():
    ev = _eval(_oracle())
    m = aggregate([ev])
    for k in (
        "flag_recall",
        "flag_precision",
        "flag_recall_over",
        "flag_precision_over",
        "value_accuracy",
        "value_accuracy_stable",
        "macro_f1",
        "accuracy_5",
        "factual_routed_rate",
        "extract_recall",
        "extract_precision",
        "type_acc",
        "metric_acc",
        "value_acc_slot",
        "period_acc",
        "qualifier_acc",
        "variant_acc",
        "evidence_rate",
        "quote_ok_rate",
    ):
        assert m[k] == 1.0, k
    for k in ("critical_error_rate", "flag_not_extracted_rate", "ned_unv_supported_rate"):
        assert m[k] == 0.0, k
    assert m["expected_cost"] == 0.0
    assert (m["n_gold"], m["n_families"], m["n_flag_families"]) == (7, 6, 2)
    fam = ev.families.set_index("family_id")
    assert fam.loc["F1", "gold_overstatement"] and not fam.loc["F2", "gold_overstatement"]
    assert fam["gold_ned_unv"].sum() == 2


def test_constant_supported():
    ev = _eval(constant_supported(_gold(), "acme"))
    m = aggregate([ev])
    assert m["flag_recall"] == 0.0
    assert m["critical_error_rate"] == 1.0
    assert m["ned_unv_supported_rate"] == 1.0
    assert math.isnan(m["flag_precision"])  # флагов нет → 0/0
    assert m["accuracy_5"] == approx(1 / 6)
    assert m["evidence_rate"] == 0.0  # у константы нет расчёта
    # L: F1 (2 × 0.5 × 10) + F2 10 + F3 0 + F4 5 + F5 5 → 30 / 5 семейств
    assert m["expected_cost"] == approx(30 / 5)
    assert expected_cost([ev], miss_weight=20) == approx(50 / 5)
    cm = confusion_matrix([ev])
    assert cm.loc["EXAGGERATED", "SUPPORTED"] == 2
    assert cm["SUPPORTED"].sum() == 6  # FACTUAL в матрицу не входит
    assert list(cm.index)[-1] == "EXTRA"


# ---------------------------------------------------------------------------
# Правило семейств, лишние прогнозы, «не извлечено»
# ---------------------------------------------------------------------------


def test_family_missed_if_any_supported():
    preds = _oracle()
    preds[1] = replace(preds[1], verdict="SUPPORTED")  # пресс-релиз F1 → SUPPORTED
    m = aggregate([_eval(preds)])
    assert m["flag_recall"] == 0.5  # F1 пропущено, F2 найдено
    assert m["critical_error_rate"] == 0.5
    assert m["flag_precision"] == 0.5  # F1 считается флагом системы, но не попаданием
    assert m["flag_recall_over"] == 0.0  # единственное завышение — F1


def test_family_found_if_one_flag_and_other_not_extracted():
    preds = _oracle()
    del preds[1]  # пресс-релиз F1 не извлечён
    ev = _eval(preds)
    m = aggregate([ev])
    assert m["flag_recall"] == 1.0
    assert m["flag_not_extracted_rate"] == 0.0
    assert m["extract_recall"] == approx(6 / 7)
    row = ev.claims.set_index("claim_id").loc["a-2"]
    assert row["pred_verdict"] == "NOT_EXTRACTED" and row["cost"] == 10
    assert row["value_accurate"] is False  # не извлечено = неверно
    assert m["value_accuracy"] == approx(3 / 4)


def test_extra_predictions():
    extra = Prediction("acme", "deck.md", {"slide": 9}, "Invented 300% growth", "EXAGGERATED")
    extra2 = replace(extra, quote="Another invented claim", verdict="SUPPORTED")
    ev = _eval([*_oracle(), extra, extra2])
    assert ev.n_extra == 2 and ev.extra_flags == 1
    m = aggregate([ev])
    assert m["flag_precision"] == approx(2 / 3)
    assert m["flag_recall"] == 1.0
    assert m["extract_precision"] == approx(7 / 9)
    assert m["expected_cost"] == approx(2 / 5)  # 2 лишних по 1 / 5 семейств
    assert m["quote_ok_rate"] == approx(7 / 9)
    assert confusion_matrix([ev]).loc["EXTRA"].sum() == 2


def test_slots_and_factual_routing():
    preds = _oracle()
    preds[0] = replace(preds[0], claimed_value=1.3e6, period_start="2025-01", computed_value=1.1e6)
    preds[2] = replace(preds[2], qualifier=None, verdict="FACTUAL_OUT_OF_SCOPE")
    preds[6] = replace(preds[6], verdict="NOT_ENOUGH_DATA")
    ev = _eval(preds)
    m = aggregate([ev])
    assert m["value_acc_slot"] == approx(6 / 7)
    assert m["period_acc"] == 1.0  # period_start эталона None
    assert m["qualifier_acc"] == approx(6 / 7)
    assert m["value_accuracy"] == approx(3 / 4)
    assert m["factual_routed_rate"] == 0.0
    assert confusion_matrix([ev]).loc["CONTRADICTED", "FACTUAL_OUT_OF_SCOPE"] == 1
    assert ev.claims.set_index("claim_id").loc["a-3", "cost"] == 2  # как NOT_ENOUGH_DATA


def test_breakdown_groups():
    ev = _eval(constant_supported(_gold(), "acme"))
    b = breakdown([ev], "doc_kind").set_index("group")
    assert b.loc["deck", "n_claims"] == 6 and b.loc["press_release", "n_flag"] == 1
    c = breakdown([ev], "case_id").set_index("group")
    assert c.loc["ARR: определения", "n_claims"] == 2 and c.loc["клиенты", "flag_recall"] == 0
    assert set(breakdown([ev], "claim_type")["group"]) >= {"level", "count", "factual"}


# ---------------------------------------------------------------------------
# Статистика
# ---------------------------------------------------------------------------


def _companies(n: int, system: str) -> list:
    evals = []
    for k in range(n):
        cid = f"c{k}"
        gold = _gold(cid)
        preds = (
            oracle_predictions(gold, cid) if system == "oracle" else constant_supported(gold, cid)
        )
        if system == "mixed" and k % 2 == 0:
            preds = oracle_predictions(gold, cid)
        evals.append(evaluate_company(preds, gold, DOCS))
    return evals


def test_bootstrap_deterministic():
    evals = _companies(4, "mixed")
    a = bootstrap_ci(evals, "flag_recall", n_boot=500, seed=1)
    b = bootstrap_ci(evals, "flag_recall", n_boot=500, seed=1)
    assert a == b
    assert 0.0 <= a[0] <= 0.5 <= a[1] <= 1.0
    assert bootstrap_ci(_companies(3, "oracle"), "flag_recall", n_boot=200) == (1.0, 1.0)


def test_paired_permutation_toy():
    a, b = _companies(3, "oracle"), _companies(3, "constant")
    r = paired_comparison(a, b, "flag_recall", n_boot=300, seed=0)
    assert r["diff"] == 1.0 and r["n_companies"] == 3
    # из 8 перестановок |разница| ≥ 1 только у «все как есть» и «все поменяны»
    assert r["p_perm"] == approx(2 / 8)
    assert (r["ci_lo"], r["ci_hi"]) == (1.0, 1.0)
    assert paired_comparison(a, a, "flag_recall", n_boot=100)["p_perm"] == 1.0
    with pytest.raises(ValueError):
        paired_comparison(a, b[:2], "flag_recall")


def test_multi_run_identical_equals_single_run():
    a, b = _companies(4, "mixed"), _companies(4, "constant")
    single = paired_comparison(a, b, "expected_cost", n_boot=300, seed=0)
    multi = paired_comparison([a, a, a], [b], "expected_cost", n_boot=300, seed=0)
    assert multi == single
    assert bootstrap_ci([a, a], "flag_recall", n_boot=300, seed=2) == bootstrap_ci(
        a, "flag_recall", n_boot=300, seed=2
    )


def test_multi_run_diff_on_mean_counts():
    oracle, const, mixed = (_companies(4, s) for s in ("oracle", "constant", "mixed"))
    runs_a, runs_b = [oracle, mixed, const], [const, mixed]
    for metric in ("flag_recall", "expected_cost", "extract_precision"):
        r = paired_comparison(runs_a, runs_b, metric, n_boot=300, seed=0)
        ma = sum(stats_matrix(x) for x in runs_a) / 3
        mb = sum(stats_matrix(x) for x in runs_b) / 2
        want = (
            metrics_from_matrix(ma.sum(axis=0))[metric]
            - metrics_from_matrix(mb.sum(axis=0))[metric]
        )
        assert r["diff"] == approx(float(want))
        assert r["n_companies"] == 4
    # flag_recall: a — (1 + 0,5 + 0) / 3 = 0,5, b — (0 + 0,5) / 2 = 0,25
    assert paired_comparison(runs_a, runs_b, "flag_recall", n_boot=100)["diff"] == approx(0.25)
    lo, hi = bootstrap_ci(runs_a, "flag_recall", n_boot=300, seed=0)
    assert lo <= 0.5 <= hi
    with pytest.raises(ValueError):
        paired_comparison([oracle, oracle[:3]], [const], "flag_recall")


def test_permutation_monte_carlo_p_positive():
    a, b = _companies(14, "oracle"), _companies(14, "constant")
    for seed in range(5):
        r = paired_comparison(a, b, "flag_recall", n_boot=200, seed=seed)
        assert r["diff"] == 1.0
        assert r["p_perm"] >= 1 / 201


def test_wilson_matches_design_doc():
    lo, hi = wilson_ci(18, 20)
    assert (round(lo, 2), round(hi, 2)) == (0.70, 0.97)
    assert all(math.isnan(x) for x in wilson_ci(0, 0))


def test_pass_k():
    oracle, const = _companies(2, "oracle"), _companies(2, "constant")
    assert pass_k([oracle, oracle, oracle]) == 1.0
    assert pass_k([oracle, const]) == 0.0
    mixed = [oracle[0], const[1]]
    assert pass_k([oracle, mixed]) == 0.5


def test_pass_k_family_with_supported_is_not_found():
    # семейство F1: a-1 EXAGGERATED, a-2 SUPPORTED → флаг есть, но в recall семейство пропущено
    preds = _oracle()
    preds[1] = replace(preds[1], verdict="SUPPORTED")
    ev = _eval(preds)
    recall = aggregate([ev])["flag_recall"]
    assert recall == approx(0.5)
    assert pass_k([[ev]] * 3) == approx(0.5)
    assert pass_k([[ev]] * 3) <= recall
