"""Метрики оценки систем (Этап 2 → «Метрики и функция потерь» дизайн-документа).

Схема: прогнозы компании сопоставляются с эталоном (`match_claims`), по каждой паре считаются
вердикт, стоимость и слоты (`evaluate_company`). Метрики набора компаний — отношения сумм
по компаниям: каждая компания сводится к вектору счётчиков (`company_stats`), а метрики
считаются из суммы векторов (`metrics_from_stats`). Тот же путь используют бутстреп и
перестановочный тест (stats.py), поэтому там метрики векторизованы по повторам.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
import pandas as pd

from dd_verifier.evaluation.matching import location_text, match_claims
from dd_verifier.metrics import load_ontology, normalize_name
from dd_verifier.pipeline.schema import FLAG_VERDICTS, NUMERIC_TYPES, Prediction

SUPPORTED = "SUPPORTED"
NED = "NOT_ENOUGH_DATA"
UNV = "UNVERIFIABLE"
FACTUAL = "FACTUAL_OUT_OF_SCOPE"
NOT_EXTRACTED = "NOT_EXTRACTED"
FLAGS = frozenset(FLAG_VERDICTS)
FIVE = (SUPPORTED, "EXAGGERATED", "CONTRADICTED", NED, UNV)

# Группы каталога случаев (раздел «Анализ и интерпретация»).
CASE_GROUPS = {
    **dict.fromkeys(("D01", "D02", "D05"), "ARR: определения"),
    **dict.fromkeys(("D03", "D08", "D10"), "клиенты"),
    **dict.fromkeys(("D06", "D07", "D09"), "удержание и отток"),
    **dict.fromkeys(("D04", "D11"), "база и направление"),
    **dict.fromkeys(("H01", "H02", "H03", "H04"), "hard negatives"),
}


def _nn(v: Any) -> Any:
    """NaN/NA → None (эталон из pandas)."""
    if v is None:
        return None
    try:
        return None if pd.isna(v) else v
    except (TypeError, ValueError):
        return v


# ---------------------------------------------------------------------------
# Матрица стоимости
# ---------------------------------------------------------------------------


def cost_of(gold_verdict: str | None, pred_verdict: str, miss_weight: float = 10.0) -> float:
    """Стоимость ошибки по матрице дизайн-документа.

    gold_verdict=None — лишнее утверждение (стоит 1 при любом вердикте). Прогноз
    FACTUAL_OUT_OF_SCOPE стоит как NOT_ENOUGH_DATA (утверждение ушло аналитику).
    Эталон FACTUAL_OUT_OF_SCOPE в L не входит → ValueError.
    """
    pred = NED if pred_verdict == FACTUAL else pred_verdict
    if pred not in (*FIVE, NOT_EXTRACTED):
        raise ValueError(f"неизвестный вердикт прогноза {pred_verdict!r}")
    if gold_verdict is None:
        if pred == NOT_EXTRACTED:
            raise ValueError("лишнее утверждение не может быть «не извлечено»")
        return 1.0
    if gold_verdict in FLAGS:
        if pred in (SUPPORTED, NOT_EXTRACTED):
            return float(miss_weight)
        if pred in FLAGS:
            return 0.0 if pred == gold_verdict else 0.2
        return 2.0 if pred == NED else 5.0
    if gold_verdict == SUPPORTED:
        return 0.0 if pred == SUPPORTED else 1.0
    if gold_verdict in (NED, UNV):
        if pred == gold_verdict:
            return 0.0
        if pred == SUPPORTED:
            return 5.0
        if pred in (NED, UNV):
            return 0.5
        return 1.0  # флаг или не извлечено
    raise ValueError(f"эталон {gold_verdict!r} не входит в L")


# ---------------------------------------------------------------------------
# Сравнение слотов
# ---------------------------------------------------------------------------


def _to_float(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _value_eq(a: Any, b: Any) -> bool:
    a, b = _nn(a), _nn(b)
    if a is None or b is None:
        return a is None and b is None
    fa, fb = _to_float(a), _to_float(b)
    if fa is not None and fb is not None:
        return abs(fa - fb) <= max(1e-6 * max(1.0, abs(fb)), 1e-9)
    if fa is None and fb is None:
        return normalize_name(str(a)) == normalize_name(str(b))
    return False


def _period_ok(ps: Any, pe: Any, gs: Any, ge: Any) -> bool:
    ps, pe, gs, ge = (_nn(x) for x in (ps, pe, gs, ge))
    if pe != ge:
        return False
    return ps is None or gs is None or ps == gs


def _qualifier(q: Any) -> Any:
    q = _nn(q)
    return None if q in ("exact", "") else q


def _variant(v: Any) -> Any:
    v = _nn(v)
    return None if v in ("standard", "") else v


def value_within(computed: Any, observed: Any, claim_type: Any) -> bool:
    """Точность значения: ≤ 0,5% отн. (для share — ≤ 0,1 п.п., т.е. 0.001 в долях)."""
    c, o = _to_float(_nn(computed)), _to_float(_nn(observed))
    if c is None or o is None or math.isnan(c):
        return False
    if claim_type == "share":
        return abs(c - o) <= 0.001 + 1e-12
    return abs(c - o) <= max(0.005 * abs(o), 1e-9)


def has_evidence(p: Prediction) -> bool:
    """Цитата и (calc для SUPPORTED/флагов числовых типов; reason для остального)."""
    if not (p.quote or "").strip():
        return False
    ev = p.evidence or {}
    calc, reason = bool(ev.get("calc")), bool(ev.get("reason"))
    if p.verdict in (SUPPORTED, *FLAGS):
        if p.claim_type in NUMERIC_TYPES:
            return calc
        if p.claim_type == "customer_mention":
            return reason
        return calc or reason
    return reason


@cache
def _directions() -> dict[str, str]:
    return {m["id"]: m.get("direction", "up") for m in load_ontology()["metrics"]}


def is_overstatement(row: pd.Series | dict) -> bool:
    """Отклонение в пользу компании (по delta_p5, иначе delta, и направлению метрики)."""
    if row.get("claim_type") == "customer_mention":
        return True
    d = _nn(row.get("delta_p5"))
    if d is None:
        d = _nn(row.get("delta"))
    if d is None:
        return False
    direction = _directions().get(_nn(row.get("metric_id")), "up")
    return d > 0 if direction == "up" else d < 0


# ---------------------------------------------------------------------------
# Оценка одной компании
# ---------------------------------------------------------------------------


@dataclass
class CompanyEval:
    """Результат сопоставления прогнозов компании с эталоном."""

    company_id: str
    claims: pd.DataFrame
    families: pd.DataFrame
    extra_flags: int
    n_extra: int


def _pred_cols(p: Prediction, documents: dict[str, str] | None) -> dict[str, Any]:
    quote_ok = None if documents is None else bool(p.quote) and p.quote in documents.get(p.doc, "")
    # Ревью ДЗ №3: цитата есть в документе, но на том ли слайде (странице, абзаце) она стоит.
    location_ok = None
    if quote_ok:
        place = location_text(documents.get(p.doc, ""), p.location)
        location_ok = place is not None and p.quote in place
    return {
        "pred_verdict": p.verdict,
        "pred_claim_type": p.claim_type,
        "computed_value": _nn(p.computed_value),
        "has_evidence": has_evidence(p),
        "quote_ok": quote_ok,
        "location_ok": location_ok,
    }


def evaluate_company(
    preds: list[Prediction],
    gold: pd.DataFrame,
    documents: dict[str, str] | None = None,
    miss_weight: float = 10.0,
) -> CompanyEval:
    """Сопоставить прогнозы с эталоном одной компании и посчитать построчные поля."""
    gold = gold.reset_index(drop=True)
    company_id = (
        str(gold["company_id"].iloc[0]) if len(gold) else (preds[0].company_id if preds else "")
    )
    pairs = match_claims(preds, gold)
    pred_of_gold = {j: i for i, j in pairs if i is not None and j is not None}
    fam_size = gold["family_id"].value_counts() if len(gold) else pd.Series(dtype=int)

    rows = []
    for j, g in gold.iterrows():
        gv = g["gold_verdict"]
        i = pred_of_gold.get(j)
        p = preds[i] if i is not None else None
        observed = _nn(g.get("true_value_observed"))
        row = {
            "claim_id": g["claim_id"],
            "family_id": g["family_id"],
            "doc": g["doc"],
            "claim_type": g["claim_type"],
            "case_id": _nn(g.get("case_id")),
            "metric_id": _nn(g.get("metric_id")),
            "gold_verdict": gv,
            "pred_verdict": NOT_EXTRACTED,
            "pred_index": i,
            "matched": p is not None,
            "is_extra": False,
            "weight": 1.0 / fam_size[g["family_id"]],
            "cost": math.nan if gv == FACTUAL else cost_of(gv, NOT_EXTRACTED, miss_weight),
            "true_value_observed": observed,
            "noise_sensitive": bool(_nn(g.get("noise_sensitive")) or False),
            "value_accurate": None if observed is None else False,
            "overstatement": gv in FLAGS and is_overstatement(g),
            **dict.fromkeys(
                (
                    "pred_claim_type",
                    "computed_value",
                    "has_evidence",
                    "quote_ok",
                    "type_ok",
                    "metric_ok",
                    "value_ok_slot",
                    "period_ok",
                    "qualifier_ok",
                    "variant_ok",
                )
            ),
        }
        if p is not None:
            row.update(_pred_cols(p, documents))
            if gv != FACTUAL:
                row["cost"] = cost_of(gv, p.verdict, miss_weight)
            row.update(
                type_ok=p.claim_type == _nn(g["claim_type"]),
                metric_ok=_nn(p.metric_id) == _nn(g.get("metric_id")),
                value_ok_slot=_value_eq(p.claimed_value, g.get("claimed_value")),
                period_ok=_period_ok(
                    p.period_start, p.period_end, g.get("period_start"), g.get("period_end")
                ),
                qualifier_ok=_qualifier(p.qualifier) == _qualifier(g.get("qualifier")),
                variant_ok=_variant(p.company_variant) == _variant(g.get("company_variant")),
            )
            if observed is not None:
                row["value_accurate"] = value_within(p.computed_value, observed, g["claim_type"])
        rows.append(row)

    extras = [i for i, j in pairs if j is None and i is not None]
    for i in extras:
        p = preds[i]
        rows.append(
            {
                "claim_id": None,
                "family_id": None,
                "doc": p.doc,
                "claim_type": p.claim_type,
                "case_id": None,
                "metric_id": p.metric_id,
                "gold_verdict": None,
                "pred_index": i,
                "matched": False,
                "is_extra": True,
                "weight": 1.0,
                "cost": cost_of(None, p.verdict, miss_weight),
                "noise_sensitive": False,
                "overstatement": False,
                **_pred_cols(p, documents),
            }
        )
    claims = pd.DataFrame(rows)

    fam_rows = []
    if len(gold):
        gc = claims.loc[~claims["is_extra"]]
        for fid, f in gc.groupby("family_id", sort=True):
            gv, pv = f["gold_verdict"], f["pred_verdict"]
            gold_flag = bool(gv.isin(FLAGS).any())
            fam_rows.append(
                {
                    "family_id": fid,
                    "size": len(f),
                    "gold_flag": gold_flag,
                    "gold_overstatement": gold_flag and bool(f["overstatement"].any()),
                    "gold_ned_unv": bool(gv.isin((NED, UNV)).any()),
                    "gold_factual": bool((gv == FACTUAL).all()),
                    "pred_flag": bool(pv.isin(FLAGS).any()),
                    "pred_supported": bool((pv == SUPPORTED).any()),
                    "extracted": bool(f["matched"].any()),
                }
            )
    families = pd.DataFrame(
        fam_rows,
        columns=[
            "family_id",
            "size",
            "gold_flag",
            "gold_overstatement",
            "gold_ned_unv",
            "gold_factual",
            "pred_flag",
            "pred_supported",
            "extracted",
        ],
    )
    extra_flags = sum(preds[i].verdict in FLAGS for i in extras)
    return CompanyEval(company_id, claims, families, int(extra_flags), len(extras))


# ---------------------------------------------------------------------------
# Счётчики компании → метрики
# ---------------------------------------------------------------------------


def _true(s: pd.Series) -> pd.Series:
    return s.map(lambda x: x is True or (isinstance(x, (bool, np.bool_)) and bool(x)))


def company_stats(ev: CompanyEval) -> dict[str, float]:
    """Счётчики компании; метрики набора — функции от суммы этих векторов."""
    c = ev.claims
    if len(c) == 0:
        c = pd.DataFrame(columns=["is_extra", "gold_verdict", "pred_verdict", "matched"])
    g = c.loc[~c["is_extra"].astype(bool)]
    five = g.loc[g["gold_verdict"].isin(FIVE)]
    m = g.loc[g["matched"].astype(bool)]
    predicted = c.loc[c["matched"].astype(bool) | c["is_extra"].astype(bool)]
    fam = ev.families
    s: dict[str, float] = {
        "n_companies": 1,
        "n_gold": len(g),
        "n_pred": len(predicted),
        "n_matched": len(m),
        "n_extra": ev.n_extra,
        "extra_flags": ev.extra_flags,
        # стоимость
        "cost_num": float((c["weight"] * c["cost"]).fillna(0).sum()) if len(c) else 0.0,
        "cost_den": float(five["weight"].sum()) if len(five) else 0.0,
        # 5 классов
        "n5": len(five),
        "n_factual": int((g["gold_verdict"] == FACTUAL).sum()),
        "n_factual_routed": int(
            ((g["gold_verdict"] == FACTUAL) & (g["pred_verdict"] == FACTUAL)).sum()
        ),
    }
    for cls in FIVE:
        s[f"tp_{cls}"] = int(((five["gold_verdict"] == cls) & (five["pred_verdict"] == cls)).sum())
        s[f"gold_{cls}"] = int((five["gold_verdict"] == cls).sum())
        s[f"pred_{cls}"] = int((five["pred_verdict"] == cls).sum())
    # значения
    if len(g):
        v = g.loc[g["true_value_observed"].notna()]
        vs = v.loc[~v["noise_sensitive"].astype(bool)]
        s.update(
            n_value=len(v),
            n_value_ok=int(_true(v["value_accurate"]).sum()),
            n_value_stable=len(vs),
            n_value_ok_stable=int(_true(vs["value_accurate"]).sum()),
        )
    else:
        s.update(n_value=0, n_value_ok=0, n_value_stable=0, n_value_ok_stable=0)
    # слоты на сопоставленных
    for col in ("type_ok", "metric_ok", "value_ok_slot", "period_ok", "qualifier_ok", "variant_ok"):
        s[col] = int(_true(m[col]).sum()) if len(m) else 0
    # доказательства и цитаты по всем прогнозам
    s["n_evidence"] = int(_true(predicted["has_evidence"]).sum()) if len(predicted) else 0
    if len(predicted):
        q = predicted["quote_ok"]
        checked = q.map(lambda x: x is not None and not (isinstance(x, float) and math.isnan(x)))
        s["n_quote_checked"] = int(checked.sum())
        s["n_quote_ok"] = int(_true(q).sum())
        loc_ok = predicted["location_ok"] if "location_ok" in predicted else pd.Series(dtype=object)
        s["n_location_ok"] = int(_true(loc_ok).sum())
    else:
        s["n_quote_checked"] = s["n_quote_ok"] = s["n_location_ok"] = 0
    # семейства
    if len(fam):
        flag, over = fam["gold_flag"], fam["gold_overstatement"]
        found = flag & fam["pred_flag"] & ~fam["pred_supported"]
        under_flag = flag & ~over
        s.update(
            n_families=len(fam),
            n_flag_families=int(flag.sum()),
            n_flag_found=int(found.sum()),
            n_pred_flag_families=int(fam["pred_flag"].sum()),
            n_flag_supported=int((flag & fam["pred_supported"]).sum()),
            n_flag_not_extracted=int((flag & ~fam["extracted"]).sum()),
            n_over_families=int(over.sum()),
            n_over_found=int((found & over).sum()),
            n_pred_flag_over=int((fam["pred_flag"] & ~under_flag).sum()),
            n_ned_unv_families=int(fam["gold_ned_unv"].sum()),
            n_ned_unv_supported=int((fam["gold_ned_unv"] & fam["pred_supported"]).sum()),
        )
    else:
        for k in (
            "n_families",
            "n_flag_families",
            "n_flag_found",
            "n_pred_flag_families",
            "n_flag_supported",
            "n_flag_not_extracted",
            "n_over_families",
            "n_over_found",
            "n_pred_flag_over",
            "n_ned_unv_families",
            "n_ned_unv_supported",
        ):
            s[k] = 0
    return {k: float(v) for k, v in s.items()}


STAT_KEYS = tuple(
    company_stats(
        CompanyEval("", pd.DataFrame(columns=["is_extra", "matched"]), pd.DataFrame(), 0, 0)
    ).keys()
)


def _div(a: Any, b: Any) -> np.ndarray:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)


def metrics_from_stats(s: dict[str, Any]) -> dict[str, np.ndarray]:
    """Метрики из суммы счётчиков (скаляры или массивы по повторам бутстрепа)."""
    tp = [np.asarray(s[f"tp_{c}"], dtype=float) for c in FIVE]
    gold = [np.asarray(s[f"gold_{c}"], dtype=float) for c in FIVE]
    pred = [np.asarray(s[f"pred_{c}"], dtype=float) for c in FIVE]
    present = [(gc + pc) > 0 for gc, pc in zip(gold, pred, strict=True)]
    f1 = [
        np.where(pr, _div(2 * t, gc + pc), 0.0)
        for t, gc, pc, pr in zip(tp, gold, pred, present, strict=True)
    ]
    n_tp = sum(tp)
    out = {
        "flag_recall": _div(s["n_flag_found"], s["n_flag_families"]),
        "flag_precision": _div(s["n_flag_found"], s["n_pred_flag_families"] + s["extra_flags"]),
        "flag_recall_over": _div(s["n_over_found"], s["n_over_families"]),
        "flag_precision_over": _div(s["n_over_found"], s["n_pred_flag_over"] + s["extra_flags"]),
        "critical_error_rate": _div(s["n_flag_supported"], s["n_flag_families"]),
        "flag_not_extracted_rate": _div(s["n_flag_not_extracted"], s["n_flag_families"]),
        "ned_unv_supported_rate": _div(s["n_ned_unv_supported"], s["n_ned_unv_families"]),
        "value_accuracy": _div(s["n_value_ok"], s["n_value"]),
        "value_accuracy_stable": _div(s["n_value_ok_stable"], s["n_value_stable"]),
        "expected_cost": _div(s["cost_num"], s["cost_den"]),
        "macro_f1": _div(sum(f1), sum(p.astype(float) for p in present)),
        "accuracy_5": _div(n_tp, s["n5"]),
        "factual_routed_rate": _div(s["n_factual_routed"], s["n_factual"]),
        "extract_recall": _div(s["n_matched"], s["n_gold"]),
        "extract_precision": _div(s["n_matched"], s["n_pred"]),
        "type_acc": _div(s["type_ok"], s["n_matched"]),
        "metric_acc": _div(s["metric_ok"], s["n_matched"]),
        "value_acc_slot": _div(s["value_ok_slot"], s["n_matched"]),
        "period_acc": _div(s["period_ok"], s["n_matched"]),
        "qualifier_acc": _div(s["qualifier_ok"], s["n_matched"]),
        "variant_acc": _div(s["variant_ok"], s["n_matched"]),
        "evidence_rate": _div(s["n_evidence"], s["n_pred"]),
        "quote_ok_rate": _div(s["n_quote_ok"], s["n_quote_checked"]),
        # доля цитат, найденных именно на указанном слайде / странице / абзаце (критерий 3.3)
        "location_ok_rate": _div(s["n_location_ok"], s["n_quote_ok"]),
    }
    for k in (
        "n_gold",
        "n_pred",
        "n_families",
        "n_flag_families",
        "n_flag_found",
        "n_extra",
        "n_companies",
    ):
        out[k] = np.asarray(s[k], dtype=float)
    return out


def stats_matrix(evals: list[CompanyEval]) -> np.ndarray:
    """Матрица счётчиков: строка — компания, столбец — STAT_KEYS."""
    return np.array([[company_stats(e)[k] for k in STAT_KEYS] for e in evals], dtype=float)


def metrics_from_matrix(sums: np.ndarray) -> dict[str, np.ndarray]:
    """Метрики из сумм счётчиков: sums формы (len(STAT_KEYS),) или (n, len(STAT_KEYS))."""
    return metrics_from_stats({k: sums[..., j] for j, k in enumerate(STAT_KEYS)})


def aggregate(evals: list[CompanyEval]) -> dict[str, float]:
    """Метрики набора компаний как отношения сумм (деление на ноль → nan)."""
    sums = np.zeros(len(STAT_KEYS)) if not evals else stats_matrix(evals).sum(axis=0)
    return {k: float(v) for k, v in metrics_from_matrix(sums).items()}


# ---------------------------------------------------------------------------
# Сводки
# ---------------------------------------------------------------------------


def confusion_matrix(evals: list[CompanyEval]) -> pd.DataFrame:
    """Матрица ошибок по утверждениям: 5 классов эталона + EXTRA × 5 + FACTUAL + NOT_EXTRACTED."""
    rows, cols = [*FIVE, "EXTRA"], [*FIVE, FACTUAL, NOT_EXTRACTED]
    cm = pd.DataFrame(0, index=pd.Index(rows, name="gold"), columns=pd.Index(cols, name="pred"))
    for e in evals:
        for gv, pv, extra in zip(
            e.claims["gold_verdict"], e.claims["pred_verdict"], e.claims["is_extra"], strict=True
        ):
            r = "EXTRA" if extra else gv
            if r in cm.index and pv in cm.columns:
                cm.loc[r, pv] += 1
    return cm


def expected_cost(evals: list[CompanyEval], miss_weight: float = 10.0) -> float:
    """L с другим весом пропуска флага: стоимость пересчитывается из вердиктов claims."""
    num = den = 0.0
    for e in evals:
        for gv, pv, w, extra in zip(
            e.claims["gold_verdict"],
            e.claims["pred_verdict"],
            e.claims["weight"],
            e.claims["is_extra"],
            strict=True,
        ):
            if extra:
                num += cost_of(None, pv, miss_weight)
            elif gv in FIVE:
                num += w * cost_of(gv, pv, miss_weight)
                den += w
    return num / den if den > 0 else math.nan


def _doc_kind(doc: Any) -> str:
    doc = str(doc or "")
    if doc.startswith("deck"):
        return "deck"
    if doc.startswith("press_release"):
        return "press_release"
    return "other"


def _case_group(case: Any) -> str:
    case = _nn(case)
    if case is None:
        return "без случая"
    return CASE_GROUPS.get(case, f"прочие ({str(case)[0]}*)")


def breakdown(evals: list[CompanyEval], by: str) -> pd.DataFrame:
    """Recall флагов и доля верных вердиктов по группам (по утверждениям эталона).

    by: 'case_id' — группы каталога (ARR, клиенты, удержание, база, hard negatives),
    'case' — сами case_id, 'claim_type', 'doc_kind' (дек / пресс-релиз).
    """
    frames = [e.claims.loc[~e.claims["is_extra"].astype(bool)] for e in evals if len(e.claims)]
    if not frames:
        return pd.DataFrame()
    c = pd.concat(frames, ignore_index=True)
    if by == "case_id":
        key = c["case_id"].map(_case_group)
    elif by == "case":
        key = c["case_id"].map(lambda x: _nn(x) or "без случая")
    elif by == "claim_type":
        key = c["claim_type"].map(lambda x: _nn(x) or "—")
    elif by == "doc_kind":
        key = c["doc"].map(_doc_kind)
    else:
        raise ValueError(f"неизвестная группировка {by!r}")
    c = c.assign(
        group=key,
        is_flag=c["gold_verdict"].isin(FLAGS),
        flag_found=c["gold_verdict"].isin(FLAGS) & c["pred_verdict"].isin(FLAGS),
        correct=c["gold_verdict"] == c["pred_verdict"],
    )
    out = c.groupby("group").agg(
        n_claims=("claim_id", "size"),
        n_extracted=("matched", "sum"),
        n_flag=("is_flag", "sum"),
        n_flag_found=("flag_found", "sum"),
        n_correct=("correct", "sum"),
    )
    out["flag_recall"] = _div(out["n_flag_found"], out["n_flag"])
    out["verdict_acc"] = _div(out["n_correct"], out["n_claims"])
    out["extract_recall"] = _div(out["n_extracted"], out["n_claims"])
    return out.reset_index()


# ---------------------------------------------------------------------------
# Эталонные «системы» для самопроверки и бейзлайн-константа
# ---------------------------------------------------------------------------


def _from_gold(g: pd.Series, company_id: str, verdict: str, system: str) -> Prediction:
    return Prediction(
        company_id=company_id,
        doc=g["doc"],
        location=dict(g["location"]),
        quote=g["quote"],
        verdict=verdict,
        claim_type=_nn(g.get("claim_type")),
        metric_id=_nn(g.get("metric_id")),
        claimed_value=_nn(g.get("claimed_value")),
        unit=_nn(g.get("unit")),
        period_start=_nn(g.get("period_start")),
        period_end=_nn(g.get("period_end")),
        qualifier=_nn(g.get("qualifier")),
        company_variant=_nn(g.get("company_variant")),
        system=system,
    )


def constant_supported(gold: pd.DataFrame, company_id: str) -> list[Prediction]:
    """Бейзлайн «всё SUPPORTED» с оракульным извлечением (цитаты, места и слоты из эталона)."""
    return [_from_gold(g, company_id, SUPPORTED, "constant") for _, g in gold.iterrows()]


def oracle_predictions(gold: pd.DataFrame, company_id: str) -> list[Prediction]:
    """Эталон как прогноз: для самопроверки все метрики должны быть идеальны."""
    preds = []
    for _, g in gold.iterrows():
        p = _from_gold(g, company_id, g["gold_verdict"], "oracle")
        p.computed_value = _nn(g.get("true_value_observed"))
        d = _nn(g.get("delta_p5"))
        p.delta = d if d is not None else _nn(g.get("delta"))
        p.evidence = {"calc": "oracle", "reason": "oracle"}
        preds.append(p)
    return preds
