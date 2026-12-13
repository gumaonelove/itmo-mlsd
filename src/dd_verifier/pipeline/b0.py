"""Бейзлайн B0, rule-based: регулярки «число + ключевое слово» и библиотека метрик, без LLM.

Пайплайн (дизайн-документ, 2.1 «Бейзлайны» и этап 2):

1. блоки документа (`iter_blocks`: пункт слайда / предложение) и числа (`find_numbers`);
2. ключевые слова из `configs/b0_keywords.yaml` → метрика онтологии, вне онтологии, прогноз;
3. тип утверждения по правилам: множитель или «+N%» у метрики уровня → growth, проценты
   у долевой метрики → share, число у слова клиентов → count, деньги → level;
4. упоминания клиентов по шаблонам «Customers include X», «X selected …»;
5. период: `parse_period` + конвенции метрик (`_period_for`);
6. вердикт — `evaluate_claim` по стандартному определению (допуски P5).

Каждое число блока сопоставляется с ближайшим ключевым словом совместимой метрики,
поэтому один блок даёт одно утверждение на пару (метрика, число).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from dd_verifier.data import load_data_room, load_documents
from dd_verifier.metrics import evaluate_claim
from dd_verifier.metrics.core import DataRoom, NotEnoughData, add_months
from dd_verifier.pipeline.preprocess import (
    Block,
    NumberMention,
    find_numbers,
    iter_blocks,
    parse_period,
    percent_growth_to_multiplier,
)
from dd_verifier.pipeline.schema import Prediction, RunContext

DEFAULT_KEYWORDS = Path(__file__).resolve().parents[3] / "configs" / "b0_keywords.yaml"

# Метрики онтологии по типу (ключи словаря `metrics`).
LEVEL_USD = {"arr", "mrr", "revenue", "acv"}
SHARE = {"nrr", "grr", "logo_churn", "top10_concentration"}
COUNT = {"active_customers"}
# Метрики, рост которых считает библиотека (arr → arr_growth, остальные — as_growth).
GROWABLE = {"arr", "mrr", "revenue", "active_customers", "acv"}
UNITS = {
    "arr": "USD",
    "mrr": "USD",
    "revenue": "USD",
    "acv": "USD",
    "active_customers": "customers",
    "nrr": "share",
    "grr": "share",
    "logo_churn": "share",
    "top10_concentration": "share",
}
OOO = "__ooo__"  # префикс метки «вне онтологии»


# ---------------------------------------------------------------------------
# Словарь
# ---------------------------------------------------------------------------


def _phrase_re(phrases: list[str]) -> re.Pattern:
    """Фразы → одно регулярное выражение; пробел совпадает с пробелом или дефисом."""
    parts = []
    for p in sorted(set(phrases), key=len, reverse=True):
        esc = r"[\s-]+".join(re.escape(w) for w in p.split())
        parts.append(rf"(?<![\w/-]){esc}(?![\w/-])")
    return re.compile("|".join(parts), re.I)


@dataclass(frozen=True)
class Keywords:
    """Скомпилированный словарь B0."""

    labels: list[tuple[str, re.Pattern]]  # (метрика или OOO+id, шаблон)
    growth: re.Pattern
    growth_verbs: dict[str, float]
    growth_verb_re: re.Pattern
    forecast: re.Pattern
    list_prefix: re.Pattern
    verb: re.Pattern
    stop_names: frozenset[str]
    exclude_docs: tuple[str, ...]


@cache
def load_keywords(path: str | Path = DEFAULT_KEYWORDS) -> Keywords:
    """Прочитать и скомпилировать `configs/b0_keywords.yaml`."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    labels = [(m, _phrase_re(ws)) for m, ws in cfg["metrics"].items()]
    labels += [(OOO + m, _phrase_re(ws)) for m, ws in cfg.get("out_of_ontology", {}).items()]
    cm = cfg["customer_mention"]
    gv = {k.lower(): float(v) for k, v in cfg.get("growth_verbs", {}).items()}
    return Keywords(
        labels=labels,
        growth=_phrase_re(cfg["growth_words"]),
        growth_verbs=gv,
        growth_verb_re=_phrase_re(list(gv) or ["__none__"]),
        forecast=_phrase_re(cfg["forecast_words"]),
        list_prefix=re.compile(
            r"^\s*(?:" + _phrase_re(cm["list_prefixes"]).pattern + r")\s*:?\s+(?P<names>.+?)\s*$",
            re.I,
        ),
        verb=re.compile(r"\s+(?:" + _phrase_re(cm["verbs"]).pattern + r")\b", re.I),
        stop_names=frozenset(cm.get("stop_names", [])),
        exclude_docs=tuple(cfg.get("claim_docs_exclude", [])),
    )


@dataclass(frozen=True)
class Hit:
    """Совпадение ключевого слова в блоке."""

    label: str
    start: int
    end: int


def keyword_hits(text: str, kw: Keywords) -> list[Hit]:
    """Ключевые слова блока; из пересекающихся остаётся самое длинное."""
    hits = [Hit(label, m.start(), m.end()) for label, rx in kw.labels for m in rx.finditer(text)]
    hits.sort(key=lambda h: (-(h.end - h.start), h.start))
    kept: list[Hit] = []
    for h in hits:
        if all(h.end <= k.start or h.start >= k.end for k in kept):
            kept.append(h)
    return sorted(kept, key=lambda h: h.start)


# ---------------------------------------------------------------------------
# Извлечение
# ---------------------------------------------------------------------------


@dataclass
class Draft:
    """Извлечённое утверждение до проверки."""

    claim_type: str
    metric_id: str | None
    claimed_value: float | str | None
    unit: str | None
    qualifier: str | None
    label: str  # метрика словаря или OOO+id


def _compatible(label: str, n: NumberMention, growth_ctx: bool) -> str | None:
    """Тип утверждения для пары (метка, число) или None, если число к метке не подходит."""
    if label.startswith(OOO):
        return "out_of_ontology"
    if n.unit == "x":
        return "growth" if label in GROWABLE else None
    if n.unit == "share":
        if label in SHARE and not n.signed_percent:
            return "share"
        if label in GROWABLE and (n.signed_percent or growth_ctx):
            return "growth"
        return None
    if n.unit == "USD":
        return "level" if label in LEVEL_USD else None
    # Голое число — только счёт клиентов (целое, не меньше 1).
    if label in COUNT and n.value >= 1 and float(n.value).is_integer():
        return "count"
    return None


def _draft(label: str, ctype: str, n: NumberMention) -> Draft:
    if ctype == "out_of_ontology":
        return Draft(ctype, None, n.value, n.unit, n.qualifier, label)
    value = n.value
    if ctype == "growth":
        if n.unit == "share":
            value = percent_growth_to_multiplier(n.value)
        metric = "arr_growth" if label == "arr" else label
        return Draft(ctype, metric, value, "x", n.qualifier, label)
    return Draft(ctype, label, value, UNITS[label], n.qualifier, label)


def extract_numeric(text: str, kw: Keywords | None = None) -> list[Draft]:
    """Числовые утверждения блока: каждое число — к ближайшему совместимому ключевому слову."""
    kw = kw or load_keywords()
    hits = keyword_hits(text, kw)
    if not hits:
        return []
    growth_ctx = bool(kw.growth.search(text))
    drafts: list[Draft] = []
    seen: set[tuple[str, float]] = set()
    for n in find_numbers(text):
        # Число внутри ключевого слова («top 10») — часть названия метрики.
        if any(h.start <= n.start < h.end for h in hits):
            continue
        best: tuple[int, Hit, str] | None = None
        for h in hits:
            ctype = _compatible(h.label, n, growth_ctx)
            if ctype is None:
                continue
            dist = max(h.start - n.end, n.start - h.end, 0)
            if best is None or dist < best[0]:
                best = (dist, h, ctype)
        if best is None:
            continue
        d = _draft(best[1].label, best[2], n)
        key = (d.label, float(d.claimed_value))
        if key not in seen:
            seen.add(key)
            drafts.append(d)
    # «tripled ARR»: глагол-множитель без числа.
    for m in kw.growth_verb_re.finditer(text):
        growable = [h for h in hits if h.label in GROWABLE]
        if not growable:
            break
        h = min(growable, key=lambda h: max(h.start - m.end(), m.start() - h.end, 0))
        value = kw.growth_verbs[m.group(0).lower()]
        if (h.label, value) not in seen:
            seen.add((h.label, value))
            metric = "arr_growth" if h.label == "arr" else h.label
            drafts.append(Draft("growth", metric, value, "x", None, h.label))
    return drafts


_NAME_TOKEN = r"[A-Z][\w&'’.-]*,?"
_NAME_RE = re.compile(rf"\s*(?P<name>{_NAME_TOKEN}(?:\s+{_NAME_TOKEN})*)\s*")
_SPLIT_NAMES_RE = re.compile(
    r",(?!\s*(?:Inc|LLC|Ltd|Corp|Co|GmbH|plc|B\.V|S\.A|AG|LLP|LP)\b)\s*|\s+and\s+|;\s*"
)


_LEGAL_ABBREV_RE = re.compile(r"\b(?:Inc|Ltd|Corp|Co|B\.V|S\.A)\.$")


def _clean_name(name: str) -> str:
    """Убрать пунктуацию по краям; точку в конце — если это не «Inc.» и т. п."""
    name = name.strip().strip(",;:").strip()
    if name.endswith(".") and not _LEGAL_ABBREV_RE.search(name):
        name = name[:-1].rstrip()
    return name


def extract_customers(text: str, kw: Keywords | None = None, own_name: str = "") -> list[str]:
    """Имена клиентов из шаблонов «Customers include X, Y» и «X recently rolled out …»."""
    kw = kw or load_keywords()
    if m := kw.list_prefix.match(text):
        names = [_clean_name(x) for x in _SPLIT_NAMES_RE.split(m["names"])]
    elif (v := kw.verb.search(text)) and (m := _NAME_RE.fullmatch(text[: v.start()])):
        # Перед глаголом только имя с заглавных букв: «The company now runs …» не подходит.
        names = [_clean_name(m["name"])]
    else:
        return []
    out = []
    for name in names:
        if not name or not name[0].isupper() or any(ch.isdigit() for ch in name):
            continue
        if name.split()[0] in kw.stop_names or name.lower() == own_name.lower():
            continue
        out.append(name)
    return out


# ---------------------------------------------------------------------------
# Периоды
# ---------------------------------------------------------------------------

# Конвенции периода по типу метрики (P4 и определения онтологии):
# - point: уровень на конец периода (ARR, MRR, клиенты, ACV, концентрация) — start = None;
# - flow: поток за период (revenue, churn) — start = явное начало или end − 11;
# - retention: NRR/GRR — когорта 12 месяцев назад, start = end − 12;
# - growth: база — конец месяца перед периодом («in 2025» → 2024-12), без периода — end − 12.
PERIOD_KIND = {
    "arr": "point",
    "mrr": "point",
    "active_customers": "point",
    "acv": "point",
    "top10_concentration": "point",
    "revenue": "flow",
    "logo_churn": "flow",
    "nrr": "retention",
    "grr": "retention",
}


def _period_for(d: Draft, start: str | None, end: str) -> tuple[str | None, str]:
    """(period_start, period_end) утверждения по найденному в тексте периоду и типу метрики."""
    if d.claim_type == "growth":
        if start is None:
            return add_months(end, -12), end
        if start == add_months(end, -12):  # YoY: база уже на конец предыдущего года
            return start, end
        return add_months(start, -1), end
    kind = PERIOD_KIND.get(d.metric_id or "", "point")
    if kind == "flow":
        return start or add_months(end, -11), end
    if kind == "retention":
        return add_months(end, -12), end
    return None, end


# ---------------------------------------------------------------------------
# Вердикт
# ---------------------------------------------------------------------------


def _check(dr: DataRoom, claim: dict) -> dict[str, Any]:
    """Вердикт evaluate_claim; ошибки расчёта → NOT_ENOUGH_DATA с причиной."""
    try:
        chk = evaluate_claim(dr, claim)
    except (KeyError, ValueError, NotEnoughData) as exc:
        return {
            "verdict": "NOT_ENOUGH_DATA",
            "computed_value": None,
            "delta": None,
            "evidence": {"reason": f"ошибка расчёта: {exc}", "quote_ok": True},
        }
    ev: dict[str, Any] = {"reason": chk.reason, "quote_ok": True}
    if chk.result is not None:
        ev["calc"] = chk.result.explain()
    return {
        "verdict": chk.verdict,
        "computed_value": chk.actual,
        "delta": chk.delta,
        "evidence": ev,
    }


def _own_name(docs: dict[str, str]) -> str:
    """Название компании — первый заголовок дека (чтобы не принять его за клиента)."""
    for name, text in docs.items():
        if name.startswith("deck") and (m := re.search(r"^#\s+(.+)$", text, re.M)):
            return m.group(1).strip()
    return ""


def predict_block(
    block: Block, dr: DataRoom, company_id: str, default_end: str, kw: Keywords, own: str = ""
) -> list[Prediction]:
    """Утверждения одного блока с вердиктами."""
    if block.image_only or block.kind == "heading":
        return []
    text = block.text
    base = {"company_id": company_id, "doc": block.doc, "location": dict(block.location)}
    base |= {"quote": text, "system": "b0"}
    preds: list[Prediction] = []

    for name in extract_customers(text, kw, own):
        claim = {
            "claim_type": "customer_mention",
            "metric_id": None,
            "claimed_value": name,
            "period_start": None,
            "period_end": default_end,
            "qualifier": None,
        }
        preds.append(Prediction(**base, **claim, **_check(dr, claim)))

    drafts = extract_numeric(text, kw)
    if not drafts:
        return preds
    start, end, is_future = parse_period(text, default_end)
    end = end or default_end
    future = is_future or bool(kw.forecast.search(text))
    for d in drafts:
        claim_type = d.claim_type
        if future and claim_type != "out_of_ontology":
            claim_type = "forecast"
        ps, pe = _period_for(d, start, end)
        if claim_type == "forecast":
            ps = None
        claim = {
            "claim_type": claim_type,
            "metric_id": d.metric_id,
            "claimed_value": d.claimed_value,
            "unit": d.unit,
            "period_start": ps if claim_type != "out_of_ontology" else None,
            "period_end": pe if claim_type != "out_of_ontology" else default_end,
            "qualifier": d.qualifier,
        }
        res = _check(dr, claim)
        if d.label.startswith(OOO):
            res["explanation"] = f"метрика вне онтологии: {d.label[len(OOO) :]}"
        preds.append(Prediction(**base, **claim, **res))
    return preds


def predict_company(company_dir: Path, ctx: RunContext) -> list[Prediction]:
    """Реестр утверждений B0 по документам компании (ctx.llm не используется)."""
    company_dir = Path(company_dir)
    kw = load_keywords(ctx.config.get("keywords_path", DEFAULT_KEYWORDS))
    dr = load_data_room(company_dir)
    default_end = dr.coverage[1]
    docs = load_documents(company_dir)
    own = _own_name(docs)
    preds: list[Prediction] = []
    for name, text in docs.items():
        if any(x in name for x in kw.exclude_docs):
            continue
        for block in iter_blocks(name, text):
            preds.extend(predict_block(block, dr, company_dir.name, default_end, kw, own))
    for p in preds:
        p.run = ctx.run
    return preds
