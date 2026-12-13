"""Шаг 1–2 MVP: извлечение утверждений (LLM), проверка цитат, самосогласованность, нормализация.

Числа и периоды из ответа LLM перепроверяет код (`preprocess.find_numbers`, `parse_period`).
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from typing import Any

from dd_verifier.pipeline.b1 import match_quote
from dd_verifier.pipeline.llm import LLMClient, LLMRequest
from dd_verifier.pipeline.mvp.prompts import EXTRACT_SYSTEM, build_extract_prompt, extract_schema
from dd_verifier.pipeline.preprocess import (
    _YOY_RE,
    find_numbers,
    iter_blocks,
    locate_all,
    locate_quote,
    parse_period,
    percent_growth_to_multiplier,
)
from dd_verifier.pipeline.schema import CLAIM_TYPES, NUMERIC_TYPES, QUALIFIERS

log = logging.getLogger(__name__)
TAG = "mvp.extract"
SLOTS = ("claim_type", "metric_name", "value_text", "claimed_value", "unit", "qualifier",
         "period_text")  # fmt: skip
OVERLAP_MIN = 0.8
_TOKEN_RE = re.compile(r"[a-z0-9$%.]+")
_MARKER_RE = re.compile(r"^(?:[-*+•]|#{1,6})\s+")

# Статистика проверки цитат за процесс: exact / repaired / dropped.
QUOTE_STATS: Counter = Counter()


def quote_stats() -> dict[str, int]:
    """Счётчики проверки цитат (exact, repaired, dropped) с начала процесса."""
    return dict(QUOTE_STATS)


def _tokens(s: str) -> list[str]:
    return [t.strip(".") for t in _TOKEN_RE.findall(s.lower()) if t.strip(".")]


def _overlap(a: str, b: str) -> float:
    """F1 по мультимножествам токенов."""
    ta, tb = Counter(_tokens(a)), Counter(_tokens(b))
    common = sum((ta & tb).values())
    total = sum(ta.values()) + sum(tb.values())
    return 2 * common / total if total else 0.0


def validate_quote(doc: str, text: str, quote: str) -> tuple[str, dict[str, int], bool] | None:
    """(точная цитата, location, починена ли) или None, если цитату не найти в документе.

    Порядок: точная подстрока → нормализация пробелов/кавычек/маркеров → блок документа с
    пересечением токенов ≥ 0.8 (цитата заменяется на текст блока).
    """
    raw = (quote or "").strip()
    quote = _MARKER_RE.sub("", raw).strip()  # маркер пункта не входит в цитату
    if not quote:
        return None
    if quote in text and (loc := locate_quote(doc, text, quote)):
        return quote, loc, quote != raw
    fixed = match_quote(text, quote)
    if fixed and (loc := locate_quote(doc, text, fixed)):
        return fixed, loc, True
    best, score = None, 0.0
    for b in iter_blocks(doc, text):
        if b.image_only or b.kind == "heading":
            continue
        s = _overlap(quote, b.text)
        if s > score:
            best, score = b, s
    if best is not None and score >= OVERLAP_MIN:
        return best.text, dict(best.location), True
    return None


def extract_request(doc: str, text: str, examples: list[dict], run: int) -> LLMRequest:
    return LLMRequest(
        tag=TAG,
        system=EXTRACT_SYSTEM,
        prompt=build_extract_prompt(doc, text, examples),
        schema=extract_schema(),
        run=run,
    )


def _clean_claims(doc: str, text: str, response: dict[str, Any]) -> list[dict[str, Any]]:
    """Утверждения одного ответа LLM с проверенными цитатами (невалидные отброшены)."""
    out = []
    for raw in response.get("claims") or []:
        if not isinstance(raw, dict) or raw.get("claim_type") not in CLAIM_TYPES:
            QUOTE_STATS["dropped"] += 1
            continue
        found = validate_quote(doc, text, str(raw.get("quote") or ""))
        if found is None:
            QUOTE_STATS["dropped"] += 1
            log.info("%s: цитата не найдена, утверждение отброшено: %r", doc, raw.get("quote"))
            continue
        quote, loc, repaired = found
        QUOTE_STATS["repaired" if repaired else "exact"] += 1
        claim = {k: raw.get(k) for k in SLOTS}
        claim.update(doc=doc, quote=quote, location=loc, repaired=repaired)
        places = locate_all(doc, text, quote)
        if len(places) > 1:  # та же фраза в нескольких местах: ссылка на источник неоднозначна
            claim["location_candidates"] = places
        out.append(claim)
    return out


def _norm_quote(q: str) -> str:
    return " ".join(q.lower().split())


def _keyed(claims: list[dict]) -> dict[tuple[str, int], dict]:
    """Ключ (нормализованная цитата, номер вхождения) — повторы в документе различаются."""
    seen: Counter = Counter()
    out = {}
    for c in claims:
        nq = _norm_quote(c["quote"])
        out[(nq, seen[nq])] = c
        seen[nq] += 1
    return out


def merge_samples(samples: list[list[dict]]) -> list[dict]:
    """Самосогласованность: утверждение из большинства сэмплов, слоты — по большинству.

    `agreement` — доля сэмплов с этим утверждением; `slots_disagree` — слоты расходились.
    Порядок — по первому сэмплу, где утверждение встретилось.
    """
    n = len(samples)
    if n == 1:
        return [dict(c, agreement=1.0, slots_disagree=False) for c in samples[0]]
    keyed = [_keyed(s) for s in samples]
    order: list[tuple[str, int]] = []
    for k in keyed:
        order += [key for key in k if key not in order]
    out = []
    for key in order:
        versions = [k[key] for k in keyed if key in k]
        if len(versions) * 2 <= n:
            continue
        merged = dict(versions[0])
        disagree = False
        for slot in SLOTS:
            votes = Counter(json.dumps(v.get(slot), sort_keys=True) for v in versions)
            top, _ = votes.most_common(1)[0]
            merged[slot] = json.loads(top)
            disagree |= len(votes) > 1
        merged["repaired"] = any(v["repaired"] for v in versions)
        merged.update(agreement=len(versions) / n, slots_disagree=disagree)
        out.append(merged)
    return out


def extract_document(
    llm: LLMClient, doc: str, text: str, examples: list[dict], run: int, n_samples: int = 1
) -> list[dict] | None:
    """Утверждения документа (после проверки цитат и голосования); None — ответа ещё нет."""
    samples = []
    n = max(1, n_samples)
    for j in range(n):
        # Ключи сэмплов разных прогонов не пересекаются: run * n + j (при n = 1 — просто run).
        resp = llm.complete(extract_request(doc, text, examples, run * n + j))
        if resp is None:
            return None
        samples.append(_clean_claims(doc, text, resp))
    return merge_samples(samples)


# ---------------------------------------------------------------- нормализация (код)


def _as_float(x: Any) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _pick_number(claim: dict) -> Any:
    """Однозначное число парсера в цитате; None — неоднозначно (тогда остаётся ответ LLM).

    Квалификатор берётся из контекста цитаты («over 85%»), поэтому упоминание ищем в цитате:
    единственное число; иначе — совпадающее с value_text; иначе — с ответом LLM.
    """
    nums = find_numbers(claim["quote"])
    if len(nums) == 1 and _unit_ok(nums[0], claim["claim_type"]):
        return nums[0]
    vt = find_numbers(str(claim.get("value_text") or ""))
    if len(vt) == 1:
        same = [m for m in nums if _close(m.value, vt[0].value) and m.unit == vt[0].unit]
        return same[0] if len(same) == 1 else (vt[0] if not nums else None)
    llm = _as_float(claim.get("claimed_value"))
    if llm is None or not nums:
        return None
    ok = [m for m in nums if _close(_convert(m, claim["claim_type"]), llm)]
    return ok[0] if len(ok) == 1 else None


def _unit_ok(m: Any, ctype: str) -> bool:
    """Единица числа совместима с типом: рост — множитель/процент/голое число, иначе не 'x'.

    'ARR doubled to $1.1M' — единственное число ($1.1M) не множитель роста.
    """
    if ctype == "growth":
        return m.unit in (None, "x", "share")
    return m.unit != "x"


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


def _convert(m: Any, ctype: str) -> float:
    """Значение упоминания в базовых единицах утверждения (+N% роста → множитель)."""
    if ctype == "growth" and m.unit == "share":
        return percent_growth_to_multiplier(m.value)
    return m.value


def normalize(claim: dict, default_end: str) -> dict:
    """Перепроверить число, квалификатор и период кодом; вернуть нормализованное утверждение.

    Добавляет поля: claimed_value, unit, qualifier, text_period_start/end, explicit_period,
    is_future, value_source ('parser' | 'llm').
    """
    c = dict(claim)
    ctype = c["claim_type"]
    c["qualifier"] = c.get("qualifier") if c.get("qualifier") in QUALIFIERS else None
    c["value_source"] = "llm"
    if ctype == "customer_mention":
        name = c.get("claimed_value")
        c["claimed_value"] = str(name).strip() if name not in (None, "") else None
        c["unit"] = None
    elif ctype == "factual":
        c["claimed_value"] = c["unit"] = c["qualifier"] = None
    else:
        m = _pick_number(c)
        if m is not None:
            c["claimed_value"] = _convert(m, ctype)
            # Квалификатор парсера — только если он найден; иначе остаётся ответ LLM.
            c["qualifier"] = m.qualifier or c["qualifier"]
            c["value_source"] = "parser"
            unit = m.unit
            if ctype == "growth":
                unit = "x"
            elif unit is None and ctype == "count":
                unit = "customers"
            c["unit"] = unit
        else:
            c["claimed_value"] = _as_float(c.get("claimed_value"))
    ptext = c.get("period_text") or ""
    start, end, future = parse_period(ptext, default_end) if ptext else (None, default_end, False)
    # Слова прогноза ищем и в цитате: «on track to reach» без периода в period_text.
    _, _, future_q = parse_period(c["quote"], default_end)
    c["text_period_start"], c["text_period_end"] = start, end
    c["explicit_period"] = bool(ptext) and (start is not None or end != default_end)
    c["yoy"] = bool(_YOY_RE.search(ptext))  # та же регулярка, что в parse_period
    c["is_future"] = future or (future_q and ctype in NUMERIC_TYPES)
    if ctype in NUMERIC_TYPES and c["is_future"]:
        c["claim_type"] = "forecast"
    return c
