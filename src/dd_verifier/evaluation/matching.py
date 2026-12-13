"""Сопоставление прогнозов с эталоном: то же место в документе и пересечение цитат по токенам."""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from dd_verifier.pipeline.schema import Prediction

TOKEN_RE = re.compile(r"\w+|[$%+<>]")
# Минимум общих токенов с эталоном (или все токены эталона, если он короче): без него
# однословная цитата прогноза («ARR») давала бы quote_overlap = 1,0 с любой фразой на слайде.
MIN_COMMON_TOKENS = 3


def quote_tokens(text: str | None) -> set[str]:
    """Токены цитаты: \\w+ и символы $ % + < > в нижнем регистре."""
    return set(TOKEN_RE.findall(str(text or "").lower()))


def quote_overlap(a: str | None, b: str | None) -> float:
    """Пересечение цитат по токенам относительно более короткой: |A∩B| / min(|A|, |B|).

    Короткая подцитата эталона из того же места (например, только название клиента) даёт 1,0,
    а не штрафуется дважды как «не извлечено» + «лишнее». Пустые цитаты не совпадают ни с чем.
    """
    ta, tb = quote_tokens(a), quote_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def _jaccard(a: str | None, b: str | None) -> float:
    """Жаккар токенов цитат — только для разрешения равенств quote_overlap при назначении."""
    ta, tb = quote_tokens(a), quote_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def location_text(doc_text: str, loc: Any) -> str | None:
    """Текст места документа: слайд дека, страница меморандума или абзац; None, если места нет."""
    from dd_verifier.data.loaders import split_blocks, split_pages, split_slides

    key = dict(location_key(loc))
    if "slide" in key:
        return next((s["text"] for s in split_slides(doc_text) if s["slide"] == key["slide"]), None)
    if "page" in key:
        return next((s["text"] for s in split_pages(doc_text) if s["page"] == key["page"]), None)
    if "paragraph" in key:
        pars = split_blocks(doc_text)
        i = key["paragraph"]
        return pars[i - 1] if 1 <= i <= len(pars) else None
    return None


def location_key(loc: Any) -> tuple:
    """{'slide': 6} → (('slide', 6),): ключ места для сравнения (dict или JSON-строка)."""
    if loc is None or (isinstance(loc, float) and pd.isna(loc)):
        return ()
    if isinstance(loc, str):
        loc = json.loads(loc)
    return tuple(sorted((str(k), int(v)) for k, v in dict(loc).items()))


def informative_match(pred_quote: str | None, gold_quote: str | None) -> bool:
    """Общих токенов не меньше min(MIN_COMMON_TOKENS, |эталон|): короткая подцитата эталона
    (название клиента) совпадает, а одно случайно общее слово — нет."""
    tp, tg = quote_tokens(pred_quote), quote_tokens(gold_quote)
    return len(tp & tg) >= min(MIN_COMMON_TOKENS, len(tg))


def match_claims(
    preds: list[Prediction], gold: pd.DataFrame, min_overlap: float = 0.5
) -> list[tuple[int | None, int | None]]:
    """Пары (индекс прогноза, позиция строки эталона) один-к-одному.

    Кандидаты: тот же doc и location, quote_overlap цитат (|A∩B| / min(|A|, |B|)) ≥ min_overlap
    и не меньше min(3, |эталон|) общих токенов (`informative_match`);
    назначение жадно по убыванию пересечения, при равенстве — по убыванию Жаккара (более полная
    цитата), затем по порядку. (i, None) — лишний прогноз, (None, j) — не извлечено.
    Индекс эталона — позиция строки (0..len(gold)-1), а не метка индекса DataFrame.
    """
    gold_docs = gold["doc"].tolist() if len(gold) else []
    gold_locs = [location_key(x) for x in gold["location"]] if len(gold) else []
    gold_quotes = gold["quote"].tolist() if len(gold) else []
    cands = []
    for i, p in enumerate(preds):
        pk = location_key(p.location)
        for j in range(len(gold_docs)):
            if p.doc != gold_docs[j] or pk != gold_locs[j]:
                continue
            ov = quote_overlap(p.quote, gold_quotes[j])
            if ov >= min_overlap and ov > 0 and informative_match(p.quote, gold_quotes[j]):
                cands.append((-ov, -_jaccard(p.quote, gold_quotes[j]), i, j))
    cands.sort()
    used_p: set[int] = set()
    used_g: set[int] = set()
    pairs: list[tuple[int | None, int | None]] = []
    for _, _, i, j in cands:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        pairs.append((i, j))
    pairs.sort(key=lambda x: x[1])
    pairs += [(None, j) for j in range(len(gold_docs)) if j not in used_g]
    pairs += [(i, None) for i in range(len(preds)) if i not in used_p]
    return pairs
