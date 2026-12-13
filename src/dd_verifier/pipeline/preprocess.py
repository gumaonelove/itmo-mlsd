"""Общая предобработка документов и нормализация чисел и периодов (B0 и MVP).

- `iter_blocks` — единицы извлечения: пункт слайда дека или предложение абзаца пресс-релиза;
  текст блока всегда точная подстрока документа, к нему привязан `location` эталона;
- `locate_quote` — место точной цитаты в документе ({'slide': N} / {'paragraph': N});
- `find_numbers` — числа блока в базовых единицах (USD, доля, множитель) с квантификатором;
- `parse_period` — период, явно написанный в тексте, и признак прогноза;
- `default_period_end` — период по умолчанию (P4): последний месяц покрытия выгрузки.

Конвенции периода для конкретных метрик (например, рост ARR «in 2025» = 2024-12 → 2025-12)
задаёт слой сопоставления, а не этот модуль.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from dd_verifier.data import load_data_room, split_blocks
from dd_verifier.data.loaders import IMAGE_ONLY, PAGE_RE, SLIDE_RE

# ---------------------------------------------------------------------------
# Блоки документа
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Block:
    """Единица извлечения утверждений с привязкой к месту в документе."""

    doc: str  # 'deck.md' | 'press_release_01.md'
    location: dict[str, int]  # {'slide': N} для дека; {'paragraph': N} для прочих
    text: str  # пункт слайда без маркера или одно предложение абзаца
    kind: str  # 'bullet' | 'sentence' | 'heading'
    image_only: bool = False  # слайд без текста — на ручную проверку


# Сокращения, после которых точка не завершает предложение.
_ABBREV = (
    "Inc",
    "Corp",
    "Ltd",
    "Co",
    "Jr",
    "Sr",
    "St",
    "Mr",
    "Mrs",
    "Ms",
    "Dr",
    "vs",
    "approx",
    "est",
    "No",
    "U.S",
    "U.K",
    "e.g",
    "i.e",
)
_ABBREV_RE = re.compile(r"(?:^|[\s(,])(?:" + "|".join(re.escape(a) for a in _ABBREV) + r")\.$")
# Кандидат на конец предложения: .!? (и закрывающая кавычка), затем пробел и заглавная буква.
_SENT_END_RE = re.compile(r"[.!?][\"'”’)]?(?=\s+[\"“'(]?[A-Z0-9$~])")
_BULLET_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
_COMMENT_RE = re.compile(r"^\s*<!--.*-->\s*$")


def _sentence_spans(par: str) -> list[tuple[int, int]]:
    """Границы предложений абзаца (без начальных и конечных пробелов)."""
    spans, start = [], 0
    for m in _SENT_END_RE.finditer(par):
        end = m.end()
        head = par[start:end].rstrip("\"'”’)")
        if _ABBREV_RE.search(head):  # 'Inc.', 'U.S.' — не конец предложения
            continue
        spans.append((start, end))
        start = end
    spans.append((start, len(par)))
    out = []
    for s, e in spans:
        seg = par[s:e]
        ls = len(seg) - len(seg.lstrip())
        rs = len(seg.rstrip())
        if rs > ls:
            out.append((s + ls, s + rs))
    return out


def _split_sentences(par: str) -> list[str]:
    return [par[s:e] for s, e in _sentence_spans(par)]


def _line_block(doc: str, loc: dict[str, int], line: str) -> Block | None:
    """Строка дека → блок: маркер списка и '#' убираются, служебные комментарии пропускаются."""
    if not line.strip() or _COMMENT_RE.match(line):
        return None
    if m := _HEADING_RE.match(line):
        return Block(doc, dict(loc), line[m.end() :].strip(), "heading")
    if m := _BULLET_RE.match(line):
        return Block(doc, dict(loc), line[m.end() :].strip(), "bullet")
    return Block(doc, dict(loc), line.strip(), "sentence")


def _paragraph_blocks(doc: str, loc: dict[str, int], par: str) -> list[Block]:
    """Абзац → заголовок, пункты списка или предложения."""
    if _HEADING_RE.match(par) and "\n" not in par:
        return [Block(doc, dict(loc), _HEADING_RE.sub("", par).strip(), "heading")]
    lines = par.splitlines()
    if all(_BULLET_RE.match(x) or not x.strip() for x in lines):
        return [b for x in lines if (b := _line_block(doc, loc, x))]
    return [Block(doc, dict(loc), s, "sentence") for s in _split_sentences(par)]


def _deck_blocks(doc_name: str, text: str) -> list[Block]:
    parts = SLIDE_RE.split(text)
    blocks: list[Block] = []
    for num, body in zip(parts[1::2], parts[2::2], strict=True):
        loc = {"slide": int(num)}
        if IMAGE_ONLY in body:
            # Один блок на слайд: строка картинки (или сам маркер), чтобы текст был подстрокой.
            lines = [x.strip() for x in body.splitlines() if x.strip()]
            content = [x for x in lines if not _COMMENT_RE.match(x)]
            blocks.append(Block(doc_name, loc, (content or [IMAGE_ONLY])[0], "bullet", True))
            continue
        blocks.extend(b for line in body.splitlines() if (b := _line_block(doc_name, loc, line)))
    return blocks


def iter_blocks(doc_name: str, text: str) -> list[Block]:
    """Блоки документа: дек — по пунктам слайдов, прочие — по предложениям абзацев.

    Абзацы нумеруются как в `split_blocks` (с 1, включая заголовок). У меморандума с маркерами
    `<!-- page: N -->` location — {'page': N}.
    """
    if SLIDE_RE.search(text):
        return _deck_blocks(doc_name, text)
    if PAGE_RE.search(text):
        parts = PAGE_RE.split(text)
        blocks: list[Block] = []
        for num, body in zip(parts[1::2], parts[2::2], strict=True):
            for par in split_blocks(body):
                blocks.extend(_paragraph_blocks(doc_name, {"page": int(num)}, par))
        return blocks
    blocks = []
    for i, par in enumerate(split_blocks(text), start=1):
        blocks.extend(_paragraph_blocks(doc_name, {"paragraph": i}, par))
    return blocks


def locate_quote(doc_name: str, text: str, quote: str) -> dict[str, int] | None:
    """Место точной подстроки `quote` в документе; None, если подстроки нет."""
    quote = quote.strip()
    pos = text.find(quote) if quote else -1
    if pos < 0:
        return None
    for marker, key in ((SLIDE_RE, "slide"), (PAGE_RE, "page")):
        found = [m for m in marker.finditer(text) if m.start() <= pos]
        if found:
            return {key: int(found[-1].group(1))}
        if marker.search(text):  # цитата до первого маркера
            return None
    for i, par in enumerate(split_blocks(text), start=1):
        if quote in par:
            return {"paragraph": i}
    return None  # цитата пересекает границу абзацев


def locate_all(doc_name: str, text: str, quote: str) -> list[dict[str, int]]:
    """Все места, где встречается точная подстрока `quote` (без повторов, по порядку).

    `locate_quote` берёт первое вхождение; если та же фраза стоит на нескольких слайдах или в
    нескольких абзацах, ссылка на источник неоднозначна, и аналитику стоит об этом сказать.
    """
    quote = quote.strip()
    if not quote:
        return []
    out: list[dict[str, int]] = []
    for marker, key in ((SLIDE_RE, "slide"), (PAGE_RE, "page")):
        marks = list(marker.finditer(text))
        if marks:
            for m in re.finditer(re.escape(quote), text):
                before = [x for x in marks if x.start() <= m.start()]
                if before:
                    loc = {key: int(before[-1].group(1))}
                    if loc not in out:
                        out.append(loc)
            return out
    return [{"paragraph": i} for i, par in enumerate(split_blocks(text), start=1) if quote in par]


# ---------------------------------------------------------------------------
# Числа
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NumberMention:
    """Число в тексте, приведённое к базовым единицам."""

    value: float  # USD; доля для процентов (34% → 0.34); множитель как есть; счёт как есть
    unit: str | None  # 'USD' | 'share' | 'x' | None (голое число)
    qualifier: str | None  # None | 'about' | 'more_than' | 'less_than'
    raw: str  # найденный фрагмент
    start: int
    end: int
    signed_percent: bool = False  # рост в процентах: '+160%', 'grew 14%'


_SCALES = {
    "thousand": 1e3,
    "k": 1e3,
    "million": 1e6,
    "mln": 1e6,
    "mn": 1e6,
    "m": 1e6,
    "billion": 1e9,
    "bn": 1e9,
    "b": 1e9,
}
_NUM_RE = re.compile(
    r"""
    (?<![\w.\-/])
    (?P<pre>(?:[~≈<>]|&lt;|&gt;)\s?)?
    (?P<sign>\+)?
    (?P<cur>\$|USD\s?|US\$)?
    (?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)
    (?:\s?(?P<scale>thousand|million|billion|mln|mn|bn|[MKkB])(?![A-Za-z]))?
    (?P<unit>\s?%|\s?percent\b|x(?![A-Za-z])|×)?
    (?P<plus>\+)?
    """,
    re.X,
)
_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december"
    "|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)
# Слова перед годом: 'in 2025', 'end of 2024', 'December 2025', 'Q3 2025', 'FY 2024'.
_YEAR_CTX_RE = re.compile(
    rf"(?:\b(?:in|of|end|by|since|during|for|from|to|through|until|as of|year|fy|"
    rf"q[1-4]|h[12]|{_MONTHS})|\d{{1,2}},)\s*$",
    re.I,
)
# Число — длительность, а не значение: '12-month', 'last 12 months', '30 days'.
_DURATION_RE = re.compile(r"^[\s-]?(?:month|year|day|week|quarter)s?\b", re.I)
# «no more than» / «no less than» проверяются раньше «more than» / «less than».
_NEG_MORE_RE = re.compile(r"\b(?:no|not)\s+more\s+than\s*$", re.I)
_NEG_LESS_RE = re.compile(r"\b(?:no|not)\s+less\s+than\s*$", re.I)
_MORE_RE = re.compile(
    r"\b(?:more than|greater than|over|at least|above|in excess of|upwards of|north of|"
    r"exceed(?:s|ed|ing)?|surpass(?:es|ed|ing)?|topped|tops)\s*$",
    re.I,
)
_LESS_RE = re.compile(r"\b(?:less than|fewer than|under|below|at most|up to)\s*$", re.I)
# Квантификатор после числа: '120 or more', '2% or less'.
_MORE_AFTER_RE = re.compile(r"^\s*or\s+(?:more|greater|higher|above)\b", re.I)
_LESS_AFTER_RE = re.compile(r"^\s*or\s+(?:less|fewer|lower|below)\b", re.I)
_ABOUT_RE = re.compile(
    r"\b(?:about|approximately|approx\.|around|nearly|roughly|almost|close to|some)\s*$", re.I
)
_GROWTH_RE = re.compile(
    r"\b(?:grew|grown|grow|up|increased|rose|growth of|increase of|growing)\s*(?:by\s*)?$", re.I
)


def _qualifier(pre_sym: str, before: str, plus: bool, after: str = "") -> str | None:
    """Квантификатор по символу перед числом, словам перед/после него или '+' после."""
    sym = pre_sym.strip()
    if sym in {">", "&gt;"} or plus:
        return "more_than"
    if sym in {"<", "&lt;"}:
        return "less_than"
    if sym in {"~", "≈"}:
        return "about"
    if _NEG_MORE_RE.search(before):
        return "less_than"
    if _NEG_LESS_RE.search(before):
        return "more_than"
    if _MORE_RE.search(before) or _MORE_AFTER_RE.match(after):
        return "more_than"
    if _LESS_RE.search(before) or _LESS_AFTER_RE.match(after):
        return "less_than"
    if _ABOUT_RE.search(before):
        return "about"
    return None


def _is_year_or_date(m: re.Match, text: str) -> bool:
    """Год ('in 2025'), дата ('January 15, 2026') или месяц ISO ('2023-01') — не утверждение."""
    if m.group("cur") or m.group("scale") or m.group("unit") or m.group("sign"):
        return False
    num = m.group("num")
    before = text[: m.start()]
    after = text[m.end() :]
    if re.fullmatch(r"\d{4}", num) and 1990 <= int(num) <= 2039:
        if _YEAR_CTX_RE.search(before) or re.match(r"^[-–/]\d", after):
            return True
        # Голый год в конце фразы или перед знаком препинания.
        if not after.strip() or re.match(r"^\s*[.,;:)]", after):
            return True
    # День месяца: 'January 15, 2026', 'December 31'.
    return bool(re.fullmatch(r"\d{1,2}", num) and re.search(rf"\b(?:{_MONTHS})\s*$", before, re.I))


def find_numbers(text: str) -> list[NumberMention]:
    """Все числа блока в базовых единицах; годы, даты и длительности пропускаются."""
    out: list[NumberMention] = []
    for m in _NUM_RE.finditer(text):
        if _is_year_or_date(m, text):
            continue
        if not (m.group("unit") or m.group("cur") or m.group("scale")) and _DURATION_RE.match(
            text[m.end() :]
        ):
            continue
        value = float(m.group("num").replace(",", ""))
        scale = m.group("scale")
        if scale:
            value *= _SCALES[scale.lower()]
        unit_raw = (m.group("unit") or "").strip()
        if unit_raw in {"%", "percent"}:
            value, unit = value / 100.0, "share"
        elif unit_raw in {"x", "×"}:
            unit = "x"
        elif m.group("cur"):
            unit = "USD"
        else:
            unit = None
        before = text[max(0, m.start() - 40) : m.start()]
        signed = unit == "share" and bool(m.group("sign") or _GROWTH_RE.search(before))
        out.append(
            NumberMention(
                value=value,
                unit=unit,
                qualifier=_qualifier(
                    m.group("pre") or "",
                    before,
                    bool(m.group("plus")),
                    text[m.end() : m.end() + 20],
                ),
                raw=m.group(0).strip(),
                start=m.start(),
                end=m.end(),
                signed_percent=signed,
            )
        )
    return out


def percent_growth_to_multiplier(share: float) -> float:
    """Рост в процентах → множитель: '+160%' (1.6) → 2.6."""
    return round(1.0 + share, 10)


# ---------------------------------------------------------------------------
# Периоды
# ---------------------------------------------------------------------------

_MONTH_NUM = {
    name: i
    for i, names in enumerate(
        [
            ("january", "jan"),
            ("february", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sep", "sept"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ],
        start=1,
    )
    for name in names
}
_Y = r"(?:FY\s?)?'?(?P<year>20\d{2})"
_QUARTER_RE = re.compile(rf"\bQ(?P<q>[1-4])\s*(?:of\s+)?{_Y}\b", re.I)
_HALF_RE = re.compile(rf"\bH(?P<h>[12])\s*(?:of\s+)?{_Y}\b", re.I)
# Кварталы и полугодия словами: 'the third quarter of 2025', 'first half 2025'.
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4}
_QUARTER_WORD_RE = re.compile(
    rf"\b(?P<o>first|second|third|fourth)\s+quarter\s+(?:of\s+)?{_Y}\b", re.I
)
_HALF_WORD_RE = re.compile(rf"\b(?P<o>first|second)\s+half\s+(?:of\s+)?{_Y}\b", re.I)
_MONTH_YEAR_RE = re.compile(
    rf"\b(?P<month>{_MONTHS})\.?\s+(?:\d{{1,2}},?\s+)?(?:of\s+)?{_Y}\b", re.I
)
_YEAR_END_RE = re.compile(
    rf"\b(?:(?:at\s+)?(?:the\s+)?end\s+of|year[-\s]end|as\s+of|by|exit(?:ing)?)\s+(?:the\s+)?"
    rf"(?:year\s+)?{_Y}\b",
    re.I,
)
# Голое 'of YYYY' не считается полным годом: 'third quarter of 2025' и 'June of 2024' точнее
# (их ловят регулярки выше); 'of' допускается только как 'of (the) (full) year YYYY'.
_FULL_YEAR_RE = re.compile(
    rf"\b(?:(?:in|during|for|over|throughout|across)\s+(?:(?:the\s+)?(?:full[-\s])?year\s+)?"
    rf"|of\s+(?:the\s+)?(?:full[-\s])?year\s+|full[-\s]year\s+){_Y}\b"
    rf"|\bFY\s?(?P<fy>20\d{{2}})\b|\b(?P<cy>20\d{{2}})\s+(?:revenue|full[-\s]year)\b",
    re.I,
)
# Диапазон дат: 'since December 2024', 'from Q4 2024 to Q4 2025', 'between ... and ...'.
_RANGE_RE = re.compile(
    r"\b(?:since|from|between)\s+(?P<a>.+?)(?:\s+(?:to|through|until|and)\s+(?P<b>.+))?$",
    re.I,
)
_BARE_YEAR_RE = re.compile(rf"(?:the\s+)?(?:(?:full[-\s])?year\s+)?{_Y}\b", re.I)
_YOY_RE = re.compile(
    r"\b(?:year[-\s]over[-\s]year|yoy|y/y|"
    r"(?:(?:over|in|during)\s+the\s+)?(?:last|past|prior|trailing)\s+(?:12|twelve)\s+months|"
    r"(?:compared\s+(?:with|to)|versus|vs\.?|from)\s+a\s+year\s+(?:earlier|ago|before))\b",
    re.I,
)
_FUTURE_RE = re.compile(
    r"\b(?:will|on track to|expect(?:s|ed)?|target(?:s|ing)?|plan(?:s|ned)? to|aim(?:s|ing)? to|"
    r"forecast(?:s|ed)?|project(?:s|ed)|going to)\b",
    re.I,
)


def _ym(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


def _shift(ym: str, months: int) -> str:
    y, m = map(int, ym.split("-"))
    total = y * 12 + (m - 1) + months
    return _ym(total // 12, total % 12 + 1)


def _point(text: str, bare_year: bool = False) -> str | None:
    """Месяц-точка в начале фрагмента диапазона: конец квартала/полугодия, месяц или конец года."""
    text = re.sub(r"^(?:the\s+)", "", text.strip(), flags=re.I)
    if m := _QUARTER_RE.match(text):
        return _ym(int(m["year"]), 3 * int(m["q"]))
    if m := _QUARTER_WORD_RE.match(text):
        return _ym(int(m["year"]), 3 * _ORD[m["o"].lower()])
    if m := _HALF_RE.match(text):
        return _ym(int(m["year"]), 6 * int(m["h"]))
    if m := _HALF_WORD_RE.match(text):
        return _ym(int(m["year"]), 6 * _ORD[m["o"].lower()])
    if m := _MONTH_YEAR_RE.match(text):
        return _ym(int(m["year"]), _MONTH_NUM[m["month"].lower()])
    if m := _YEAR_END_RE.match(text):
        return _ym(int(m["year"]), 12)
    if bare_year and (m := _BARE_YEAR_RE.match(text)):
        return _ym(int(m["year"]), 12)
    return None


def _range_period(text: str) -> tuple[str, str | None] | None:
    """Диапазон 'since X' / 'from X to Y' / 'between X and Y' → (начало, конец или None).

    X — база роста: начало периода = месяц после X (библиотека берёт базу `t0 - 1`), так что
    рост считается от X. Конец — Y; без Y ('since X') — None (подставится период по умолчанию).
    Голый год допускается только в паре ('from 2024 to 2025' — конец 2024 → конец 2025).
    """
    m = _RANGE_RE.search(text)
    if not m:
        return None
    b = m["b"]
    a = _point(m["a"], bare_year=b is not None)
    if a is None:
        return None
    end = _point(b, bare_year=True) if b else None
    if b and end is None:
        return None
    return _shift(a, 1), end


def _explicit_period(text: str) -> tuple[str | None, str | None] | None:
    """Период, явно указанный в тексте, или None (конец None — период по умолчанию)."""
    if r := _range_period(text):
        return r
    if m := _QUARTER_RE.search(text):
        y, q = int(m["year"]), int(m["q"])
        return _ym(y, 3 * q - 2), _ym(y, 3 * q)
    if m := _QUARTER_WORD_RE.search(text):
        y, q = int(m["year"]), _ORD[m["o"].lower()]
        return _ym(y, 3 * q - 2), _ym(y, 3 * q)
    if m := _HALF_RE.search(text):
        y, h = int(m["year"]), int(m["h"])
        return _ym(y, 6 * h - 5), _ym(y, 6 * h)
    if m := _HALF_WORD_RE.search(text):
        y, h = int(m["year"]), _ORD[m["o"].lower()]
        return _ym(y, 6 * h - 5), _ym(y, 6 * h)
    if m := _MONTH_YEAR_RE.search(text):
        return None, _ym(int(m["year"]), _MONTH_NUM[m["month"].lower()])
    if m := _YEAR_END_RE.search(text):
        return None, _ym(int(m["year"]), 12)
    if m := _FULL_YEAR_RE.search(text):
        y = int(m["year"] or m["fy"] or m["cy"])
        return _ym(y, 1), _ym(y, 12)
    return None


def parse_period(text: str, default_end: str) -> tuple[str | None, str | None, bool]:
    """(period_start, period_end, is_future) в формате 'YYYY-MM' по тексту утверждения.

    Без указаний периода — (None, default_end) (P4). 'year over year' / 'YoY' — 12 месяцев до
    конца периода. is_future — период позже default_end или есть слова прогноза.
    """
    explicit = _explicit_period(text)
    start, end = explicit if explicit else (None, default_end)
    end = end or default_end  # 'since December 2024' — до конца периода по умолчанию
    if _YOY_RE.search(text):  # 'YoY in 2025' → 12 месяцев до конца 2025
        start = _shift(end, -12)
    is_future = bool(_FUTURE_RE.search(text)) or (end is not None and end > default_end)
    return start, end, is_future


def default_period_end(company_dir: str | Path) -> str:
    """Период по умолчанию (P4): последний месяц покрытия выгрузки data room."""
    return load_data_room(company_dir).coverage[1]
