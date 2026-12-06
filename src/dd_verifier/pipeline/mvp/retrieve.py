"""Шаг 4 MVP: поиск определения метрики в меморандуме CFO (BM25 по абзацам, без зависимостей)."""

from __future__ import annotations

import math
import re
from collections import Counter

from dd_verifier.data import split_blocks, split_pages
from dd_verifier.metrics import load_ontology

_WORD_RE = re.compile(r"[a-zа-яё0-9]+", re.I)
_STOP_WORDS = "the a an of and or in on to for is are be by with at as we our from its it this that"
STOP = frozenset(_STOP_WORDS.split()) | {"за", "на", "по", "и", "в", "с", "от", "до", "не"}


def tokenize(text: str) -> list[str]:
    return [t for t in (w.lower() for w in _WORD_RE.findall(text)) if t not in STOP]


def memo_paragraphs(memo: str) -> list[dict]:
    """Абзацы меморандума без заголовков: [{'page': N, 'text': ...}]."""
    pages = split_pages(memo) or [{"page": 1, "text": memo}]
    return [
        {"page": p["page"], "text": b}
        for p in pages
        for b in split_blocks(p["text"])
        if not b.lstrip().startswith("#")
    ]


class BM25:
    """Okapi BM25 по списку текстов."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / len(self.lens) if self.lens else 0.0
        self.k1, self.b = k1, b
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for d, n in zip(self.docs, self.lens, strict=True):
            s = 0.0
            for t in q:
                f = d.get(t, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * n / (self.avg or 1.0))
                    s += self.idf[t] * f * (self.k1 + 1) / norm
            out.append(s)
        return out

    def top(self, query: str, k: int) -> list[int]:
        sc = self.scores(query)
        order = sorted(range(len(sc)), key=lambda i: (-sc[i], i))
        return [i for i in order[:k] if sc[i] > 0]


def metric_query(metric_id: str, metric_name: str | None = None) -> str:
    """Запрос: id и название метрики из онтологии (включая аббревиатуры) + название из текста."""
    parts = [metric_id.replace("_", " "), metric_name or ""]
    for m in load_ontology()["metrics"]:
        if m["id"] == metric_id:
            parts.append(m["name_ru"])
            parts += re.findall(r"\(([^)]+)\)", m["name_ru"])
    return " ".join(parts)


def find_definition(memo: str | None, metric_id: str, metric_name: str | None, k: int = 2):
    """Абзацы меморандума, ближайшие к метрике: [{'page': N, 'text': абзац}]."""
    if not memo:
        return []
    pars = memo_paragraphs(memo)
    if not pars:
        return []
    idx = BM25([p["text"] for p in pars]).top(metric_query(metric_id, metric_name), k)
    return [pars[i] for i in idx]
