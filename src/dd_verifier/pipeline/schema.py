"""Общий контракт систем проверки (константа, B0, B1, MVP) и модуля оценки.

Каждая система реализует `predict_company(company_dir, ctx) -> list[Prediction]`:
на входе каталог компании (документы и таблицы, без `gold/`), на выходе реестр утверждений.
Поля `Prediction` повторяют слоты эталона `gold/claims.jsonl`, чтобы оценка сравнивала их кодом.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dd_verifier.pipeline.llm import LLMClient

CLAIM_TYPES = (
    "level",
    "growth",
    "share",
    "count",
    "customer_mention",
    "out_of_ontology",
    "forecast",
    "factual",
)
NUMERIC_TYPES = ("level", "growth", "share", "count")
QUALIFIERS = (None, "about", "more_than", "less_than")
FLAG_VERDICTS = ("EXAGGERATED", "CONTRADICTED")
# FACTUAL_OUT_OF_SCOPE — маршрут «на ручную проверку», в 5-классовые метрики не входит.
ALL_VERDICTS = (
    "SUPPORTED",
    "EXAGGERATED",
    "CONTRADICTED",
    "NOT_ENOUGH_DATA",
    "UNVERIFIABLE",
    "FACTUAL_OUT_OF_SCOPE",
)


@dataclass
class Prediction:
    """Строка реестра утверждений, которую выдаёт система."""

    company_id: str
    doc: str  # имя файла: 'deck.md', 'press_release_01.md'
    location: dict[str, int]  # {'slide': N} для дека, {'paragraph': N} для пресс-релиза
    quote: str  # точная подстрока документа
    verdict: str  # одно из ALL_VERDICTS
    claim_type: str | None = None  # одно из CLAIM_TYPES
    metric_id: str | None = None  # id метрики онтологии (configs/ontology.yaml)
    claimed_value: float | str | None = None  # число в базовых единицах или имя клиента
    unit: str | None = None  # 'USD' | 'x' | 'share' | 'customers' | None
    period_start: str | None = None  # 'YYYY-MM'
    period_end: str | None = None  # 'YYYY-MM'
    qualifier: str | None = None  # None | 'about' | 'more_than' | 'less_than'
    computed_value: float | None = None  # значение, которое система получила по данным
    delta: float | None = None  # отклонение по P5 (доля или п.п.)
    company_variant: str | None = None  # вариант определения, который воспроизводит заявленное
    evidence: dict[str, Any] = field(default_factory=dict)  # calc, sql, definition, reason
    explanation: str | None = None
    confidence: float | None = None
    system: str = ""
    run: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Prediction:
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class RunContext:
    """Параметры одного прогона системы на одной компании."""

    llm: LLMClient | None = None  # None для систем без LLM (константа, B0)
    run: int = 0  # индекс прогона (0..2): один промпт в разных прогонах — разные ответы LLM
    config: dict[str, Any] = field(default_factory=dict)  # гиперпараметры конфигурации
    # Каталоги других dev-компаний: только из них берутся few-shot примеры (leave-one-company-out).
    fewshot_dirs: list[Path] = field(default_factory=list)
