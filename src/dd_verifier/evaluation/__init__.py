"""Оценка систем проверки: сопоставление с эталоном, метрики, интервалы и сравнение."""

from dd_verifier.evaluation.matching import (
    informative_match,
    location_key,
    match_claims,
    quote_overlap,
    quote_tokens,
)
from dd_verifier.evaluation.metrics import (
    FIVE,
    NOT_EXTRACTED,
    STAT_KEYS,
    CompanyEval,
    aggregate,
    breakdown,
    company_stats,
    confusion_matrix,
    constant_supported,
    cost_of,
    evaluate_company,
    expected_cost,
    has_evidence,
    metrics_from_stats,
    oracle_predictions,
)
from dd_verifier.evaluation.stats import bootstrap_ci, paired_comparison, pass_k, wilson_ci

__all__ = [
    "FIVE",
    "NOT_EXTRACTED",
    "STAT_KEYS",
    "CompanyEval",
    "aggregate",
    "bootstrap_ci",
    "breakdown",
    "company_stats",
    "confusion_matrix",
    "constant_supported",
    "cost_of",
    "evaluate_company",
    "expected_cost",
    "has_evidence",
    "informative_match",
    "location_key",
    "match_claims",
    "metrics_from_stats",
    "oracle_predictions",
    "paired_comparison",
    "pass_k",
    "quote_overlap",
    "quote_tokens",
    "wilson_ci",
]
