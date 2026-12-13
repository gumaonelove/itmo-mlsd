"""Основная модель — MVP-пайплайн (дизайн-документ: 2.1, 2.2.2, «Этап 2»).

Шаги на документ (дек и пресс-релизы; меморандум CFO — источник определений, не утверждений):

1. извлечение утверждений LLM (`mvp.extract`) + проверка цитат кодом + самосогласованность;
2. нормализация чисел и периодов кодом (`preprocess`);
3. сопоставление числовых утверждений с онтологией LLM (`mvp.map`);
4. поиск определения метрики в меморандуме CFO (BM25);
5. расчёт и вердикт P5 библиотекой метрик, атрибуция варианта компании;
6. объяснение по шаблону; 7. сигналы уверенности.

Числа считает только код. Если `complete()` вернул None, вызов пропускается: без извлечения
документ не даёт строк, без сопоставления — только числовые утверждения документа.

Конфигурация (`ctx.config`): n_fewshot (3), seed (0), n_samples (1), bm25_k (2),
explain ('template').
"""

from __future__ import annotations

from pathlib import Path

from dd_verifier.data import load_data_room, load_documents
from dd_verifier.pipeline.mvp.extract import extract_document, normalize, quote_stats
from dd_verifier.pipeline.mvp.mapping import apply_mapping, map_document
from dd_verifier.pipeline.mvp.prompts import select_fewshot
from dd_verifier.pipeline.mvp.retrieve import find_definition
from dd_verifier.pipeline.mvp.verdict import confidence, explain, judge
from dd_verifier.pipeline.schema import NUMERIC_TYPES, Prediction, RunContext

SYSTEM_ID = "mvp"
MEMO = "cfo_memo.md"


def claim_documents(docs: dict[str, str]) -> dict[str, str]:
    """Источники утверждений: дек и пресс-релизы."""
    return {k: v for k, v in docs.items() if k == "deck.md" or k.startswith("press_release")}


def predict_company(company_dir: Path, ctx: RunContext) -> list[Prediction]:
    """Реестр утверждений компании с вердиктами MVP."""
    company_dir = Path(company_dir)
    if ctx.llm is None:
        raise ValueError("MVP требует LLM-клиента (ctx.llm)")
    cfg = ctx.config
    docs = load_documents(company_dir)
    dr = load_data_room(company_dir)
    default_end = dr.coverage[1]
    examples = select_fewshot(
        [d for d in ctx.fewshot_dirs if Path(d).resolve() != company_dir.resolve()],
        int(cfg.get("n_fewshot", 3)),
        int(cfg.get("seed", 0)),
    )
    memo = docs.get(MEMO)
    k = int(cfg.get("bm25_k", 2))

    preds: list[Prediction] = []
    for doc, text in claim_documents(docs).items():
        claims = extract_document(
            ctx.llm, doc, text, examples, ctx.run, int(cfg.get("n_samples", 1))
        )
        if claims is None:
            continue
        claims = [normalize(c, default_end) for c in claims]
        numeric = [c for c in claims if c["claim_type"] in NUMERIC_TYPES]
        mapping = map_document(ctx.llm, doc, numeric, default_end, ctx.run)
        mapped = (
            {}
            if mapping is None
            else {
                id(c): apply_mapping(c, row, default_end)
                for c, row in zip(numeric, mapping, strict=True)
            }
        )
        for c in claims:
            if c["claim_type"] in NUMERIC_TYPES:
                if mapping is None:
                    continue  # ответа сопоставления ещё нет: раннер повторит прогон
                c = mapped[id(c)]
            else:
                c = _route(c, default_end)
            c = judge(dr, c)
            if c.get("metric_id") and c["claim_type"] in NUMERIC_TYPES:
                c["evidence"]["definition"] = find_definition(
                    memo, c["metric_id"], c.get("metric_name"), k
                )
            preds.append(_prediction(company_dir.name, c, ctx.run))
    return preds


def _route(c: dict, default_end: str) -> dict:
    """Слоты нечисловых утверждений (в сопоставление не идут)."""
    c = dict(c, metric_id=None)
    ctype = c["claim_type"]
    if ctype == "factual":
        c["period_start"] = c["period_end"] = None
    elif ctype == "forecast":
        c["period_start"] = None
        c["period_end"] = c["text_period_end"]
    else:
        # Упоминание клиента и метрика вне онтологии — на конец периода (P4), если не указано.
        past = c.get("explicit_period") and not c.get("is_future")
        c["period_start"] = None
        c["period_end"] = c["text_period_end"] if past else default_end
    return c


def _prediction(company_id: str, c: dict, run: int) -> Prediction:
    c["explanation"] = explain(c)
    # Флаги для аналитика (замечания ревью ДЗ №1 и №3): допущение о периоде по P4 и
    # неоднозначная ссылка на источник. На вердикт и метрики оценки они не влияют.
    named = str(c.get("period_text") or "").strip()  # фраза о периоде, извлечённая из цитаты
    if c["claim_type"] in NUMERIC_TYPES and not named and c.get("period_end"):
        c["evidence"]["period_assumed"] = (
            f"период в утверждении не указан: взят {c['period_end']} (P4), уточнить у фаундеров"
        )
    if c.get("location_candidates"):
        c["evidence"]["location_ambiguous"] = c["location_candidates"]
    return Prediction(
        company_id=company_id,
        doc=c["doc"],
        location=c["location"],
        quote=c["quote"],
        verdict=c["verdict"],
        claim_type=c["claim_type"],
        metric_id=c.get("metric_id"),
        claimed_value=c.get("claimed_value"),
        unit=c.get("unit"),
        period_start=c.get("period_start"),
        period_end=c.get("period_end"),
        qualifier=c.get("qualifier"),
        computed_value=c.get("computed_value"),
        delta=c.get("delta"),
        company_variant=c.get("company_variant"),
        evidence=c["evidence"],
        explanation=c["explanation"],
        confidence=confidence(c),
        system=SYSTEM_ID,
        run=run,
    )


__all__ = ["SYSTEM_ID", "predict_company", "quote_stats"]
