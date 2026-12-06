"""Отчёт по экспериментам: таблицы в Markdown, метрики в JSON, реестр экспериментов."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd

from dd_verifier.data import company_dirs, load_claims, load_documents
from dd_verifier.evaluation import (
    aggregate,
    bootstrap_ci,
    breakdown,
    confusion_matrix,
    evaluate_company,
    expected_cost,
    paired_comparison,
    pass_k,
)
from dd_verifier.experiments.runner import (
    DATA_ROOT,
    ROOT,
    ExperimentResult,
    config_hash,
    data_hash,
    split_of,
)
from dd_verifier.pipeline.schema import Prediction

REGISTRY = ROOT / "experiments" / "registry.jsonl"
FIRST_RUN_DIR = ROOT / "reports" / "experiments" / "first_run"

# Жёсткие ограничения выбора конфигурации (этап 2, «Метрики и функция потерь», шаг 1).
CONSTRAINTS = {
    "critical_error_rate": ("<=", 0.05),
    "flag_recall": (">=", 0.90),
    "flag_precision": (">=", 0.70),
    "evidence_rate": (">=", 1.0),
    "quote_ok_rate": (">=", 1.0),
}
MAIN = [
    ("flag_recall", "Recall флагов"),
    ("flag_precision", "Precision флагов"),
    ("critical_error_rate", "Critical error rate"),
    ("flag_not_extracted_rate", "Флаги не извлечены"),
    ("value_accuracy", "Точность значений"),
    ("expected_cost", "L"),
    ("macro_f1", "Macro-F1"),
]
DIAG = [
    ("extract_recall", "Recall извлечения"),
    ("extract_precision", "Precision извлечения"),
    ("type_acc", "Тип"),
    ("metric_acc", "Метрика"),
    ("value_acc_slot", "Значение"),
    ("period_acc", "Период"),
    ("qualifier_acc", "Квантификатор"),
    ("evidence_rate", "С доказательством"),
    ("quote_ok_rate", "Цитата точная"),
]
COMPARED = ["flag_recall", "flag_precision", "critical_error_rate", "expected_cost"]


def _fmt(x: float | None, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{digits}f}".replace(".", ",")


def _mean_range(values: list[float], digits: int = 2) -> str:
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if not vals:
        return "—"
    mean = sum(vals) / len(vals)
    if len(vals) == 1 or max(vals) - min(vals) < 10 ** (-digits) / 2:
        return _fmt(mean, digits)
    return f"{_fmt(mean, digits)} [{_fmt(min(vals), digits)}; {_fmt(max(vals), digits)}]"


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def _df_table(df: pd.DataFrame, digits: int = 2) -> str:
    rows = []
    for idx, row in df.iterrows():
        cells = [str(idx)]
        for v in row:
            if isinstance(v, float):
                cells.append(_fmt(v, digits) if not float(v).is_integer() else str(int(v)))
            else:
                cells.append(str(v))
        rows.append(cells)
    return _table([df.index.name or "", *[str(c) for c in df.columns]], rows)


def mean_metrics(res: ExperimentResult) -> dict[str, float]:
    """Среднее метрик по прогонам конфигурации."""
    per_run = res.metrics_by_run()
    keys = per_run[0].keys()
    out = {}
    for k in keys:
        vals = [m[k] for m in per_run if isinstance(m[k], int | float) and not math.isnan(m[k])]
        out[k] = sum(vals) / len(vals) if vals else float("nan")
    return out


def check_constraints(m: dict[str, float]) -> dict[str, bool]:
    ok = {}
    for key, (op, thr) in CONSTRAINTS.items():
        v = m.get(key, float("nan"))
        ok[key] = (not math.isnan(v)) and (v <= thr + 1e-9 if op == "<=" else v >= thr - 1e-9)
    return ok


def run_cost(res: ExperimentResult) -> tuple[float, float]:
    """Стоимость прогона: (токены на входе + на выходе, секунды LLM), среднее по прогонам."""
    if not res.runs:
        return (0.0, 0.0)
    n = len(res.runs)
    tokens = sum(r.llm.get("input_tokens", 0) + r.llm.get("output_tokens", 0) for r in res.runs)
    seconds = sum(r.llm.get("llm_seconds", 0) for r in res.runs)
    return (tokens / n, seconds / n)


def select_config(results: dict[str, ExperimentResult]) -> tuple[str | None, str]:
    """Правило выбора: ограничения → минимум L → (при равенстве L) стоимость прогона. Только MVP.

    L сравнивается с округлением до 4 знаков; при равенстве — сумма токенов на входе и выходе
    за прогон, затем секунды LLM, затем имя (для детерминизма).
    """
    cands = {n: mean_metrics(r) for n, r in results.items() if r.spec["system"] == "mvp"}
    if not cands:
        return None, "конфигураций MVP нет"
    passing = {n: m for n, m in cands.items() if all(check_constraints(m).values())}
    if passing:
        cost = {n: run_cost(results[n]) for n in passing}
        best_l = min(round(passing[n]["expected_cost"], 4) for n in passing)
        tied = sorted(n for n in passing if round(passing[n]["expected_cost"], 4) == best_l)
        best = min(tied, key=lambda n: (*cost[n], n))
        why = "проходит жёсткие ограничения, минимальная L среди прошедших"
        if len(tied) > 1:
            names = ", ".join(f"`{n}`" for n in tied)
            why += (
                f"; при равной L ({names}) выбрана самая дешёвая по токенам за прогон, "
                "затем по времени LLM"
            )
        return best, why
    best = max(cands, key=lambda n: (cands[n]["flag_recall"], -cands[n]["expected_cost"]))
    return best, "ограничения не проходит ни одна конфигурация; взята ближайшая по recall флагов"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def code_version() -> str:
    """Короткий SHA коммита; «-dirty», если в src/, configs/, scripts/ есть незакоммиченные
    или неотслеживаемые изменения (тогда код результата фиксирует `source_hash`)."""
    try:
        sha = _git("rev-parse", "--short", "HEAD")
        dirty = _git(
            "status", "--porcelain", "--untracked-files=all", "--", "src", "configs", "scripts"
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def source_hash(root: Path = ROOT) -> str:
    """sha256 по содержимому всех *.py в src/dd_verifier и *.yaml в configs (пути отсортированы).

    Привязывает результат к коду, промптам и словарям даже без коммита.
    """
    paths = sorted(
        [*(root / "src" / "dd_verifier").rglob("*.py"), *(root / "configs").rglob("*.yaml")]
    )
    h = hashlib.sha256()
    for p in paths:
        h.update(p.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:16]


def _error_step(row: pd.Series) -> str:
    """Первый шаг, где прогноз разошёлся с эталоном."""
    if row.get("is_extra"):
        return "лишнее утверждение"
    if not row.get("matched"):
        return "не извлечено"
    for col, name in [
        ("type_ok", "тип утверждения"),
        ("metric_ok", "метрика"),
        ("period_ok", "период"),
        ("qualifier_ok", "квантификатор"),
        ("value_ok_slot", "значение из текста"),
    ]:
        if col in row and row[col] is False:
            return name
    return "расчёт или правило"


def errors_table(res: ExperimentResult, run: int = 0) -> pd.DataFrame:
    """Все неверные вердикты прогона с шагом-источником ошибки."""
    rows = []
    for ev in res.runs[run].evals:
        c = ev.claims
        bad = c[(c["gold_verdict"].fillna("EXTRA") != c["pred_verdict"])]
        for _, r in bad.iterrows():
            rows.append(
                {
                    "company": ev.company_id,
                    "claim": r.get("claim_id") or "—",
                    "case": r.get("case_id") or "—",
                    "gold": r.get("gold_verdict") or "нет в эталоне",
                    "pred": r.get("pred_verdict"),
                    "step": _error_step(r),
                }
            )
    return pd.DataFrame(rows)


def _stress_section(
    all_results: dict[str, ExperimentResult],
    main: dict[str, ExperimentResult],
    means: dict[str, dict[str, float]],
    cfg: dict[str, Any],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Раздел о сплитах, отличных от основного (перефразированные документы)."""
    extra = {n: r for n, r in all_results.items() if n not in main}
    md: list[str] = []
    comparisons: dict[str, Any] = {}
    if not extra:
        return {"md": md, "comparisons": comparisons}
    md.append("\n## 10. Стресс-тест: те же факты в других формулировках\n")
    md.append(
        "Сплит `dev_paraphrase`: документы dev-компаний переписаны с сохранением фактов "
        "(`scripts/build_paraphrase_split.py`), таблицы и эталон те же. Системы и их настройки "
        "не менялись; few-shot примеры MVP — из исходных документов других компаний. Рядом с "
        "каждой строкой — та же конфигурация на исходном dev.\n"
    )
    keys = [*MAIN, ("extract_recall", "Recall извлечения"), ("metric_acc", "Метрика")]
    rows = []
    for name, res in extra.items():
        twin = res.spec.get("counterpart")
        if twin in all_results:
            per_run = all_results[twin].metrics_by_run()
            rows.append(
                [f"`{twin}`", "dev"]
                + [_mean_range([m.get(k, float("nan")) for m in per_run]) for k, _ in keys]
            )
        per_run = res.metrics_by_run()
        rows.append(
            [f"`{name}`", split_of(res.spec, cfg)]
            + [_mean_range([m.get(k, float("nan")) for m in per_run]) for k, _ in keys]
        )
    md.append(_table(["Конфигурация", "Сплит", *[t for _, t in keys]], rows))
    md.append(
        "\nПарное сравнение на перефразированных документах (по всем прогонам: счётчики "
        "компании усреднены по прогонам системы, кластер — компания):\n"
    )
    rows = []
    for a_name, a in extra.items():
        if a.spec["system"] != "mvp":
            continue
        for b_name, b in extra.items():
            same_split = split_of(a.spec, cfg) == split_of(b.spec, cfg)
            if b.spec["system"] == "mvp" or not same_split:
                continue
            for metric in COMPARED:
                c = paired_comparison(
                    [r.evals for r in a.runs],
                    [r.evals for r in b.runs],
                    metric,
                    n_boot=n_boot,
                    seed=seed,
                )
                comparisons[f"{a_name} - {b_name}: {metric}"] = c
                rows.append(
                    [
                        f"`{a_name}` − `{b_name}`",
                        metric,
                        _fmt(c["diff"], 3),
                        f"[{_fmt(c['ci_lo'], 3)}; {_fmt(c['ci_hi'], 3)}]",
                        _fmt(c["p_perm"], 4),
                    ]
                )
    md.append(_table(["Пара", "Метрика", "Разница", "95% ДИ", "p"], rows))
    for name, res in extra.items():
        err = errors_table(res)
        md.append(f"\nОшибки `{name}` по шагам (прогон 0):\n")
        if err.empty:
            md.append("Неверных вердиктов нет.")
            continue
        steps = err.groupby("step").size().sort_values(ascending=False)
        md.append(_table(["Шаг-источник", "Ошибок"], [[k, str(v)] for k, v in steps.items()]))
    md.append("")
    return {"md": md, "comparisons": comparisons}


FIRST_RUN_KEYS = [
    ("flag_recall", "Recall флагов"),
    ("flag_precision", "Precision флагов"),
    ("critical_error_rate", "Critical error rate"),
    ("flag_not_extracted_rate", "Флаги не извлечены"),
    ("value_accuracy", "Точность значений"),
    ("expected_cost", "L"),
    ("extract_recall", "Recall извлечения"),
]


def evaluate_snapshot(run_dir: Path, split_dirs: list[Path]) -> list[dict[str, float]]:
    """Метрики сохранённых прогнозов (`run<r>.jsonl`, строки Prediction.to_dict()) по прогонам.

    Прогнозы оцениваются текущим evaluate_company по эталону компаний `split_dirs`.
    """
    per_run = []
    for path in sorted(run_dir.glob("run*.jsonl")):
        by_company: dict[str, list[Prediction]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                p = Prediction.from_dict(json.loads(line))
                by_company.setdefault(p.company_id, []).append(p)
        evals = [
            evaluate_company(by_company.get(d.name, []), load_claims(d), load_documents(d))
            for d in split_dirs
        ]
        per_run.append(aggregate(evals))
    return per_run


def _first_run_section(
    all_results: dict[str, ExperimentResult], first_run_dir: Path, data_root: Path
) -> dict[str, Any]:
    """Раздел 11: снимок первого прогона стресс-теста (до правок по его ошибкам)."""
    md: list[str] = []
    payload: dict[str, Any] = {}
    split = "dev_paraphrase"
    if not first_run_dir.is_dir() or not (data_root / split).is_dir():
        return {"md": md, "metrics": payload}
    split_dirs = company_dirs(data_root, split)
    exp_dirs = sorted(
        d for d in first_run_dir.iterdir() if d.is_dir() and any(d.glob("run*.jsonl"))
    )
    if not split_dirs or not exp_dirs:
        return {"md": md, "metrics": payload}
    md.append("\n## 11. Первый прогон стресс-теста (до правок по его ошибкам)\n")
    md.append(
        "Прогнозы систем на `dev_paraphrase`, сохранённые до правок кода по найденным на нём "
        "ошибкам (`reports/experiments/first_run/`), заново оценены текущим кодом оценки по "
        "эталону сплита. Первый прогон — несмещённая оценка переноса на новые формулировки. "
        "Правки после него сделаны по ошибкам этого же набора, поэтому строки «после правок» — "
        "оценка на данных разработки, а не на новых данных. Доля утверждений с доказательством "
        "по снимку не показывается: в нём урезано поле evidence.\n"
    )
    rows = []
    for d in exp_dirs:
        name = d.name
        per_run = evaluate_snapshot(d, split_dirs)
        payload[name] = per_run
        rows.append(
            [f"`{name}`", "первый прогон", str(len(per_run))]
            + [_mean_range([m.get(k, float("nan")) for m in per_run]) for k, _ in FIRST_RUN_KEYS]
        )
        if name in all_results:
            cur = all_results[name].metrics_by_run()
            rows.append(
                [f"`{name}`", "после правок", str(len(cur))]
                + [_mean_range([m.get(k, float("nan")) for m in cur]) for k, _ in FIRST_RUN_KEYS]
            )
    md.append(_table(["Конфигурация", "Версия", "Прогонов", *[t for _, t in FIRST_RUN_KEYS]], rows))
    md.append("")
    return {"md": md, "metrics": payload}


def write_report(
    results: dict[str, ExperimentResult],
    cfg: dict[str, Any],
    out_dir: Path,
    data_root: Path | None = None,
    registry_path: Path | None = None,
    first_run_dir: Path | None = None,
) -> Path:
    """Записать hw3_dev_tables.md, hw3_dev_metrics.json и реестр экспериментов.

    registry_path по умолчанию — experiments/registry.jsonl; first_run_dir — снимок первого
    прогона стресс-теста (reports/experiments/first_run), раздел 11 пропускается без него.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(data_root or DATA_ROOT)
    registry = Path(registry_path or REGISTRY)
    first_run_dir = Path(first_run_dir or FIRST_RUN_DIR)
    code, src_hash = code_version(), source_hash()
    n_boot, seed = int(cfg.get("bootstrap", 10000)), int(cfg.get("seed", 0))
    base = cfg.get("split", "dev")
    dirs = company_dirs(data_root, base)
    means = {n: mean_metrics(r) for n, r in results.items()}
    # Основные таблицы — по сплиту разработки; прочие сплиты (стресс-тест) — отдельный раздел.
    all_results = results
    results = {n: r for n, r in all_results.items() if split_of(r.spec, cfg) == base}
    selected, why = select_config(results)
    md: list[str] = []
    payload: dict[str, Any] = {"split": cfg.get("split", "dev"), "experiments": {}}

    any_m = means[next(iter(results))]
    md.append("# Эксперименты этапа 2 на dev: таблицы")
    md.append(
        "\nФайл собран командой `uv run python -m dd_verifier.experiments run` и перезаписывается "
        "при каждом запуске. Выводы и разбор — в [README.md](README.md).\n"
    )
    md.append(
        f"Сплит `{cfg.get('split', 'dev')}`: компаний {int(any_m.get('n_companies', len(dirs)))}, "
        f"утверждений {int(any_m.get('n_gold', 0))}, семейств {int(any_m.get('n_families', 0))}, "
        f"семейств с красным флагом {int(any_m.get('n_flag_families', 0))}. "
        f"Хэш данных `{data_hash(dirs)}`, код `{code}`, хэш исходников `{src_hash}` "
        "(sha256 по *.py в src/dd_verifier и *.yaml в configs)."
    )

    md.append("\n## 1. Сквозные метрики\n")
    md.append("Среднее по прогонам; в скобках — минимум и максимум по прогонам.\n")
    rows = []
    for name, res in results.items():
        per_run = res.metrics_by_run()
        rows.append(
            [f"`{name}`", str(len(res.runs))]
            + [_mean_range([m.get(k, float("nan")) for m in per_run]) for k, _ in MAIN]
        )
    md.append(_table(["Конфигурация", "Прогонов", *[t for _, t in MAIN]], rows))

    md.append("\n## 2. Диагностика по шагам\n")
    rows = []
    for name, res in results.items():
        per_run = res.metrics_by_run()
        rows.append(
            [f"`{name}`"]
            + [_mean_range([m.get(k, float("nan")) for m in per_run]) for k, _ in DIAG]
        )
    md.append(_table(["Конфигурация", *[t for _, t in DIAG]], rows))

    md.append("\n## 3. Жёсткие ограничения и выбор конфигурации\n")
    rows = []
    for name in results:
        ok = check_constraints(means[name])
        rows.append(
            [f"`{name}`"]
            + ["да" if ok[k] else "**нет**" for k in CONSTRAINTS]
            + ["да" if all(ok.values()) else "нет"]
        )
    md.append(
        _table(
            [
                "Конфигурация",
                "CER ≤ 5%",
                "Recall ≥ 0,9",
                "Precision ≥ 0,7",
                "Доказательства 100%",
                "Цитаты 100%",
                "Все",
            ],
            rows,
        )
    )
    md.append(
        "\nОграничения и L считаются по объединённым отложенным фолдам leave-one-company-out как "
        "отношение сумм счётчиков (как в сравнении систем); таблица по фолдам — в разделе 5. "
        "Словарь B0 пополнялся по ошибкам на всех 5 dev-компаниях, поэтому его метрики на dev — "
        "in-sample.\n"
    )
    md.append(f"Выбранная конфигурация MVP: `{selected}` — {why}.\n")
    md.append("Чувствительность L к весу пропущенного флага (среднее по прогонам):\n")
    rows = []
    for name, res in results.items():
        cells = []
        for w in (5.0, 10.0, 20.0):
            vals = [expected_cost(r.evals, miss_weight=w) for r in res.runs]
            cells.append(_fmt(sum(vals) / len(vals), 3))
        rows.append([f"`{name}`", *cells])
    md.append(_table(["Конфигурация", "вес 5", "вес 10", "вес 20"], rows))

    comparisons: dict[str, Any] = {}
    if selected:
        md.append("\n## 4. Парное сравнение с бейзлайнами\n")
        md.append(
            f"Разница «`{selected}` − бейзлайн» на одних и тех же компаниях по всем прогонам "
            "(счётчики компании усреднены по прогонам каждой системы): кластерный "
            f"бутстреп по компаниям, {n_boot} повторов, 95% интервал; p — точный парный "
            f"перестановочный тест смены знака по компаниям. Компаний {len(dirs)}: интервалы на "
            "таком числе кластеров грубые; минимальное p при 5 компаниях — 2/32 = 0,0625.\n"
        )
        rows = []
        a = [r.evals for r in results[selected].runs]
        for name, res in results.items():
            if res.spec["system"] == "mvp":
                continue
            comparisons[name] = {}
            for metric in COMPARED:
                cmp_ = paired_comparison(
                    a, [r.evals for r in res.runs], metric, n_boot=n_boot, seed=seed
                )
                comparisons[name][metric] = cmp_
                rows.append(
                    [
                        f"`{name}`",
                        metric,
                        _fmt(cmp_["diff"], 3),
                        f"[{_fmt(cmp_['ci_lo'], 3)}; {_fmt(cmp_['ci_hi'], 3)}]",
                        _fmt(cmp_["p_perm"], 4),
                    ]
                )
        md.append(_table(["Бейзлайн", "Метрика", "Разница", "95% ДИ", "p"], rows))

        md.append(f"\n## 5. `{selected}` по фолдам leave-one-company-out\n")
        md.append(
            "Каждая компания — отложенный фолд: few-shot примеры для неё взяты из четырёх "
            "остальных. Среднее по прогонам.\n"
        )
        res = results[selected]
        rows = []
        for i, d in enumerate(dirs):
            per_run = [aggregate([r.evals[i]]) for r in res.runs]
            rows.append(
                [
                    d.name,
                    str(int(per_run[0].get("n_gold", 0))),
                    str(int(per_run[0].get("n_flag_families", 0))),
                ]
                + [_mean_range([m.get(k, float("nan")) for m in per_run]) for k, _ in MAIN]
            )
        md.append(
            _table(["Компания", "Утверждений", "Семейств-флагов", *[t for _, t in MAIN]], rows)
        )
        ci_rows = []
        for metric, title in MAIN:
            lo, hi = bootstrap_ci([r.evals for r in res.runs], metric, n_boot=n_boot, seed=seed)
            ci_rows.append(
                [title, _fmt(means[selected][metric], 3), f"[{_fmt(lo, 3)}; {_fmt(hi, 3)}]"]
            )
        md.append(
            "\nИнтервалы кластерного бутстрепа по компаниям (по всем прогонам: счётчики "
            "компании усреднены по прогонам):\n"
        )
        md.append(_table(["Метрика", "Среднее по прогонам", "95% ДИ"], ci_rows))

        md.append("\n## 6. Матрицы ошибок (прогон 0)\n")
        for name in [
            selected,
            *[n for n, r in results.items() if r.spec["system"] in ("b0", "b1")],
        ]:
            md.append(f"`{name}` (строки — эталон, столбцы — прогноз):\n")
            md.append(_df_table(confusion_matrix(results[name].runs[0].evals)))
            md.append("")

        md.append("## 7. Разбор по случаям каталога, типам утверждений и документам (прогон 0)\n")
        for by in ("case_id", "claim_type", "doc_kind"):
            for name in [selected, *[n for n, r in results.items() if r.spec["system"] == "b0"]]:
                md.append(f"`{name}`, группировка `{by}`:\n")
                table = breakdown(results[name].runs[0].evals, by)
                md.append(_df_table(table.set_index("group") if "group" in table else table))
                md.append("")

        md.append("## 8. Ошибки выбранной конфигурации по шагам (прогон 0)\n")
        err = errors_table(res)
        if err.empty:
            md.append("Неверных вердиктов нет.\n")
        else:
            steps = err.groupby("step").size().sort_values(ascending=False)
            md.append(_table(["Шаг-источник", "Ошибок"], [[k, str(v)] for k, v in steps.items()]))
            md.append("")
            md.append(
                _table(
                    ["Компания", "Утверждение", "Случай", "Эталон", "Прогноз", "Шаг"],
                    [
                        [r.company, r.claim, r.case, r.gold, r.pred, r.step]
                        for r in err.itertuples()
                    ],
                )
            )
            md.append("")

    md.append("\n## 9. Нестабильность и стоимость\n")
    md.append(
        "«3 прогона» на Claude — три независимые сессии модели на побайтно одинаковый запрос; "
        "температура и seed в них не управляются, поэтому разброс — это разброс между сессиями, "
        "а не сэмплирование API. Локальная модель запускается с temperature=0 и даёт один и тот "
        "же ответ, поэтому у неё один прогон и pass^k не считается.\n"
    )
    rows = []
    for name, res in all_results.items():
        pk = pass_k([r.evals for r in res.runs]) if len(res.runs) > 1 else float("nan")
        n_comp = max(1, len(dirs))
        calls = sum(r.llm.get("calls", 0) for r in res.runs) / len(res.runs) / n_comp
        tin = sum(r.llm.get("input_tokens", 0) for r in res.runs) / len(res.runs) / n_comp
        tout = sum(r.llm.get("output_tokens", 0) for r in res.runs) / len(res.runs) / n_comp
        llm_s = sum(r.llm.get("llm_seconds", 0) for r in res.runs) / len(res.runs) / n_comp
        rows.append(
            [
                f"`{name}`",
                res.model or "—",
                _fmt(pk, 2),
                _fmt(calls, 1),
                _fmt(tin, 0),
                _fmt(tout, 0),
                _fmt(llm_s, 1) if llm_s > 0 else ("не измерялось" if res.model else "—"),
            ]
        )
        payload["experiments"][name] = {
            "system": res.spec["system"],
            "split": split_of(res.spec, cfg),
            "model": res.model,
            "config": res.spec.get("config") or {},
            "runs": len(res.runs),
            "mean": means[name],
            "per_run": res.metrics_by_run(),
            "constraints": check_constraints(means[name]),
            "pass_k": pk,
            "per_company_per_run": {
                "calls": calls,
                "input_tokens": tin,
                "output_tokens": tout,
                "llm_seconds": llm_s,
            },
        }
    md.append(
        "pass^k — доля семейств-флагов, найденных во всех прогонах. Вызовы, токены и секунды LLM — "
        "в среднем на компанию за прогон; у ответов, загруженных из внешнего рантайма, токены "
        "оценены по длине текста (≈ 4 символа на токен), время не измерялось.\n"
    )
    md.append(
        _table(
            [
                "Конфигурация",
                "Модель",
                "pass^k",
                "Вызовов LLM",
                "Токенов на входе",
                "Токенов на выходе",
                "Секунд LLM",
            ],
            rows,
        )
    )

    stress = _stress_section(all_results, results, means, cfg, n_boot, seed)
    md += stress["md"]
    payload["stress"] = stress["comparisons"]
    first = _first_run_section(all_results, first_run_dir, data_root)
    md += first["md"]
    payload["first_run"] = first["metrics"]
    payload["code"], payload["source_hash"] = code, src_hash
    payload["selected"] = {"name": selected, "why": why}
    payload["comparisons"] = comparisons
    path = out_dir / "hw3_dev_tables.md"
    path.write_text("\n".join(md).rstrip() + "\n", encoding="utf-8")
    (out_dir / "hw3_dev_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8"
    )
    registry.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, res in all_results.items():
        split = split_of(res.spec, cfg)
        lines.append(
            json.dumps(
                {
                    "experiment": name,
                    "system": res.spec["system"],
                    "model": res.model,
                    "config": res.spec.get("config") or {},
                    "config_hash": config_hash(res.spec),
                    "data_hash": data_hash(company_dirs(data_root, split)),
                    "code": code,
                    "source_hash": src_hash,
                    "split": split,
                    "runs": len(res.runs),
                    "metrics_mean": {k: means[name].get(k) for k, _ in MAIN},
                },
                ensure_ascii=False,
                sort_keys=True,
                default=float,
            )
        )
    registry.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
