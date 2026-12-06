"""Интервалы и сравнение систем (Этап 2 → «Схема валидации»).

Единица выборки — компания: кластерный бутстреп и перестановочный тест переставляют
компании целиком, метрика в каждом повторе — отношение сумм счётчиков (metrics.py).
Несколько прогонов системы (list[list[CompanyEval]]) сводятся к одному набору: счётчики
компании усредняются по прогонам, компания остаётся кластером, разброс прогонов — внутри.
"""

from __future__ import annotations

import math
from itertools import product
from statistics import NormalDist

import numpy as np

from dd_verifier.evaluation.metrics import CompanyEval, metrics_from_matrix, stats_matrix


def _metric(sums: np.ndarray, metric: str) -> np.ndarray:
    out = metrics_from_matrix(sums)
    if metric not in out:
        raise KeyError(f"неизвестная метрика {metric!r}")
    return np.asarray(out[metric], dtype=float)


def _resample_weights(n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Кратности компаний в повторах: (n_boot, n), каждая строка — выборка с возвращением."""
    idx = rng.integers(0, n, size=(n_boot, n))
    w = np.zeros((n_boot, n))
    np.add.at(w, (np.arange(n_boot)[:, None], idx), 1.0)
    return w


Evals = list[CompanyEval] | list[list[CompanyEval]]


def _as_runs(evals: Evals) -> list[list[CompanyEval]]:
    """Один прогон (list[CompanyEval]) → [прогон]; список прогонов возвращается как есть."""
    if evals and isinstance(evals[0], list | tuple):
        return [list(r) for r in evals]
    return [list(evals)]


def _run_mean_matrix(runs: list[list[CompanyEval]], ids: list[str]) -> np.ndarray:
    """Матрица счётчиков (компания × STAT_KEYS), усреднённая по прогонам; строки в порядке ids."""
    mats = []
    for run in runs:
        by_id = {e.company_id: e for e in run}
        if set(by_id) != set(ids):
            raise ValueError("во всех прогонах системы должен быть один и тот же набор компаний")
        mats.append(stats_matrix([by_id[c] for c in ids]))
    return np.mean(mats, axis=0)


def _percentile_ci(values: np.ndarray, level: float) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if values.size == 0:
        return (math.nan, math.nan)
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(values, [alpha, 1.0 - alpha])
    return (float(lo), float(hi))


def bootstrap_ci(
    evals: Evals,
    metric: str,
    n_boot: int = 10000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Процентильный интервал кластерного бутстрепа по компаниям (повторы с nan пропускаются).

    evals — один прогон или список прогонов (тогда счётчики компании усредняются по прогонам).
    """
    runs = _as_runs(evals)
    if not runs[0]:
        return (math.nan, math.nan)
    ids = [e.company_id for e in runs[0]]
    s = _run_mean_matrix(runs, ids)
    w = _resample_weights(len(ids), n_boot, np.random.default_rng(seed))
    return _percentile_ci(_metric(w @ s, metric), level)


def paired_comparison(
    evals_a: Evals,
    evals_b: Evals,
    metric: str,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict:
    """Разница метрики a − b на одних и тех же компаниях.

    evals_a / evals_b — один прогон или список прогонов (число прогонов у систем может
    различаться): счётчики компании усредняются по прогонам системы, парность — по компаниям.
    ci_lo/ci_hi — 95% процентильный интервал парного кластерного бутстрепа;
    p_perm — двусторонний перестановочный тест смены знака по компаниям (обмен системами
    внутри компании); точный (2^n перестановок) при n ≤ 12, иначе Монте-Карло из n_boot
    случайных с поправкой p = (b + 1) / (m + 1).
    """
    runs_a, runs_b = _as_runs(evals_a), _as_runs(evals_b)
    a = {e.company_id for e in runs_a[0]}
    b = {e.company_id for e in runs_b[0]}
    if a != b:
        raise ValueError("сравнение парное: наборы компаний систем должны совпадать")
    ids = sorted(a)
    n = len(ids)
    if n == 0:
        return {"diff": math.nan, "ci_lo": math.nan, "ci_hi": math.nan, "p_perm": math.nan,
                "n_companies": 0}  # fmt: skip
    sa = _run_mean_matrix(runs_a, ids)
    sb = _run_mean_matrix(runs_b, ids)
    diff = float(_metric(sa.sum(axis=0), metric) - _metric(sb.sum(axis=0), metric))

    rng = np.random.default_rng(seed)
    w = _resample_weights(n, n_boot, rng)
    ci_lo, ci_hi = _percentile_ci(_metric(w @ sa, metric) - _metric(w @ sb, metric), 0.95)

    exact = n <= 12
    if exact:
        signs = np.array(list(product((0.0, 1.0), repeat=n)))
    else:
        signs = rng.integers(0, 2, size=(n_boot, n)).astype(float)
    # signs = 1 — системы компании меняются местами
    perm_a = (1 - signs) @ sa + signs @ sb
    perm_b = signs @ sa + (1 - signs) @ sb
    d = _metric(perm_a, metric) - _metric(perm_b, metric)
    if math.isnan(diff):
        p = math.nan
    else:
        d = d[~np.isnan(d)]
        hits = int(np.sum(np.abs(d) >= abs(diff) - 1e-12))
        if not d.size:
            p = math.nan
        elif exact:  # тождественная перестановка входит в перебор
            p = hits / d.size
        else:  # Монте-Карло: учитываем наблюдаемую разметку, p > 0
            p = (hits + 1) / (d.size + 1)
    return {"diff": diff, "ci_lo": ci_lo, "ci_hi": ci_hi, "p_perm": p, "n_companies": n}


def wilson_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Интервал Уилсона для доли k/n."""
    if n <= 0:
        return (math.nan, math.nan)
    z = NormalDist().inv_cdf(1.0 - (1.0 - level) / 2.0)
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, center - half), min(1.0, center + half))


def pass_k(evals_by_run: list[list[CompanyEval]]) -> float:
    """pass^k: доля семейств-флагов эталона, найденных во всех k прогонах.

    Найдено — по тому же правилу, что в recall флагов: у семейства есть флаг системы и нет
    ни одного SUPPORTED.
    """
    if not evals_by_run:
        return math.nan
    runs = [{e.company_id: e for e in run} for run in evals_by_run]
    total = stable = 0
    for cid, ev in runs[0].items():
        fam = ev.families
        flag_ids = set(fam.loc[fam["gold_flag"].astype(bool), "family_id"])
        total += len(flag_ids)
        ok = flag_ids
        for r in runs:
            if cid not in r:
                ok = set()
                break
            f = r[cid].families
            found = f["pred_flag"].astype(bool) & ~f["pred_supported"].astype(bool)
            ok = ok & set(f.loc[found, "family_id"])
        stable += len(ok)
    return stable / total if total else math.nan
