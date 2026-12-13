"""Качество реестров, полученных сервисом в сценарии C, против эталона dev (как в ДЗ №3).

Сценарий C гоняет dev-компании через сервис с настоящими вызовами модели. Этот скрипт берёт
реестры из рабочего каталога сервиса и считает те же метрики, что раннер экспериментов:
recall и precision флагов, critical error rate, точность значений. Эталон читается только здесь.

    uv run python loadtest/eval_registries.py WORKDIR [...] --out reports/load/c_quality.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dd_verifier.data import load_claims, load_documents
from dd_verifier.evaluation import aggregate, evaluate_company
from dd_verifier.pipeline.schema import Prediction

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data" / "synthetic" / "dev"
SHOWN = ("flag_recall", "flag_precision", "critical_error_rate", "value_accuracy", "expected_cost")


def evaluate_workdir(workdir: Path) -> dict:
    evals, models = [], set()
    for deal_dir in sorted((workdir / "deals").iterdir()):
        deal_file = deal_dir / "deal.json"
        if not deal_file.exists() or not (deal_dir / "registry.json").exists():
            continue
        deal = json.loads(deal_file.read_text())
        company = DEV / deal["company_id"]
        rows = json.loads((deal_dir / "registry.json").read_text())
        preds = [Prediction.from_dict(r) for r in rows]
        evals.append(evaluate_company(preds, load_claims(company), load_documents(company)))
        models.add(deal["model"])
    m = aggregate(evals)
    return {"workdir": workdir.name, "models": sorted(models), "companies": len(evals)} | {
        k: round(m[k], 3) for k in SHOWN
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("workdirs", nargs="+", type=Path)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    results = [evaluate_workdir(w) for w in args.workdirs]
    for r in results:
        print(json.dumps(r, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
