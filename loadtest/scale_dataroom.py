"""Сценарий D (дизайн-документ 4.3, этап 5): прогон сделки на data room до 10⁶ строк инвойсов.

Data room Tallybird (9 539 инвойсов, 689 клиентов) размножается в k копий: у каждой копии свои
customer_id и invoice_id, документы те же. Абсолютные значения метрик растут в k раз, доли и
рост не меняются — для замера времени и памяти этого достаточно (вердикты не сравниваются).
Каждый масштаб прогоняется в отдельном процессе, чтобы пик памяти (maxrss) был честным.

    uv run python loadtest/scale_dataroom.py --factors 1 10 30 105 --out reports/load/d_scale.json
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "synthetic" / "dev" / "tallybird"


def build(dest: Path, k: int) -> int:
    """Масштабированная копия data room в `dest`; вернуть число строк инвойсов."""
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SRC / "documents", dest / "documents")
    shutil.copy(SRC / "fx_rates.csv", dest / "fx_rates.csv")
    inv = pd.read_csv(SRC / "invoices.csv", dtype=str, keep_default_na=False)
    cus = pd.read_csv(SRC / "customers.csv", dtype=str, keep_default_na=False)
    invs, cuss = [], []
    for i in range(k):
        a, c = inv.copy(), cus.copy()
        a["invoice_id"] = a["invoice_id"] + f"-{i}"
        a["customer_id"] = a["customer_id"].where(
            a["customer_id"] == "", a["customer_id"] + f"-{i}"
        )
        c["customer_id"] = c["customer_id"] + f"-{i}"
        c["customer_name"] = c["customer_name"] + ("" if i == 0 else f" {i}")
        invs.append(a)
        cuss.append(c)
    big = pd.concat(invs, ignore_index=True)
    big.to_csv(dest / "invoices.csv", index=False)
    pd.concat(cuss, ignore_index=True).to_csv(dest / "customers.csv", index=False)
    return len(big)


def run_one(d: Path, k: int, rows: int) -> dict:
    """Замер в текущем процессе: загрузка data room и полный прогон сделки (replay)."""
    sys.path.insert(0, str(ROOT / "src"))
    from dd_verifier.data import load_data_room
    from dd_verifier.service.engine import Engine
    from dd_verifier.service.settings import load_settings

    size_mb = (d / "invoices.csv").stat().st_size / 2**20
    t0 = time.perf_counter()
    dr = load_data_room(d)
    _ = dr.ledger
    t_load = time.perf_counter() - t0
    del dr
    engine = Engine(load_settings())
    t0 = time.perf_counter()
    registry, stats, warnings = engine.run_deal(d, "tallybird")
    t_run = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / 2**20 if sys.platform == "darwin" else rss / 2**10
    return {
        "factor": k,
        "invoice_rows": rows,
        "invoices_csv_mb": round(size_mb, 1),
        "load_seconds": round(t_load, 2),
        "deal_seconds": round(t_run, 2),
        "per_claim_seconds": round(t_run / max(1, len(registry)), 3),
        "claims": len(registry),
        "peak_rss_mb": round(rss_mb),
        "llm_pending": stats["llm_pending"],
        "warnings": warnings,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--factors", type=int, nargs="+", default=[1, 10, 30, 105])
    p.add_argument("--out", default=None)
    p.add_argument("--one", nargs=3, default=None, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.one is not None:
        d, k, rows = args.one
        print(json.dumps(run_one(Path(d), int(k), int(rows))))
        return
    results = []
    for k in args.factors:
        # данные строит родительский процесс, замер — дочерний: в maxrss только сам прогон
        with tempfile.TemporaryDirectory(prefix="ddv_scale_") as tmp:
            d = Path(tmp) / "tallybird"
            rows = build(d, k)
            out = subprocess.run(
                [sys.executable, __file__, "--one", str(d), str(k), str(rows)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        res = json.loads(out.strip().splitlines()[-1])
        print(json.dumps(res, ensure_ascii=False))
        results.append(res)
    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
