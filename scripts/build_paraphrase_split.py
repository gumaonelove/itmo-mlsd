"""Собрать стресс-сплит `dev_paraphrase`: те же dev-компании и данные, другие формулировки.

Документы dev рендерятся из шаблонов генератора, и правила B0 настроены на тех же формулировках.
Чтобы измерить перенос на незнакомый текст, дек и пресс-релизы каждой dev-компании переписаны
другим «автором» (LLM без доступа к коду систем) с сохранением фактов: числа, периоды,
квантификаторы, метрики и имена клиентов те же, меняются слова и построение фраз.
Переписанные документы и соответствие «claim_id → новая цитата» лежат в
`data/reference/paraphrase/<company>/`; таблицы, меморандум CFO и эталон берутся из
`data/synthetic/dev/<company>/`. В эталоне меняется только поле `quote`.

Скрипт проверяет: каждая новая цитата — точная подстрока документа, стоит на том же слайде или
в том же абзаце, что в эталоне, и совпадает с единицей извлечения (пункт слайда или предложение).

    uv run python scripts/build_paraphrase_split.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

from dd_verifier.pipeline.preprocess import iter_blocks, locate_quote

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "reference" / "paraphrase"
DEV = ROOT / "data" / "synthetic" / "dev"
OUT = ROOT / "data" / "synthetic" / "dev_paraphrase"
TABLES = ["customers.csv", "invoices.csv", "fx_rates.csv", "cohorts.xlsx"]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_company(src: Path) -> list[str]:
    """Собрать каталог компании; вернуть список нарушений."""
    name = src.name
    dev, out = DEV / name, OUT / name
    if out.exists():
        shutil.rmtree(out)
    (out / "documents").mkdir(parents=True)
    (out / "gold").mkdir()
    for table in TABLES:
        shutil.copy(dev / table, out / table)
    shutil.copy(dev / "documents" / "cfo_memo.md", out / "documents" / "cfo_memo.md")
    shutil.copy(dev / "gold" / "truth_monthly.csv", out / "gold" / "truth_monthly.csv")
    docs = {}
    for doc in sorted((src / "documents").glob("*.md")):
        shutil.copy(doc, out / "documents" / doc.name)
        docs[doc.name] = doc.read_text(encoding="utf-8")

    quotes = json.loads((src / "quotes.json").read_text(encoding="utf-8"))
    problems, rows = [], []
    for line in (dev / "gold" / "claims.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cid = row["claim_id"]
        if cid not in quotes:
            problems.append(f"{cid}: нет новой цитаты")
            continue
        new = quotes[cid]
        text = docs.get(row["doc"], "")
        if new == row["quote"]:
            problems.append(f"{cid}: цитата не изменилась")
        if new not in text:
            problems.append(f"{cid}: цитата не подстрока {row['doc']}")
        elif locate_quote(row["doc"], text, new) != row["location"]:
            problems.append(f"{cid}: другое место: {locate_quote(row['doc'], text, new)}")
        elif new not in {b.text for b in iter_blocks(row["doc"], text)}:
            problems.append(f"{cid}: цитата не совпадает с пунктом или предложением")
        row["quote"] = new
        rows.append(row)
    (out / "gold" / "claims.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    manifest = json.loads((dev / "manifest.json").read_text(encoding="utf-8"))
    manifest["split"] = "dev_paraphrase"
    manifest["files"] = {
        str(p.relative_to(out)): _sha(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return problems


def main() -> int:
    if not DEV.exists():
        print("нет data/synthetic/dev: сначала запустите генератор (python -m dd_verifier.synth)")
        return 2
    failed = 0
    for src in sorted(p for p in SOURCE.iterdir() if p.is_dir()):
        problems = build_company(src)
        failed += len(problems)
        print(f"{src.name}: {'OK' if not problems else '; '.join(problems)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
