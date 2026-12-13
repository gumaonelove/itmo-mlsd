"""CLI экспериментов этапа 2.

    uv run python -m dd_verifier.experiments run                # все конфигурации
    uv run python -m dd_verifier.experiments run --only b0 mvp_fs3
    uv run python -m dd_verifier.experiments run --replay-only  # только кэш ответов LLM
    uv run python -m dd_verifier.experiments import-responses   # ответы из <pending-dir>/responses/

`run` печатает метрики, а при полном наборе ответов пишет отчёт в reports/experiments/.
Если каких-то ответов LLM в кэше нет (режим replay), запросы выгружаются в --pending-dir,
каталог ответов <pending-dir>/responses/ при этом очищается. Запросы к локальной модели
(backend ollama) во внешний пакет не выгружаются: их досчитывает запуск без --replay-only.
Реестр experiments/registry.jsonl обновляется только при полном наборе конфигураций
и отчёте в каталоге по умолчанию; иначе реестр пишется рядом с отчётом.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dd_verifier.evaluation import aggregate
from dd_verifier.experiments.report import write_report
from dd_verifier.experiments.runner import ROOT, load_config, run_experiment
from dd_verifier.pipeline.llm import export_requests, import_responses

DEFAULT_PENDING_DIR = ROOT / "outputs" / "pending"
DEFAULT_REPORT_DIR = ROOT / "reports" / "experiments"
REGISTRY = ROOT / "experiments" / "registry.jsonl"
SHOWN = ("flag_recall", "flag_precision", "critical_error_rate", "value_accuracy", "expected_cost")


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    names = args.only or list(cfg["experiments"])
    replay_models = {
        m for m, c in (cfg.get("models") or {}).items() if c.get("backend") == "replay"
    }
    results, pending, local_missing = {}, [], False
    for name in names:
        res = run_experiment(name, cfg, replay_only=args.replay_only)
        if res.pending:
            if res.model in replay_models:
                pending += [(res.model, req) for req in res.pending.values()]
                print(f"{name}: нет {len(res.pending)} ответов LLM")
            else:
                local_missing = True
                print(
                    f"{name}: нет {len(res.pending)} ответов локальной модели {res.model} в кэше; "
                    "нужен запуск без --replay-only (с поднятым Ollama)"
                )
            continue
        results[name] = res
        m = aggregate(res.runs[0].evals)
        shown = "  ".join(f"{k}={m.get(k, float('nan')):.3f}" for k in SHOWN)
        print(f"{name}: {shown}  ({len(res.runs)} прогон.)")
        dump = ROOT / "outputs" / "experiments" / name
        dump.mkdir(parents=True, exist_ok=True)
        for r in res.runs:
            rows = [p.to_dict() for preds in r.preds.values() for p in preds]
            (dump / f"run{r.run}.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8"
            )
    if pending:
        index = export_requests(pending, Path(args.pending_dir))
        print(
            f"Отложенных запросов: {len(index)} → {args.pending_dir}; ответы класть в "
            f"{Path(args.pending_dir) / 'responses'}. Отчёт не пишется."
        )
        return 3
    if local_missing:
        print("Отчёт не пишется: не хватает ответов локальной модели.")
        return 3
    if not args.no_report:
        report_dir = Path(args.report_dir)
        full = not args.only and report_dir.resolve() == DEFAULT_REPORT_DIR.resolve()
        registry = REGISTRY if full else report_dir / "registry.jsonl"
        path = write_report(results, cfg, report_dir, registry_path=registry)
        print(f"Отчёт: {path}")
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    responses = Path(args.responses_dir) if args.responses_dir else None
    counts = import_responses(Path(args.pending_dir) / "index.json", responses)
    print(", ".join(f"{k}: {v}" for k, v in counts.items()))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="dd_verifier.experiments", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="прогнать конфигурации и написать отчёт")
    run.add_argument("--config", default=None)
    run.add_argument("--only", nargs="*")
    run.add_argument("--replay-only", action="store_true", help="не обращаться к моделям")
    run.add_argument("--pending-dir", default=str(DEFAULT_PENDING_DIR))
    run.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    run.add_argument("--no-report", action="store_true")
    run.set_defaults(func=cmd_run)
    imp = sub.add_parser("import-responses", help="загрузить ответы внешней модели в кэш")
    imp.add_argument("--pending-dir", default=str(DEFAULT_PENDING_DIR))
    imp.add_argument("--responses-dir", default=None, help="по умолчанию <pending-dir>/responses")
    imp.set_defaults(func=cmd_import)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
