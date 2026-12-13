"""CLI сервиса инференса.

    uv run python -m dd_verifier.service all                 # API + встроенный воркер, :8000
    uv run python -m dd_verifier.service api --workers 4     # только API (uvicorn, 4 процесса)
    uv run python -m dd_verifier.service worker              # только воркер (метрики на :9101)
    uv run python -m dd_verifier.service verify DIR --out registry.json   # офлайн, без HTTP
    uv run python -m dd_verifier.service pack DIR deal.zip   # data room → zip для POST /v1/deals

Настройки — `configs/service.yaml` и переменные окружения `DDV_*` (см. settings.py).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import zipfile
from pathlib import Path

from dd_verifier.service.settings import load_settings
from dd_verifier.service.store import EVAL_ONLY


def pack(src: Path, out: Path) -> Path:
    """Zip каталога компании без эталона (`gold/`, `manifest.json`)."""
    src = Path(src)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src.rglob("*")):
            rel = p.relative_to(src)
            if p.is_dir() or rel.parts[0] in EVAL_ONLY or p.name.startswith("."):
                continue
            zf.write(p, Path(src.name) / rel)
    return out


def _serve(app_target: str, host: str, port: int, workers: int, factory: bool = True) -> None:
    import uvicorn

    if workers > 1 and "PROMETHEUS_MULTIPROC_DIR" not in os.environ:
        # метрики нескольких процессов uvicorn собираются через общий каталог prometheus_client
        os.environ["PROMETHEUS_MULTIPROC_DIR"] = tempfile.mkdtemp(prefix="ddv_prom_")

    uvicorn.run(
        app_target,
        host=host,
        port=port,
        workers=workers,
        factory=factory,
        log_level=os.environ.get("DDV_LOG_LEVEL", "warning"),
        access_log=False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dd_verifier.service")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("api", "all"):
        p = sub.add_parser(name)
        p.add_argument("--host", default=os.environ.get("DDV_HOST", "127.0.0.1"))
        p.add_argument("--port", type=int, default=int(os.environ.get("DDV_PORT", "8000")))
        p.add_argument("--workers", type=int, default=1, help="процессов uvicorn (только api)")
    pw = sub.add_parser("worker")
    pw.add_argument("--concurrency", type=int, default=None)
    pw.add_argument("--metrics-port", type=int, default=9101, help="0 — не поднимать")
    pv = sub.add_parser("verify")
    pv.add_argument("company_dir", type=Path)
    pv.add_argument("--company-id", default=None)
    pv.add_argument("--model", default=None)
    pv.add_argument("--out", type=Path, default=None, help="реестр JSON (по умолчанию stdout)")
    pv.add_argument("--report", type=Path, default=None, help="отчёт Markdown")
    pp = sub.add_parser("pack")
    pp.add_argument("company_dir", type=Path)
    pp.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    if args.cmd == "api":
        _serve("dd_verifier.service.asgi:api_app", args.host, args.port, args.workers)
    elif args.cmd == "all":
        _serve("dd_verifier.service.asgi:all_app", args.host, args.port, 1)
    elif args.cmd == "worker":
        from prometheus_client import start_http_server

        from dd_verifier.service.worker import Worker

        settings = load_settings()
        if args.metrics_port:
            start_http_server(args.metrics_port)
        Worker(settings, concurrency=args.concurrency).serve()
    elif args.cmd == "verify":
        from dd_verifier.service.engine import Engine
        from dd_verifier.service.report import render_report
        from dd_verifier.service.store import unpack_data_room

        settings = load_settings()
        src = args.company_dir.resolve()
        company_id = args.company_id or src.name
        with tempfile.TemporaryDirectory(prefix="ddv_verify_") as tmp:
            # тот же путь, что у сервиса: zip → проверка входа → прогон (эталон отбрасывается)
            zpath = pack(src, Path(tmp) / "deal.zip")
            warnings = unpack_data_room(zpath.read_bytes(), Path(tmp) / "input", settings)
            rows, stats, run_warn = Engine(settings).run_deal(
                Path(tmp) / "input", company_id, args.model
            )
        deal = {
            "deal_id": "local",
            "company_id": company_id,
            "model": args.model or settings.model,
            "status": "partial" if run_warn else "done",
            "warnings": warnings + run_warn,
            "stats": stats,
        }
        text = json.dumps(rows, ensure_ascii=False, indent=2, default=str)
        if args.out:
            args.out.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text + "\n")
        if args.report:
            args.report.write_text(render_report(deal, rows), encoding="utf-8")
        print(json.dumps({"status": deal["status"], **stats}, ensure_ascii=False), file=sys.stderr)
    elif args.cmd == "pack":
        print(pack(args.company_dir, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
