"""HTTP API сервиса (FastAPI). Контракт — дизайн-документ, 4.1 и 4.7.

Прогон сделки занимает минуты (LLM), поэтому API асинхронный: `POST /v1/deals` кладёт задачу
в очередь и сразу отвечает 202 с id сделки; результат забирается по `GET /v1/deals/{id}`
и `/registry`, `/report`. Перепроверка одного утверждения (FR6) идёт без LLM и отвечает
синхронно. Всё состояние — в `DealStore` на диске, поэтому API можно запускать в нескольких
процессах, а воркеры — отдельно.
"""

from __future__ import annotations

import contextlib
import csv
import fcntl
import io
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import requests
from fastapi import (
    Body,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import PlainTextResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest, multiprocess

from dd_verifier.metrics.core import DataRoom
from dd_verifier.service import metrics as m
from dd_verifier.service.engine import Engine, load_deal_inputs
from dd_verifier.service.report import render_report
from dd_verifier.service.settings import Settings, load_settings
from dd_verifier.service.store import FINAL, DealStore, InputError, append_jsonl, now
from dd_verifier.service.worker import Worker

log = logging.getLogger("dd_verifier.api")
COMPANY_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
RECHECK_FIELDS = (
    "claim_type",
    "metric_id",
    "claimed_value",
    "unit",
    "qualifier",
    "period_start",
    "period_end",
    "verdict",
)


class DataRoomCache:
    """LRU загруженных data room для перепроверок: не читать CSV на каждый запрос."""

    def __init__(self, size: int = 8) -> None:
        self.size = size
        self._data: OrderedDict[str, tuple[DataRoom, str | None]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, deal_id: str, input_dir: Path) -> tuple[DataRoom, str | None]:
        with self._lock:
            if deal_id in self._data:
                self._data.move_to_end(deal_id)
                return self._data[deal_id]
        value = load_deal_inputs(input_dir)
        with self._lock:
            self._data[deal_id] = value
            while len(self._data) > self.size:
                self._data.popitem(last=False)
        return value


@contextlib.contextmanager
def deal_lock(path: Path) -> Iterator[None]:
    """Межпроцессная блокировка сделки на время правки реестра."""
    with path.open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def create_app(settings: Settings | None = None, embedded_worker: bool = False) -> FastAPI:
    settings = settings or load_settings()
    store = DealStore(settings)
    engine = Engine(settings)
    dr_cache = DataRoomCache()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        stop = threading.Event()
        thread = None
        if embedded_worker:
            worker = Worker(settings, store, engine)
            thread = threading.Thread(target=worker.serve, args=(stop,), daemon=True)
            thread.start()
        yield
        stop.set()
        if thread is not None:
            thread.join(timeout=5)

    app = FastAPI(
        title="DD Verifier",
        version="0.4.0",
        description="Проверка количественных утверждений стартапа по data room (MVP, ДЗ №4).",
        lifespan=lifespan,
    )
    app.state.settings, app.state.store, app.state.engine = settings, store, engine

    @app.middleware("http")
    async def observe(request: Request, call_next):
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            m.HTTP_REQUESTS.labels(request.method, path, str(status)).inc()
            m.HTTP_LATENCY.labels(request.method, path).observe(time.perf_counter() - t0)

    def auth(
        authorization: str | None = Header(default=None),
        x_analyst: str | None = Header(default=None),
    ) -> str:
        """Bearer-токен (если задан в настройках); X-Analyst — кто действует, для аудита."""
        if settings.api_token and authorization != f"Bearer {settings.api_token}":
            raise HTTPException(401, "нужен заголовок Authorization: Bearer <token>")
        return (x_analyst or "anonymous")[:64]

    def get_deal(deal_id: str) -> dict[str, Any]:
        try:
            return store.get(deal_id)
        except KeyError:
            raise HTTPException(404, f"сделка {deal_id} не найдена") from None

    def finished(deal_id: str) -> dict[str, Any]:
        deal = get_deal(deal_id)
        if deal["status"] not in FINAL or deal["status"] == "failed":
            raise HTTPException(409, f"сделка в статусе {deal['status']}: реестра ещё нет")
        return deal

    # --- служебные ----------------------------------------------------------------------------

    @app.get("/health", tags=["ops"])
    def health() -> dict[str, str]:
        """Liveness: процесс жив."""
        return {"status": "ok"}

    @app.get("/ready", tags=["ops"])
    def ready(response: Response) -> dict[str, Any]:
        """Readiness: хранилище доступно, онтология и few-shot загружены, LLM-бэкенд отвечает."""
        checks: dict[str, Any] = {}
        probe = settings.workdir / ".ready"
        try:
            probe.write_text(str(now()))
            checks["storage"] = True
        except OSError:
            checks["storage"] = False
        checks["ontology"] = bool(engine.metric_ids)
        checks["fewshot"] = len(engine.fewshot_pool) > 0
        mcfg = settings.model_config()
        if mcfg.get("backend") == "ollama":
            try:
                r = requests.get(f"{settings.ollama_host}/api/tags", timeout=2)
                checks["llm"] = r.ok
            except requests.RequestException:
                checks["llm"] = False
        else:
            checks["llm"] = "replay"
        ok = all(v is not False for v in checks.values())
        response.status_code = 200 if ok else 503
        return {"ready": ok, "checks": checks, "model": settings.model, **store.queue_depth()}

    @app.get("/metrics", tags=["ops"], include_in_schema=False)
    def metrics() -> Response:
        for state, n in store.queue_depth().items():
            m.QUEUE_DEPTH.labels(state).set(n)
        registry = None
        if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
            # API в нескольких процессах uvicorn: метрики всех процессов из общего каталога
            registry = CollectorRegistry()
            multiprocess.MultiProcessCollector(registry)
        data = generate_latest(registry) if registry else generate_latest()
        return Response(data, media_type=CONTENT_TYPE_LATEST)

    # --- сделки -------------------------------------------------------------------------------

    @app.post("/v1/deals", status_code=202, tags=["deals"])
    async def submit_deal(
        response: Response,
        file: UploadFile = File(..., description="zip: documents/*.md + invoices.csv, ..."),
        company_id: str = Form(..., description="идентификатор компании, [A-Za-z0-9_.-]"),
        model: str | None = Form(default=None),
        user: str = Depends(auth),
    ) -> dict[str, Any]:
        """Принять data room сделки и поставить прогон в очередь (202)."""
        if not COMPANY_RE.match(company_id):
            raise HTTPException(422, "company_id: 1–64 символа [A-Za-z0-9_.-]")
        model = model or settings.model
        if model not in settings.models:
            raise HTTPException(422, f"модель {model!r} не разрешена: {sorted(settings.models)}")
        limit = int(settings.max_upload_mb * 2**20)
        payload = await file.read(limit + 1)
        if len(payload) > limit:
            raise HTTPException(413, f"архив больше {settings.max_upload_mb:g} МБ")
        try:
            deal, created = store.create(payload, company_id, model, settings.pipeline, user)
        except InputError as exc:
            raise HTTPException(422, str(exc)) from None
        m.DEALS_SUBMITTED.labels(str(created).lower()).inc()
        if not created:
            response.status_code = 200
        return _with_links(deal)

    @app.get("/v1/deals", tags=["deals"])
    def list_deals(limit: int = 50, _: str = Depends(auth)) -> list[dict[str, Any]]:
        return [_with_links(d) for d in store.list_deals(limit)]

    @app.get("/v1/deals/{deal_id}", tags=["deals"])
    def deal_status(deal_id: str, _: str = Depends(auth)) -> dict[str, Any]:
        return _with_links(get_deal(deal_id))

    @app.get("/v1/deals/{deal_id}/registry", tags=["deals"])
    def registry(
        deal_id: str,
        fmt: str = Query(default="json", alias="format", pattern="^(json|csv)$"),
        verdict: str | None = None,
        _: str = Depends(auth),
    ):
        """Реестр утверждений (JSON или CSV); `verdict` — фильтр."""
        finished(deal_id)
        rows = store.registry(deal_id)
        if verdict:
            rows = [r for r in rows if r["verdict"] == verdict]
        if fmt == "csv":
            return PlainTextResponse(_to_csv(rows), media_type="text/csv")
        return rows

    @app.get("/v1/deals/{deal_id}/report", tags=["deals"], response_class=PlainTextResponse)
    def report(deal_id: str, _: str = Depends(auth)) -> PlainTextResponse:
        finished(deal_id)
        text = (store.deal_dir(deal_id) / "report.md").read_text(encoding="utf-8")
        return PlainTextResponse(text, media_type="text/markdown; charset=utf-8")

    @app.post("/v1/deals/{deal_id}/claims/{claim_id}/recheck", tags=["analyst"])
    def recheck(
        deal_id: str,
        claim_id: str,
        body: dict[str, Any] = Body(
            default_factory=dict,
            examples=[{"period_end": "2025-11", "metric_id": "arr", "comment": "период из CFO"}],
        ),
        user: str = Depends(auth),
    ) -> dict[str, Any]:
        """FR6: правка параметров расчёта аналитиком и перепроверка утверждения (без LLM)."""
        finished(deal_id)
        overrides = {k: body[k] for k in RECHECK_FIELDS if k in body}
        unknown = set(body) - set(RECHECK_FIELDS) - {"comment"}
        if unknown:
            raise HTTPException(422, f"неизвестные поля: {sorted(unknown)}")
        ddir = store.deal_dir(deal_id)
        dr, memo = dr_cache.get(deal_id, ddir / "input")
        with deal_lock(ddir / ".lock"):
            rows = store.registry(deal_id)
            idx = next((i for i, r in enumerate(rows) if r["claim_id"] == claim_id), None)
            if idx is None:
                raise HTTPException(404, f"утверждение {claim_id} не найдено")
            try:
                new = engine.recheck(dr, memo, rows[idx], overrides)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None
            edit = {
                "ts": now(),
                "user": user,
                "claim_id": claim_id,
                "overrides": overrides,
                "comment": body.get("comment"),
                "before": {k: rows[idx].get(k) for k in (*RECHECK_FIELDS, "computed_value")},
                "after": {k: new.get(k) for k in (*RECHECK_FIELDS, "computed_value")},
            }
            rows[idx] = new
            store.save_registry(deal_id, rows)
            append_jsonl(ddir / "edits.jsonl", edit)
            deal = store.get(deal_id)
            (ddir / "report.md").write_text(render_report(deal, rows), encoding="utf-8")
        store.event(deal_id, "recheck", user=user, claim_id=claim_id)
        m.RECHECKS.inc()
        return new

    @app.get("/v1/deals/{deal_id}/edits", tags=["analyst"])
    def edits(deal_id: str, _: str = Depends(auth)) -> list[dict[str, Any]]:
        get_deal(deal_id)
        path = store.deal_dir(deal_id) / "edits.jsonl"
        if not path.exists():
            return []
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]

    return app


def _with_links(deal: dict[str, Any]) -> dict[str, Any]:
    base = f"/v1/deals/{deal['deal_id']}"
    return {
        **deal,
        "links": {"self": base, "registry": f"{base}/registry", "report": f"{base}/report"},
    }


def _to_csv(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    buf = io.StringIO()
    keys = list(dict.fromkeys(k for r in rows for k in r))
    writer = csv.DictWriter(buf, fieldnames=keys, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        flat = {
            k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in r.items()
        }
        writer.writerow(flat)
    return buf.getvalue()
