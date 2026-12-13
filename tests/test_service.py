"""Сервис инференса: API, очередь и воркер, перепроверка (FR6), проверки входа, бюджет."""

from __future__ import annotations

import io
import json
import os
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dd_verifier.pipeline.llm import CachedClient
from dd_verifier.service.__main__ import pack
from dd_verifier.service.app import create_app
from dd_verifier.service.engine import Engine
from dd_verifier.service.settings import load_settings
from dd_verifier.service.store import DealStore, InputError, unpack_data_room
from dd_verifier.service.worker import Worker
from dd_verifier.synth.generator import generate
from test_mvp import FakeLLM

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "synth.yaml"


class FakeBackend:
    """Бэкенд с ответами FakeLLM из test_mvp; `calls` — число реальных вызовов."""

    def __init__(self, none_tags=()):
        self.llm = FakeLLM(none_tags)
        self.calls = 0

    def generate(self, model, req):
        self.calls += 1
        resp = self.llm.complete(req)
        if resp is None:
            raise RuntimeError("модель недоступна")
        return resp, {"input_tokens": 1000, "output_tokens": 100, "seconds": 0.01}


@pytest.fixture(scope="module")
def dev_root(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("synthetic_service")
    generate(CONFIG, out, only=["pantrio", "routelane"])
    return out / "dev"


@pytest.fixture(scope="module")
def deal_zip(dev_root, tmp_path_factory) -> bytes:
    path = tmp_path_factory.mktemp("zip") / "pantrio.zip"
    return pack(dev_root / "pantrio", path).read_bytes()


@pytest.fixture
def settings(tmp_path, dev_root):
    return load_settings(
        workdir=tmp_path / "svc",
        fewshot_root=dev_root,
        llm_cache_dir=tmp_path / "cache",
        model="fake",
        models={"fake": {"backend": "replay"}, "other": {"backend": "replay"}},
        poll_interval=0.01,
    )


def _engine(settings, backend=None) -> Engine:
    engine = Engine(settings)
    backend = backend or FakeBackend()

    def client(model):
        return CachedClient(model=model, backend=backend, cache_dir=settings.llm_cache_dir)

    engine._client = client
    return engine


@pytest.fixture
def svc(settings):
    """(клиент API, воркер) с общим хранилищем и фейковой моделью."""
    engine = _engine(settings)
    app = create_app(settings)
    store = app.state.store
    worker = Worker(settings, store, engine)
    return TestClient(app), worker


def _submit(client, payload, company="pantrio", **headers):
    files = {"file": ("deal.zip", payload, "application/zip")}
    return client.post(
        "/v1/deals", files=files, data={"company_id": company}, headers=headers or None
    )


# --- полный цикл --------------------------------------------------------------------------------


def test_submit_process_and_fetch(svc, deal_zip):
    client, worker = svc
    r = _submit(client, deal_zip)
    assert r.status_code == 202
    deal = r.json()
    assert deal["status"] == "queued" and deal["links"]["registry"].endswith("/registry")
    deal_id = deal["deal_id"]

    assert client.get(f"/v1/deals/{deal_id}/registry").status_code == 409  # ещё в очереди
    assert worker.run_once() == deal_id
    assert worker.run_once() is None  # очередь пуста

    status = client.get(f"/v1/deals/{deal_id}").json()
    assert status["status"] == "done", status
    assert status["stats"]["n_claims"] > 0 and status["stats"]["llm_pending"] == 0

    rows = client.get(f"/v1/deals/{deal_id}/registry").json()
    assert [r["claim_id"] for r in rows] == [f"c{i:03d}" for i in range(1, len(rows) + 1)]
    assert {r["company_id"] for r in rows} == {"pantrio"}
    by_quote = {r["quote"]: r for r in rows}
    assert by_quote["ARR grew 3x in 2025"]["verdict"] == "EXAGGERATED"

    flags = client.get(f"/v1/deals/{deal_id}/registry", params={"verdict": "EXAGGERATED"}).json()
    assert flags and all(r["verdict"] == "EXAGGERATED" for r in flags)
    csv_text = client.get(f"/v1/deals/{deal_id}/registry", params={"format": "csv"}).text
    assert csv_text.splitlines()[0].startswith("company_id,")

    report = client.get(f"/v1/deals/{deal_id}/report").text
    assert report.startswith("# Реестр утверждений: pantrio")
    assert "ARR grew 3x in 2025" in report and "Черновики вопросов" in report

    events = (Path(worker.store.deal_dir(deal_id)) / "events.jsonl").read_text().splitlines()
    assert [json.loads(e)["event"] for e in events] == ["submitted", "started", "finished"]


def test_resubmit_is_idempotent(svc, deal_zip):
    client, worker = svc
    first = _submit(client, deal_zip).json()
    again = _submit(client, deal_zip)
    assert again.status_code == 200 and again.json()["deal_id"] == first["deal_id"]
    assert worker.store.queue_depth() == {"pending": 1, "running": 0}


def test_deals_are_isolated(svc, deal_zip, dev_root, tmp_path):
    client, worker = svc
    other = pack(dev_root / "routelane", tmp_path / "r.zip").read_bytes()
    a = _submit(client, deal_zip).json()["deal_id"]
    b = _submit(client, other, company="routelane").json()["deal_id"]
    assert a != b
    worker.run_once(), worker.run_once()
    ra = client.get(f"/v1/deals/{a}/registry").json()
    rb = client.get(f"/v1/deals/{b}/registry").json()
    assert {r["company_id"] for r in ra} == {"pantrio"}
    # фейковая модель «извлекает» цитаты дека Pantrio: в документах Routelane их нет,
    # и проверка цитат кодом их отбрасывает — чужие утверждения в сделку не попадают
    assert all(r["company_id"] == "routelane" for r in rb)
    assert not {r["quote"] for r in ra} & {r["quote"] for r in rb}
    assert client.get(f"/v1/deals/{b}").json()["company_id"] == "routelane"


# --- FR6: перепроверка --------------------------------------------------------------------------


def test_recheck_recomputes_and_logs(svc, deal_zip):
    client, worker = svc
    deal_id = _submit(client, deal_zip).json()["deal_id"]
    worker.run_once()
    rows = client.get(f"/v1/deals/{deal_id}/registry").json()
    row = next(r for r in rows if r["quote"] == "ARR grew 3x in 2025")
    url = f"/v1/deals/{deal_id}/claims/{row['claim_id']}/recheck"

    # аналитик сужает период: рост за 2025-06..2025-12 — другое значение
    r = client.post(
        url,
        json={"period_start": "2025-06", "comment": "период из меморандума"},
        headers={"X-Analyst": "anna"},
    )
    assert r.status_code == 200, r.text
    new = r.json()
    assert new["edited"] is True and new["period_start"] == "2025-06"
    assert new["computed_value"] != row["computed_value"]

    # явный вердикт аналитика записывается рядом и не подменяет вердикт системы
    r = client.post(url, json={"verdict": "SUPPORTED"})
    assert r.json()["analyst_verdict"] == "SUPPORTED"
    assert r.json()["verdict"] == new["verdict"]

    edits = client.get(f"/v1/deals/{deal_id}/edits").json()
    assert [e["user"] for e in edits] == ["anna", "anonymous"]
    assert edits[0]["before"]["period_start"] == row["period_start"]
    saved = client.get(f"/v1/deals/{deal_id}/registry").json()
    assert next(r for r in saved if r["claim_id"] == row["claim_id"])["edited"] is True


@pytest.mark.parametrize(
    "body,code",
    [
        ({"metric_id": "ebitda"}, 422),
        ({"period_end": "2025-13"}, 422),
        ({"qualifier": "roughly"}, 422),
        ({"verdict": "MAYBE"}, 422),
        ({"hack": 1}, 422),
    ],
)
def test_recheck_validation(svc, deal_zip, body, code):
    client, worker = svc
    deal_id = _submit(client, deal_zip).json()["deal_id"]
    worker.run_once()
    assert client.post(f"/v1/deals/{deal_id}/claims/c001/recheck", json=body).status_code == code
    assert client.post(f"/v1/deals/{deal_id}/claims/c999/recheck", json={}).status_code == 404


# --- вход и безопасность ------------------------------------------------------------------------


def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_unpack_rejects_bad_archives(settings, tmp_path):
    ok_tables = dict.fromkeys(("invoices.csv", "customers.csv", "fx_rates.csv"), b"a,b\n")
    with pytest.raises(InputError, match="не zip"):
        unpack_data_room(b"not a zip", tmp_path / "a", settings)
    with pytest.raises(InputError, match="недопустимый путь"):
        unpack_data_room(_zip({"../evil.md": b"x", **ok_tables}), tmp_path / "b", settings)
    with pytest.raises(InputError, match="в data room нет"):
        unpack_data_room(_zip({"documents/deck.md": b"x"}), tmp_path / "c", settings)
    small = load_settings(workdir=tmp_path, max_files=2)
    with pytest.raises(InputError, match="больше 2 файлов"):
        unpack_data_room(_zip({"documents/deck.md": b"x", **ok_tables}), tmp_path / "d", small)


def test_unpack_drops_gold_and_strips_root(settings, tmp_path):
    files = {
        "acme/documents/deck.md": b"deck",
        "acme/gold/claims.jsonl": b"{}",
        "acme/manifest.json": b"{}",
        **{f"acme/{t}": b"a\n" for t in ("invoices.csv", "customers.csv", "fx_rates.csv")},
    }
    warnings = unpack_data_room(_zip(files), tmp_path / "in", settings)
    assert (tmp_path / "in" / "documents" / "deck.md").exists()
    assert not (tmp_path / "in" / "gold").exists()
    assert not (tmp_path / "in" / "manifest.json").exists()
    assert "отброшен gold" in warnings and any("меморандума" in w for w in warnings)


def test_submit_validation(svc, deal_zip):
    client, _ = svc
    assert _submit(client, b"junk").status_code == 422
    assert _submit(client, deal_zip, company="../x").status_code == 422
    files = {"file": ("d.zip", deal_zip, "application/zip")}
    r = client.post("/v1/deals", files=files, data={"company_id": "p", "model": "gpt-x"})
    assert r.status_code == 422
    assert client.get("/v1/deals/deadbeef").status_code == 404
    assert client.get("/v1/deals/..%2f..%2fetc").status_code == 404


def test_api_token(settings, deal_zip):
    settings.api_token = "s3cret"
    client = TestClient(create_app(settings))
    assert _submit(client, deal_zip).status_code == 401
    assert _submit(client, deal_zip, Authorization="Bearer s3cret").status_code == 202
    assert client.get("/health").status_code == 200  # служебные ручки без токена


def test_ops_endpoints(svc, deal_zip):
    client, worker = svc
    assert client.get("/health").json() == {"status": "ok"}
    ready = client.get("/ready")
    assert ready.status_code == 200 and ready.json()["checks"]["fewshot"] is True
    _submit(client, deal_zip)
    worker.run_once()
    text = client.get("/metrics").text
    assert "ddv_http_requests_total" in text and 'ddv_queue_depth{state="pending"}' in text


# --- сбои, повторы, бюджет ----------------------------------------------------------------------


def test_replay_miss_gives_partial(settings, deal_zip):
    store = DealStore(settings)
    deal, _ = store.create(deal_zip, "pantrio", "fake", settings.pipeline)
    engine = Engine(settings)  # настоящий replay без бэкенда, кэш пуст
    assert Worker(settings, store, engine).run_once() == deal["deal_id"]
    done = store.get(deal["deal_id"])
    assert done["status"] == "partial"
    assert any("нет" in w and "кэше" in w for w in done["warnings"])


def test_failure_is_retried_then_failed(settings, deal_zip):
    settings.max_attempts = 2
    store = DealStore(settings)
    deal_id = store.create(deal_zip, "pantrio", "fake", settings.pipeline)[0]["deal_id"]
    engine = _engine(settings)

    def boom(*a, **k):
        raise RuntimeError("OOM")

    engine.run_deal = boom
    worker = Worker(settings, store, engine)
    worker.run_once()
    assert store.get(deal_id)["status"] == "queued" and store.get(deal_id)["attempts"] == 1
    worker.run_once()
    final = store.get(deal_id)
    assert final["status"] == "failed" and "OOM" in final["error"]
    assert store.queue_depth() == {"pending": 0, "running": 0}
    # повторная отправка упавшей сделки ставит её в очередь заново
    again, created = store.create(deal_zip, "pantrio", "fake", settings.pipeline)
    assert created and again["status"] == "queued"


def test_stale_lease_is_requeued(settings, deal_zip):
    settings.lease_seconds = 1
    store = DealStore(settings)
    deal_id = store.create(deal_zip, "pantrio", "fake", settings.pipeline)[0]["deal_id"]
    assert store.claim() == deal_id  # воркер взял задачу и «умер»
    old = time.time() - 10
    os.utime(store.running_dir / deal_id, (old, old))
    assert store.requeue_stale() == [deal_id]
    assert store.claim() == deal_id


def test_long_wait_in_queue_is_not_a_stale_lease(settings, deal_zip):
    """Регрессия: rename сохранял mtime, и долго ждавшая задача уходила второму воркеру."""
    settings.lease_seconds = 1
    store = DealStore(settings)
    deal_id = store.create(deal_zip, "pantrio", "fake", settings.pipeline)[0]["deal_id"]
    old = time.time() - 600  # 10 минут в очереди
    os.utime(store.pending_dir / deal_id, (old, old))
    assert store.claim() == deal_id
    assert store.requeue_stale() == []
    assert store.queue_depth() == {"pending": 0, "running": 1}


def test_duplicate_task_of_finished_deal_is_skipped(settings, deal_zip):
    store = DealStore(settings)
    deal_id = store.create(deal_zip, "pantrio", "fake", settings.pipeline)[0]["deal_id"]
    backend = FakeBackend()
    worker = Worker(settings, store, _engine(settings, backend))
    worker.run_once()
    calls = backend.calls
    store.enqueue(deal_id)  # дубль задачи
    worker.run_once()
    assert backend.calls == calls and store.get(deal_id)["status"] == "done"
    events = (store.deal_dir(deal_id) / "events.jsonl").read_text()
    assert "duplicate_skipped" in events


def test_budget_ceiling_gives_partial(settings, deal_zip):
    settings.budget_usd = 0.001  # первый же вызов (1000 вх. токенов) превышает потолок
    store = DealStore(settings)
    deal_id = store.create(deal_zip, "pantrio", "fake", settings.pipeline)[0]["deal_id"]
    backend = FakeBackend()
    Worker(settings, store, _engine(settings, backend)).run_once()
    deal = store.get(deal_id)
    assert deal["status"] == "partial" and deal["stats"]["budget_exceeded"]
    assert backend.calls == 1


def test_embedded_worker_end_to_end(settings, deal_zip, monkeypatch):
    """Режим `all`: API и воркер в одном процессе, результат приходит без ручного run_once."""
    backend = FakeBackend()

    def client(self, model):
        return CachedClient(model=model, backend=backend, cache_dir=settings.llm_cache_dir)

    monkeypatch.setattr(Engine, "_client", client)
    with TestClient(create_app(settings, embedded_worker=True)) as api:
        deal_id = _submit(api, deal_zip).json()["deal_id"]
        for _ in range(500):
            if api.get(f"/v1/deals/{deal_id}").json()["status"] in ("done", "partial", "failed"):
                break
            time.sleep(0.02)
        assert api.get(f"/v1/deals/{deal_id}").json()["status"] == "done"


# --- OpenAI-совместимый бэкенд (DeepSeek) без сети -----------------------------------------------


class _Resp:
    def __init__(self, status, content="", usage=None):
        self.status_code = status
        self._body = {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": usage or {"prompt_tokens": 100, "completion_tokens": 10},
        }

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def json(self):
        return self._body


def test_openai_compat_backend_retries_and_validates(monkeypatch):
    import requests

    from dd_verifier.pipeline.llm import LLMRequest, OpenAICompatBackend

    monkeypatch.setenv("DDV_TEST_KEY", "k")
    monkeypatch.setattr("time.sleep", lambda s: None)
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    replies = iter(
        [_Resp(429), _Resp(200, "   "), _Resp(200, '{"x": "a"}'), _Resp(200, '{"x": 1}')]
    )
    sent = []

    def post(url, json, headers, timeout):
        sent.append((url, json, headers))
        return next(replies)

    monkeypatch.setattr(requests, "post", post)
    backend = OpenAICompatBackend(base_url="https://example.test", api_key_env="DDV_TEST_KEY")
    resp, usage = backend.generate("deepseek-flash", LLMRequest("t", "sys", "user", schema))
    assert resp == {"x": 1} and usage["attempts"] == 4 and usage["input_tokens"] == 100
    url, body, headers = sent[-1]
    assert url == "https://example.test/chat/completions"
    assert body["response_format"] == {"type": "json_object"}
    assert body["thinking"] == {"type": "disabled"} and body["messages"][0]["content"] == "sys"
    assert "JSON Schema" in body["messages"][1]["content"]
    assert headers["Authorization"] == "Bearer k"


def test_openai_compat_backend_requires_key(monkeypatch):
    from dd_verifier.pipeline.llm import OpenAICompatBackend

    monkeypatch.delenv("DDV_MISSING_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DDV_MISSING_KEY"):
        OpenAICompatBackend(api_key_env="DDV_MISSING_KEY")
