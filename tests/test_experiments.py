"""Раннер экспериментов: кэш LLM, выгрузка и загрузка ответов, слепой каталог, выбор
конфигурации и сквозной прогон с отчётом на сгенерированных компаниях (data/synthetic не читается).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dd_verifier.experiments.report import select_config, write_report
from dd_verifier.experiments.runner import ExperimentResult, RunResult, blind_view, run_experiment
from dd_verifier.pipeline.llm import (
    CachedClient,
    LLMRequest,
    export_requests,
    import_responses,
)
from dd_verifier.synth.generator import generate

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "synth.yaml"
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


@pytest.fixture(scope="module")
def data_root(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("synthetic_exp")
    generate(CONFIG, out, only=["pantrio", "routelane"])
    return out


def _req(prompt: str, run: int = 0) -> LLMRequest:
    return LLMRequest(tag="test.tag", system="sys", prompt=prompt, schema=SCHEMA, run=run)


# --- кэш -------------------------------------------------------------------------------


def test_cache_miss_goes_to_pending_then_replays(tmp_path):
    client = CachedClient(model="m", cache_dir=tmp_path)
    req = _req("q1")
    assert client.complete(req) is None
    assert list(client.pending) == [req.key("m")]

    client.cache.put(req.key("m"), req.tag, req.run, {"answer": "a"})
    fresh = CachedClient(model="m", cache_dir=tmp_path)  # кэш перечитывается с диска
    assert fresh.complete(req) == {"answer": "a"}
    assert not fresh.pending
    assert fresh.stats.cache_hits == 1


def test_run_index_is_part_of_cache_key():
    assert _req("q", run=0).key("m") != _req("q", run=1).key("m")
    assert _req("q").key("m") != _req("q").key("other")


# --- выгрузка и загрузка ответов ------------------------------------------------------


def test_export_is_deterministic_and_clears_responses(tmp_path):
    items = [("m", _req("b")), ("m", _req("a")), ("m", _req("a"))]  # дубль схлопывается
    out1, out2 = tmp_path / "p1", tmp_path / "p2"
    idx1 = export_requests(items, out1)
    idx2 = export_requests(list(reversed(items)), out2)
    assert len(idx1) == 2
    assert [(x["id"], x["key"]) for x in idx1] == [(x["id"], x["key"]) for x in idx2]
    for x in idx1:
        assert (out1 / f"{x['id']}.md").read_bytes() == (out2 / f"{x['id']}.md").read_bytes()

    # старый ответ из прошлого раунда удаляется при новой выгрузке
    stale = out1 / "responses" / "r001.json"
    stale.write_text(json.dumps({"answer": "old"}), encoding="utf-8")
    export_requests(items, out1)
    assert (out1 / "responses").is_dir()
    assert not stale.exists()


def test_import_responses(tmp_path):
    pend, cache_dir = tmp_path / "pending", tmp_path / "cache"
    items = [("m", _req("a")), ("m", _req("b")), ("m", _req("c"))]
    index = export_requests(items, pend)
    resp = pend / "responses"
    by_id = {x["id"]: x for x in index}
    ids = sorted(by_id)
    (resp / f"{ids[0]}.json").write_text(json.dumps({"answer": "ok"}), encoding="utf-8")
    (resp / f"{ids[1]}.json").write_text(json.dumps({"wrong": 1}), encoding="utf-8")
    # ids[2] — ответа нет

    counts = import_responses(pend / "index.json", cache_dir=cache_dir)  # responses/ по умолчанию
    assert counts == {"imported": 1, "missing": 1, "invalid": 1, "cached": 0}

    client = CachedClient(model="m", cache_dir=cache_dir)
    good = next(r for _, r in items if r.key("m") == by_id[ids[0]]["key"])
    assert client.complete(good) == {"answer": "ok"}
    for i in ids[1:]:
        req = next(r for _, r in items if r.key("m") == by_id[i]["key"])
        assert client.complete(req) is None

    again = import_responses(pend / "index.json", cache_dir=cache_dir)
    assert again["imported"] == 0 and again["cached"] == 1
    lines = (cache_dir / "m.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1  # повторный импорт не дублирует строку кэша


# --- слепой каталог -------------------------------------------------------------------


def test_blind_view_hides_gold_and_manifest(data_root, tmp_path):
    company = sorted((data_root / "dev").iterdir())[0]
    assert (company / "gold").exists() and (company / "manifest.json").exists()
    view = blind_view(company, tmp_path)
    names = {p.name for p in view.iterdir()}
    assert "gold" not in names and "manifest.json" not in names
    assert names == {p.name for p in company.iterdir()} - {"gold", "manifest.json"}


# --- выбор конфигурации ---------------------------------------------------------------


def _fake_result(name: str, metrics: dict, tokens: int, seconds: float = 0.0) -> ExperimentResult:
    res = ExperimentResult(name=name, spec={"system": "mvp"}, model="m")
    res.runs.append(
        RunResult(
            run=0,
            evals=[],
            preds={},
            seconds=0.0,
            llm={"input_tokens": tokens, "output_tokens": 0, "llm_seconds": seconds},
        )
    )
    res.metrics_by_run = lambda m=metrics: [m]  # type: ignore[method-assign]
    return res


def _m(recall=1.0, precision=1.0, cer=0.0, loss=0.0):
    return {
        "critical_error_rate": cer,
        "flag_recall": recall,
        "flag_precision": precision,
        "evidence_rate": 1.0,
        "quote_ok_rate": 1.0,
        "expected_cost": loss,
    }


def test_select_config_constraints_then_L_then_cost():
    results = {
        "a_cheap_but_fails": _fake_result("a_cheap_but_fails", _m(recall=0.5, loss=0.0), tokens=1),
        "b_expensive": _fake_result("b_expensive", _m(loss=0.1), tokens=1000),
        "c_cheap": _fake_result("c_cheap", _m(loss=0.1), tokens=10),
        "d_worse_L": _fake_result("d_worse_L", _m(loss=0.2), tokens=1),
    }
    best, why = select_config(results)
    assert best == "c_cheap"  # равная L, дешевле по токенам; имя «b» раньше по алфавиту
    assert "при равной L" in why

    results.pop("c_cheap")
    best, _ = select_config(results)
    assert best == "b_expensive"

    best, why = select_config({"a": results["a_cheap_but_fails"]})
    assert best == "a" and "не проходит" in why


# --- сквозной прогон ------------------------------------------------------------------


def test_end_to_end_const_and_b0_with_report(data_root, tmp_path):
    cfg = {
        "split": "dev",
        "runs": 1,
        "bootstrap": 200,
        "seed": 0,
        "models": {},
        "experiments": {
            "const": {"system": "const", "runs": 1},
            "b0": {"system": "b0", "runs": 1},
        },
    }
    results = {
        n: run_experiment(n, cfg, replay_only=True, data_root=data_root) for n in ("const", "b0")
    }
    for res in results.values():
        assert res.complete and len(res.runs) == 1
        assert len(res.runs[0].evals) == 2

    registry = tmp_path / "registry.jsonl"
    path = write_report(
        results,
        cfg,
        tmp_path / "report",
        data_root=data_root,
        registry_path=registry,
        first_run_dir=tmp_path / "no_snapshot",
    )
    text = path.read_text(encoding="utf-8")
    assert "## 1. Сквозные метрики" in text and "## 9. Нестабильность" in text
    assert "## 11." not in text  # снимка первого прогона нет — раздел пропущен
    rows = [json.loads(x) for x in registry.read_text(encoding="utf-8").splitlines()]
    assert {r["experiment"] for r in rows} == {"const", "b0"}
    assert all(r["source_hash"] and r["code"] for r in rows)
    metrics = json.loads((tmp_path / "report" / "hw3_dev_metrics.json").read_text("utf-8"))
    assert set(metrics["experiments"]) == {"const", "b0"}
