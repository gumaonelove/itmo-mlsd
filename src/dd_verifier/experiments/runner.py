"""Прогон систем по компаниям сплита и оценка (leave-one-company-out для few-shot).

Система получает «слепую» копию каталога компании: без `gold/` и `manifest.json`
(в манифесте записаны посаженные случаи каталога). Эталон читает только раннер.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from dd_verifier.data import company_dirs, load_claims, load_documents
from dd_verifier.evaluation import CompanyEval, aggregate, constant_supported, evaluate_company
from dd_verifier.pipeline.llm import CachedClient, OllamaBackend
from dd_verifier.pipeline.schema import Prediction, RunContext

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "experiments.yaml"
DATA_ROOT = ROOT / "data" / "synthetic"
HIDDEN = {"gold", "manifest.json"}


def _system(name: str):
    """Функция predict_company системы (импорт по требованию)."""
    if name == "b0":
        from dd_verifier.pipeline import b0

        return b0.predict_company
    if name == "b1":
        from dd_verifier.pipeline import b1

        return b1.predict_company
    if name == "mvp":
        from dd_verifier.pipeline import mvp

        return mvp.predict_company
    raise ValueError(f"неизвестная система {name!r}")


def blind_view(company_dir: Path, tmp_root: Path) -> Path:
    """Каталог компании без эталона: ссылки на всё, кроме `gold/` и `manifest.json`."""
    view = tmp_root / company_dir.name
    view.mkdir(parents=True, exist_ok=True)
    for item in sorted(company_dir.iterdir()):
        if item.name in HIDDEN:
            continue
        link = view / item.name
        if not link.exists():
            link.symlink_to(item.resolve(), target_is_directory=item.is_dir())
    return view


def data_hash(dirs: list[Path]) -> str:
    """Хэш данных сплита: sha256 по хэшам файлов из манифестов компаний."""
    h = hashlib.sha256()
    for d in dirs:
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        h.update(json.dumps(manifest["files"], sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:16]


def config_hash(spec: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()[:12]


@dataclass
class RunResult:
    """Один прогон конфигурации на всех компаниях сплита."""

    run: int
    evals: list[CompanyEval]
    preds: dict[str, list[Prediction]]
    seconds: float
    llm: dict[str, float] = field(default_factory=dict)


@dataclass
class ExperimentResult:
    """Все прогоны одной конфигурации."""

    name: str
    spec: dict[str, Any]
    runs: list[RunResult] = field(default_factory=list)
    pending: dict[str, Any] = field(default_factory=dict)  # key → LLMRequest
    model: str | None = None

    @property
    def complete(self) -> bool:
        return not self.pending

    def metrics_by_run(self) -> list[dict[str, float]]:
        return [aggregate(r.evals) for r in self.runs]


def split_of(spec: dict[str, Any], cfg: dict[str, Any]) -> str:
    """Сплит конфигурации: свой (`split` в описании эксперимента) или общий."""
    return spec.get("split") or cfg.get("split", "dev")


def load_config(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))


def make_client(model: str, cfg: dict[str, Any], replay_only: bool = False) -> CachedClient:
    """Клиент модели из секции models конфига."""
    mcfg = (cfg.get("models") or {}).get(model, {})
    backend = None
    if mcfg.get("backend") == "ollama" and not replay_only:
        backend = OllamaBackend(host=mcfg.get("host", "http://localhost:11434"))
    return CachedClient(model=model, backend=backend, backend_model=mcfg.get("ollama_name"))


def run_experiment(
    name: str,
    cfg: dict[str, Any],
    replay_only: bool = False,
    data_root: Path | None = None,
) -> ExperimentResult:
    """Прогнать конфигурацию `name` на всех компаниях сплита (все прогоны)."""
    spec = cfg["experiments"][name]
    root = data_root or DATA_ROOT
    dirs = company_dirs(root, split_of(spec, cfg))
    # few-shot примеры всегда из основного сплита разработки (и только из других компаний)
    pool = company_dirs(root, cfg.get("split", "dev"))
    n_runs = int(spec.get("runs", cfg.get("runs", 3)))
    result = ExperimentResult(name=name, spec=spec, model=spec.get("model"))
    client = make_client(spec["model"], cfg, replay_only) if spec.get("model") else None

    with tempfile.TemporaryDirectory(prefix="dd_blind_") as tmp:
        views = {d.name: blind_view(d, Path(tmp)) for d in dirs}
        for run in range(n_runs):
            t0 = time.monotonic()
            before = _snapshot(client)
            evals, preds_by_company = [], {}
            for d in dirs:
                gold = load_claims(d)
                if spec["system"] == "const":
                    preds = constant_supported(gold, d.name)
                else:
                    ctx = RunContext(
                        llm=client,
                        run=run,
                        config=dict(spec.get("config") or {}),
                        fewshot_dirs=[x for x in pool if x.name != d.name],
                    )
                    preds = _system(spec["system"])(views[d.name], ctx)
                for p in preds:
                    p.system, p.run = spec["system"], run
                preds_by_company[d.name] = preds
                evals.append(evaluate_company(preds, gold, load_documents(d)))
            result.runs.append(
                RunResult(
                    run=run,
                    evals=evals,
                    preds=preds_by_company,
                    seconds=round(time.monotonic() - t0, 2),
                    llm=_delta(before, _snapshot(client)),
                )
            )
    if client is not None:
        result.pending = dict(client.pending)
    return result


def _snapshot(client: CachedClient | None) -> dict[str, float]:
    if client is None:
        return {}
    s = client.stats
    return {
        "calls": s.calls,
        "input_tokens": s.input_tokens,
        "output_tokens": s.output_tokens,
        "llm_seconds": s.seconds,
    }


def _delta(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    return {k: round(b[k] - a.get(k, 0), 2) for k in b}
