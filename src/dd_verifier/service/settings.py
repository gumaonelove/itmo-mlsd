"""Настройки сервиса: `configs/service.yaml` + переопределения из окружения (`DDV_<ПОЛЕ>`)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "service.yaml"


@dataclass
class Settings:
    workdir: Path = ROOT / "outputs" / "service"
    fewshot_root: Path = ROOT / "data" / "synthetic" / "dev"
    model: str = "claude-opus-5-5"
    pipeline: dict[str, Any] = field(default_factory=lambda: {"n_fewshot": 3})
    models: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {"claude-opus-5-5": {"backend": "replay"}}
    )
    ollama_host: str = "http://localhost:11434"
    llm_cache_dir: Path = ROOT / "experiments" / "llm_cache"
    budget_seconds: float = 3600.0
    budget_usd: float = 50.0
    price_per_mtok: dict[str, float] = field(default_factory=lambda: {"input": 4.0, "output": 20.0})
    worker_concurrency: int = 1
    poll_interval: float = 0.5
    lease_seconds: float = 120.0
    max_attempts: int = 3
    max_upload_mb: float = 200.0
    max_unpacked_mb: float = 2048.0
    max_files: int = 200
    api_token: str = ""

    @property
    def deals_dir(self) -> Path:
        return self.workdir / "deals"

    @property
    def queue_dir(self) -> Path:
        return self.workdir / "queue"

    def model_config(self, model: str | None = None) -> dict[str, Any]:
        name = model or self.model
        if name not in self.models:
            raise KeyError(f"модель {name!r} не описана в настройках сервиса")
        return self.models[name]


_PATH_FIELDS = {"workdir", "fewshot_root", "llm_cache_dir"}


def _coerce(name: str, raw: Any, default: Any) -> Any:
    if name in _PATH_FIELDS:
        p = Path(raw)
        return p if p.is_absolute() else ROOT / p
    if isinstance(raw, str) and isinstance(default, dict):
        return json.loads(raw)
    if isinstance(default, bool):
        return str(raw).lower() in ("1", "true", "yes")
    if isinstance(default, int) and not isinstance(default, bool):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    return raw


def load_settings(path: Path | None = None, **overrides: Any) -> Settings:
    """Настройки из YAML, затем окружение `DDV_*`, затем явные `overrides` (тесты)."""
    cfg_path = Path(os.environ.get("DDV_CONFIG") or path or DEFAULT_CONFIG)
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    base = Settings()
    values: dict[str, Any] = {}
    for f in fields(Settings):
        default = getattr(base, f.name)
        value: Any = default
        if f.name in raw:
            value = _coerce(f.name, raw[f.name], default)
        env = os.environ.get(f"DDV_{f.name.upper()}")
        if env is not None:
            value = _coerce(f.name, env, default)
        if f.name in overrides:
            value = _coerce(f.name, overrides[f.name], default)
        values[f.name] = value
    return Settings(**values)
