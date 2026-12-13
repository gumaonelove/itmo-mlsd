"""Хранилище сделок и очередь задач на файловой системе.

Состояние целиком на диске, поэтому API и воркеры — отдельные процессы без общей памяти,
их можно масштабировать независимо (общий volume в docker compose, на пилоте — общий диск
или объектное хранилище). Раскладка `workdir`:

    deals/<deal_id>/input/        распакованный data room (documents/, invoices.csv, ...)
    deals/<deal_id>/deal.json     статус и метаданные сделки
    deals/<deal_id>/registry.json реестр утверждений (результат)
    deals/<deal_id>/report.md     отчёт для аналитика
    deals/<deal_id>/edits.jsonl   правки аналитика (FR6), кандидаты в golden set
    deals/<deal_id>/events.jsonl  журнал аудита: кто, что и когда
    queue/pending/<deal_id>       задача ждёт воркера
    queue/running/<deal_id>       задача у воркера; mtime — heartbeat (аренда)

Захват задачи — атомарный `rename` pending → running: два воркера одну задачу не возьмут.
Если воркер умер, аренда истекает, и задача возвращается в очередь (не больше max_attempts).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import stat
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from dd_verifier.service.settings import Settings

DEAL_ID_RE = re.compile(r"[0-9a-f]{16}")
STATUSES = ("queued", "running", "done", "partial", "failed")
FINAL = ("done", "partial", "failed")
REQUIRED_TABLES = ("invoices.csv", "customers.csv", "fx_rates.csv")
# Только для оценки: в боевой вход не должно попадать (иначе «утечка эталона»).
EVAL_ONLY = ("gold", "manifest.json")


class InputError(ValueError):
    """Вход сделки не прошёл проверку (HTTP 422)."""


def now() -> float:
    return round(time.time(), 3)


def write_json(path: Path, data: Any) -> None:
    """Атомарная запись: читатель видит либо старую, либо новую версию файла."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)


def deal_id_for(payload: bytes, model: str, pipeline: dict[str, Any]) -> str:
    """Id сделки = хэш входа и конфигурации: повторная отправка того же архива идемпотентна."""
    h = hashlib.sha256(payload)
    h.update(json.dumps([model, pipeline], sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:16]


def unpack_data_room(payload: bytes, dest: Path, settings: Settings) -> list[str]:
    """Безопасно распаковать zip data room в `dest`; вернуть предупреждения.

    Защиты: размер архива и распакованного содержимого, число файлов, абсолютные пути и `..`
    (zip slip), симлинки. Один корневой каталог в архиве снимается. `gold/` и `manifest.json`
    отбрасываются. Обязательны документы (`documents/*.md`) и три таблицы биллинга.
    """
    if len(payload) > settings.max_upload_mb * 2**20:
        raise InputError(f"архив больше {settings.max_upload_mb:g} МБ")
    try:
        zf = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise InputError("вход не zip-архив") from exc
    members = [m for m in zf.infolist() if not m.is_dir()]
    if len(members) > settings.max_files:
        raise InputError(f"в архиве больше {settings.max_files} файлов")
    if sum(m.file_size for m in members) > settings.max_unpacked_mb * 2**20:
        raise InputError(f"распакованный архив больше {settings.max_unpacked_mb:g} МБ")

    paths: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
    for m in members:
        p = PurePosixPath(m.filename)
        if p.is_absolute() or ".." in p.parts or m.filename.startswith("\\"):
            raise InputError(f"недопустимый путь в архиве: {m.filename!r}")
        if stat.S_ISLNK(m.external_attr >> 16):
            raise InputError(f"симлинк в архиве: {m.filename!r}")
        if p.name.startswith(".") or "__MACOSX" in p.parts:
            continue
        paths.append((m, p))
    tops = {p.parts[0] for _, p in paths if len(p.parts) > 1}
    strip = len(tops) == 1 and all(len(p.parts) > 1 for _, p in paths)

    warnings: list[str] = []
    dest.mkdir(parents=True, exist_ok=True)
    for m, p in paths:
        rel = PurePosixPath(*p.parts[1:]) if strip else p
        if rel.parts[0] in EVAL_ONLY:
            if f"отброшен {rel.parts[0]}" not in warnings:
                warnings.append(f"отброшен {rel.parts[0]}")
            continue
        target = dest.joinpath(*rel.parts)
        if not target.resolve().is_relative_to(dest.resolve()):
            raise InputError(f"недопустимый путь в архиве: {m.filename!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(m) as src, target.open("wb") as out:
            shutil.copyfileobj(src, out)

    missing = [t for t in REQUIRED_TABLES if not (dest / t).exists()]
    docs = list((dest / "documents").glob("*.md")) if (dest / "documents").exists() else []
    if not any(d.name == "deck.md" or d.name.startswith("press_release") for d in docs):
        missing.append("documents/deck.md или documents/press_release_*.md")
    if missing:
        raise InputError("в data room нет: " + ", ".join(missing))
    if not (dest / "documents" / "cfo_memo.md").exists():
        warnings.append("нет меморандума CFO: определения компании не ищутся")
    return warnings


@dataclass
class DealStore:
    settings: Settings

    def __post_init__(self) -> None:
        for d in (self.deals_dir, self.pending_dir, self.running_dir):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def deals_dir(self) -> Path:
        return self.settings.deals_dir

    @property
    def pending_dir(self) -> Path:
        return self.settings.queue_dir / "pending"

    @property
    def running_dir(self) -> Path:
        return self.settings.queue_dir / "running"

    # --- сделки -----------------------------------------------------------------------------

    def deal_dir(self, deal_id: str) -> Path:
        if not DEAL_ID_RE.fullmatch(deal_id):
            raise KeyError(deal_id)
        return self.deals_dir / deal_id

    def exists(self, deal_id: str) -> bool:
        try:
            return (self.deal_dir(deal_id) / "deal.json").exists()
        except KeyError:
            return False

    def get(self, deal_id: str) -> dict[str, Any]:
        path = self.deal_dir(deal_id) / "deal.json"
        if not path.exists():
            raise KeyError(deal_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def update(self, deal_id: str, **fields: Any) -> dict[str, Any]:
        deal = self.get(deal_id)
        deal.update(fields)
        deal["updated_at"] = now()
        write_json(self.deal_dir(deal_id) / "deal.json", deal)
        return deal

    def event(self, deal_id: str, kind: str, **data: Any) -> None:
        append_jsonl(self.deal_dir(deal_id) / "events.jsonl", {"ts": now(), "event": kind, **data})

    def create(
        self,
        payload: bytes,
        company_id: str,
        model: str,
        pipeline: dict[str, Any],
        user: str = "anonymous",
    ) -> tuple[dict[str, Any], bool]:
        """Создать сделку и поставить в очередь. (сделка, создана ли заново).

        Тот же архив с той же конфигурацией возвращает существующую сделку, если она не
        упала; упавшая ставится в очередь заново (идемпотентный перезапуск).
        """
        deal_id = deal_id_for(payload, model, pipeline)
        if self.exists(deal_id):
            deal = self.get(deal_id)
            if deal["status"] != "failed":
                return deal, False
            deal = self.update(deal_id, status="queued", attempts=0, error=None)
            self.event(deal_id, "resubmitted", user=user)
            self.enqueue(deal_id)
            return deal, True

        tmp = self.deals_dir / f".{deal_id}.{uuid.uuid4().hex}"
        try:
            warnings = unpack_data_room(payload, tmp / "input", self.settings)
            deal = {
                "deal_id": deal_id,
                "company_id": company_id,
                "model": model,
                "pipeline": pipeline,
                "status": "queued",
                "attempts": 0,
                "created_at": now(),
                "updated_at": now(),
                "started_at": None,
                "finished_at": None,
                "input_sha256": hashlib.sha256(payload).hexdigest(),
                "input_bytes": len(payload),
                "warnings": warnings,
                "error": None,
                "stats": {},
            }
            write_json(tmp / "deal.json", deal)
            try:
                tmp.rename(self.deal_dir(deal_id))
            except OSError:  # параллельная отправка того же архива успела раньше
                return self.get(deal_id), False
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
        self.event(deal_id, "submitted", user=user, company_id=company_id, model=model)
        self.enqueue(deal_id)
        return deal, True

    def list_deals(self, limit: int = 100) -> list[dict[str, Any]]:
        deals = []
        for d in self.deals_dir.iterdir():
            if d.name.startswith(".") or not (d / "deal.json").exists():
                continue
            deals.append(json.loads((d / "deal.json").read_text(encoding="utf-8")))
        deals.sort(key=lambda x: x["created_at"], reverse=True)
        return deals[:limit]

    def registry(self, deal_id: str) -> list[dict[str, Any]]:
        path = self.deal_dir(deal_id) / "registry.json"
        if not path.exists():
            raise FileNotFoundError(deal_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def save_registry(self, deal_id: str, rows: list[dict[str, Any]]) -> None:
        write_json(self.deal_dir(deal_id) / "registry.json", rows)

    # --- очередь ----------------------------------------------------------------------------

    def enqueue(self, deal_id: str) -> None:
        (self.pending_dir / deal_id).write_text(str(now()), encoding="utf-8")

    def queue_depth(self) -> dict[str, int]:
        return {
            "pending": sum(1 for _ in self.pending_dir.iterdir()),
            "running": sum(1 for p in self.running_dir.iterdir() if not p.name.startswith(".")),
        }

    def claim(self) -> str | None:
        """Взять самую старую задачу из очереди (атомарный rename) или None."""
        items = sorted(self.pending_dir.iterdir(), key=lambda p: p.stat().st_mtime)
        for item in items:
            # Сначала во временное имя, которое не видит requeue_stale: rename сохраняет mtime
            # (время постановки в очередь), и без этого задача, долго ждавшая в очереди,
            # сразу после захвата выглядела бы как просроченная аренда и ушла бы второму воркеру.
            tmp = self.running_dir / f".{item.name}.{uuid.uuid4().hex}"
            try:
                item.rename(tmp)
            except FileNotFoundError:
                continue  # задачу забрал другой воркер
            os.utime(tmp)  # начало аренды
            tmp.rename(self.running_dir / item.name)
            return item.name
        return None

    def heartbeat(self, deal_id: str) -> None:
        path = self.running_dir / deal_id
        if path.exists():
            os.utime(path)

    def release(self, deal_id: str) -> None:
        (self.running_dir / deal_id).unlink(missing_ok=True)

    def requeue_stale(self) -> list[str]:
        """Вернуть в очередь задачи с истёкшей арендой (воркер упал или завис)."""
        out = []
        limit = time.time() - self.settings.lease_seconds
        for item in self.running_dir.iterdir():
            if item.name.startswith("."):
                continue  # задача в момент захвата
            try:
                if item.stat().st_mtime >= limit:
                    continue
                item.rename(self.pending_dir / item.name)
            except FileNotFoundError:
                continue
            os.utime(self.pending_dir / item.name)
            self.event(item.name, "lease_expired")
            out.append(item.name)
        return out
