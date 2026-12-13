"""Вызовы LLM: запрос со схемой ответа, кэш на диске и режим «отложенных» запросов.

Все LLM-компоненты (извлечение, сопоставление с онтологией, B1) ходят в модель только через
`CachedClient.complete`. Ответы кэшируются в JSONL (`experiments/llm_cache/<модель>.jsonl`),
поэтому отчёт воспроизводится без доступа к модели (режим replay).

Бэкенды:

- `OllamaBackend` — локальная open-weight модель через HTTP API Ollama (закрытый контур);
- без бэкенда (`backend=None`) клиент работает в режиме replay: если ответа в кэше нет,
  запрос попадает в `pending`, а `complete` возвращает None. Раннер выгружает такие запросы
  в файлы (`export_requests`), на них отвечает внешняя модель (в ДЗ №3 — Claude в агентном
  рантайме, без доступа к каталогу данных), ответы загружаются в кэш (`import_responses`),
  и прогон повторяется. Так пайплайн из нескольких LLM-шагов проходит за несколько раундов.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import jsonschema

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[3] / "experiments" / "llm_cache"


@dataclass(frozen=True)
class LLMRequest:
    """Один запрос к LLM со структурированным ответом."""

    tag: str  # шаг пайплайна: 'mvp.extract', 'mvp.map', 'b1.registry', ...
    system: str  # системный промпт
    prompt: str  # пользовательское сообщение
    schema: dict[str, Any]  # JSON Schema ответа, в корне type: object
    run: int = 0  # индекс прогона: входит в ключ кэша

    def key(self, model: str) -> str:
        payload = json.dumps(
            [model, self.tag, self.system, self.prompt, self.schema, self.run],
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


class LLMBackend(Protocol):
    """Источник ответов: возвращает разобранный JSON по схеме запроса."""

    def generate(self, model: str, req: LLMRequest) -> tuple[dict[str, Any], dict[str, Any]]:
        """(ответ, usage: input_tokens / output_tokens / seconds)."""
        ...


class LLMClient(Protocol):
    """Интерфейс, который видят системы."""

    model: str

    def complete(self, req: LLMRequest) -> dict[str, Any] | None:
        """Ответ по схеме или None, если ответа пока нет (replay, промах кэша).

        При None систему просят пропустить этот вызов и продолжить работу: раннер увидит
        отложенные запросы, получит ответы и повторит прогон. В итоговых метриках таких
        пропусков нет — раннер считает метрики, только когда `pending` пуст.
        """
        ...


def model_slug(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", model)


class LLMCache:
    """Кэш ответов одной модели: JSONL, одна строка — один ответ."""

    def __init__(self, model: str, cache_dir: Path | None = None) -> None:
        self.model = model
        self.path = Path(cache_dir or DEFAULT_CACHE_DIR) / f"{model_slug(model)}.jsonl"
        self._data: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._data[row["key"]] = row

    def get(self, key: str) -> dict[str, Any] | None:
        row = self._data.get(key)
        return row["response"] if row else None

    def row(self, key: str) -> dict[str, Any] | None:
        return self._data.get(key)

    def put(
        self,
        key: str,
        req_tag: str,
        run: int,
        response: dict[str, Any],
        usage: dict | None = None,
        fingerprint: dict[str, Any] | None = None,
    ) -> None:
        row = {
            "key": key,
            "tag": req_tag,
            "run": run,
            "model": self.model,
            "response": response,
            "usage": usage or {},
        }
        if fingerprint is not None:
            row["fingerprint"] = fingerprint
        self._data[key] = row
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        # Блокировка: в сервисе кэш дописывают несколько потоков и процессов воркеров.
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                fh.write(line)
                fh.flush()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def __len__(self) -> int:
        return len(self._data)


@dataclass
class CallStats:
    """Счётчики вызовов за прогон (стоимость и время — метрика уровня L4)."""

    calls: int = 0
    cache_hits: int = 0
    stale: int = 0  # строки кэша с чужим отпечатком (другая модель бэкенда или параметры)
    pending: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


@dataclass
class CachedClient:
    """LLM-клиент с кэшем; без бэкенда — replay с накоплением отложенных запросов."""

    model: str
    backend: LLMBackend | None = None
    cache_dir: Path | None = None
    use_cache: bool = True
    backend_model: str | None = None  # имя модели у бэкенда, если отличается от `model`
    pending: dict[str, LLMRequest] = field(default_factory=dict)
    stats: CallStats = field(default_factory=CallStats)

    def __post_init__(self) -> None:
        self.cache = LLMCache(self.model, self.cache_dir)

    @property
    def fingerprint(self) -> dict[str, Any] | None:
        """Чем получен ответ: фактическая модель бэкенда и параметры генерации.

        В ключ кэша не входит (ключи ДЗ №3 остаются валидными), а пишется в строку кэша
        и сверяется при чтении: ответ, полученный с другой моделью бэкенда (имя или тег
        Ollama, где тег задаёт и веса, и контекст), temperature, правилом seed или лимитом
        ответа (`max_tokens` у API), считается промахом и запрашивается заново. Модель,
        которую провайдер API фактически применил, пишется в `usage.served_model`.
        Строки без отпечатка (ответы ДЗ №3) принимаются как есть: иначе отчёт ДЗ №3 нельзя
        воспроизвести из кэша. В режиме replay (без бэкенда) отпечаток не сверяется: replay и
        есть «взять сохранённый ответ».
        """
        if self.backend is None:
            return None
        params = getattr(self.backend, "params", None) or {}
        return {"backend_model": self.backend_model or self.model, **params}

    def complete(self, req: LLMRequest) -> dict[str, Any] | None:
        key = req.key(self.model)
        self.stats.calls += 1
        row = self.cache.row(key) if self.use_cache else None
        fingerprint = self.fingerprint
        if (
            row is not None
            and fingerprint is not None
            and row.get("fingerprint") not in (None, fingerprint)
        ):
            # ответ получен с другой моделью бэкенда или другими параметрами генерации
            self.stats.stale += 1
            row = None
        if row is not None:
            self.stats.cache_hits += 1
            usage = row.get("usage") or {}
            self.stats.input_tokens += int(usage.get("input_tokens") or 0)
            self.stats.output_tokens += int(usage.get("output_tokens") or 0)
            self.stats.seconds += float(usage.get("seconds") or 0.0)
            return row["response"]
        if self.backend is None:
            self.pending[key] = req
            self.stats.pending += 1
            return None
        response, usage = self.backend.generate(self.backend_model or self.model, req)
        self.cache.put(key, req.tag, req.run, response, usage, fingerprint)
        self.stats.input_tokens += int(usage.get("input_tokens") or 0)
        self.stats.output_tokens += int(usage.get("output_tokens") or 0)
        self.stats.seconds += float(usage.get("seconds") or 0.0)
        return response


class OllamaBackend:
    """Локальная модель через Ollama (`/api/chat`, ответ по JSON-схеме)."""

    def __init__(
        self, host: str = "http://localhost:11434", temperature: float = 0.0, timeout: int = 600
    ) -> None:
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    @property
    def params(self) -> dict[str, Any]:
        return {"backend": "ollama", "temperature": self.temperature, "seed": "1000+run"}

    def generate(self, model: str, req: LLMRequest) -> tuple[dict[str, Any], dict[str, Any]]:
        import requests

        t0 = time.monotonic()
        resp = requests.post(
            f"{self.host}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": req.system},
                    {"role": "user", "content": req.prompt},
                ],
                "format": req.schema,
                "stream": False,
                "think": False,
                # seed влияет только при temperature>0; при temperature=0 декодирование жадное
                # и прогоны совпадают побайтно (поэтому у локальной модели один прогон)
                "options": {"temperature": self.temperature, "seed": 1000 + req.run},
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        body = resp.json()
        usage = {
            "input_tokens": body.get("prompt_eval_count", 0),
            "output_tokens": body.get("eval_count", 0),
            "seconds": round(time.monotonic() - t0, 2),
        }
        return json.loads(body["message"]["content"]), usage


def _dotenv_value(name: str, path: Path | None = None) -> str:
    """Значение `name` из `.env` в корне репозитория (файл в .gitignore), иначе ''."""
    path = path or DEFAULT_CACHE_DIR.parents[1] / ".env"
    if not path.exists():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and key.strip() == name:
            return value.strip().strip("'\"")
    return ""


class OpenAICompatBackend:
    """OpenAI-совместимый Chat Completions API (DeepSeek: `https://api.deepseek.com`).

    Ключ берётся из переменной окружения `api_key_env` и никуда не пишется. Ответ запрашивается
    в режиме `json_object`: схему JSON провайдер не проверяет, поэтому схема передаётся в
    промпте (как во внешнем рантайме, `render_request`), ответ валидируется `jsonschema`,
    а пустой или невалидный ответ, 429 и 5xx повторяются с паузой.
    """

    def __init__(
        self,
        base_url: str = "https://api.deepseek.com",
        api_key_env: str = "DEEPSEEK_API_KEY",
        temperature: float = 0.0,
        timeout: int = 600,
        max_tokens: int = 8192,
        retries: int = 3,
        extra: dict[str, Any] | None = None,
    ) -> None:
        import os

        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env) or _dotenv_value(api_key_env)
        if not self.api_key:
            raise RuntimeError(
                f"не задан ключ API: переменная окружения {api_key_env} или строка "
                f"{api_key_env}=... в файле .env в корне репозитория"
            )
        self.temperature = temperature
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.retries = retries
        # DeepSeek: без режима рассуждений — дешевле, быстрее и воспроизводимее (temperature 0)
        self.extra = {"thinking": {"type": "disabled"}} if extra is None else extra

    @property
    def params(self) -> dict[str, Any]:
        return {
            "backend": "openai",
            "base_url": self.base_url,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **self.extra,
        }

    def generate(self, model: str, req: LLMRequest) -> tuple[dict[str, Any], dict[str, Any]]:
        import requests

        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": req.system},
                {"role": "user", "content": f"{req.prompt.strip()}\n\n---\n\n{_format_note(req)}"},
            ],
            "response_format": {"type": "json_object"},
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
            **self.extra,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        t0 = time.monotonic()
        last_error = ""
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(min(2**attempt, 20))
            try:
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    json=body,
                    headers=headers,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_error = f"{type(exc).__name__}"
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = f"HTTP {resp.status_code}"
                continue
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            content = (choice["message"].get("content") or "").strip()
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                last_error = f"не JSON (finish_reason={choice.get('finish_reason')})"
                continue
            if not _valid(parsed, req.schema):
                last_error = "ответ не проходит JSON-схему"
                continue
            u = data.get("usage") or {}
            usage = {
                "input_tokens": u.get("prompt_tokens", 0),
                "output_tokens": u.get("completion_tokens", 0),
                "cache_hit_tokens": u.get("prompt_cache_hit_tokens", 0),
                "served_model": data.get("model"),
                "system_fingerprint": data.get("system_fingerprint"),
                "seconds": round(time.monotonic() - t0, 2),
                "attempts": attempt + 1,
            }
            return parsed, usage
        n = self.retries + 1
        raise RuntimeError(f"{model}: нет валидного ответа за {n} попыток: {last_error}")


def make_backend(mcfg: dict[str, Any], ollama_host: str = "http://localhost:11434"):
    """Бэкенд по описанию модели из конфига; None — replay (только кэш)."""
    kind = mcfg.get("backend")
    if kind == "ollama":
        return OllamaBackend(host=mcfg.get("host") or ollama_host)
    if kind == "openai":
        return OpenAICompatBackend(
            base_url=mcfg.get("base_url", "https://api.deepseek.com"),
            api_key_env=mcfg.get("api_key_env", "DEEPSEEK_API_KEY"),
            max_tokens=int(mcfg.get("max_tokens", 8192)),
        )
    if kind in (None, "replay"):
        return None
    raise ValueError(f"неизвестный бэкенд {kind!r}")


def _format_note(req: LLMRequest) -> str:
    schema = json.dumps(req.schema, ensure_ascii=False, indent=2)
    return (
        "Response format: return a single JSON object that validates against this JSON Schema "
        f"(no markdown fences, no comments, no extra keys):\n\n{schema}\n"
    )


def render_request(req: LLMRequest) -> str:
    """Текст запроса для внешней модели: системная часть, сообщение, схема ответа."""
    return f"{req.system.strip()}\n\n---\n\n{req.prompt.strip()}\n\n---\n\n{_format_note(req)}"


RESPONSES_SUBDIR = "responses"


def export_requests(items: list[tuple[str, LLMRequest]], out_dir: Path) -> list[dict[str, Any]]:
    """Выгрузить отложенные запросы: `rNNN.md` с текстом и `index.json` (id → модель и ключ).

    Номера rNNN назначаются заново при каждой выгрузке, поэтому каталог ответов
    `<out_dir>/responses/` очищается: ответ из прошлого раунда не попадёт в кэш
    под ключом другого запроса с тем же номером.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("r*.md"):
        old.unlink()
    responses = out_dir / RESPONSES_SUBDIR
    if responses.exists():
        shutil.rmtree(responses)
    responses.mkdir()
    unique = {(model, req.key(model)): (model, req) for model, req in items}
    ordered = sorted(unique.values(), key=lambda x: (x[0], x[1].tag, x[1].run, x[1].key(x[0])))
    index = []
    for n, (model, req) in enumerate(ordered, start=1):
        rid = f"r{n:03d}"
        text = render_request(req)
        (out_dir / f"{rid}.md").write_text(text, encoding="utf-8")
        index.append(
            {
                "id": rid,
                "model": model,
                "key": req.key(model),
                "tag": req.tag,
                "run": req.run,
                "prompt_chars": len(text),
                "schema": req.schema,
            }
        )
    (out_dir / "index.json").write_text(
        json.dumps({"requests": index}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return index


def _valid(response: Any, schema: dict[str, Any]) -> bool:
    """Ответ — JSON-объект, соответствующий схеме запроса."""
    if not isinstance(response, dict):
        return False
    try:
        jsonschema.validate(response, schema)
    except jsonschema.ValidationError:
        return False
    return True


def import_responses(
    index_path: Path, responses_dir: Path | None = None, cache_dir: Path | None = None
) -> dict[str, int]:
    """Загрузить ответы внешней модели (`rNNN.json`) в кэш; невалидные остаются отложенными.

    По умолчанию ответы читаются из `responses/` рядом с `index.json` — этот каталог
    очищается при каждой выгрузке, так что в нём только ответы на текущий набор запросов.
    Токены оцениваются по длине текста (≈ 4 символа на токен): внешний рантайм их не сообщает.
    """
    if responses_dir is None:
        responses_dir = Path(index_path).parent / RESPONSES_SUBDIR
    index = json.loads(Path(index_path).read_text(encoding="utf-8"))["requests"]
    caches: dict[str, LLMCache] = {}
    counts = {"imported": 0, "missing": 0, "invalid": 0, "cached": 0}
    for item in index:
        path = Path(responses_dir) / f"{item['id']}.json"
        if not path.exists():
            counts["missing"] += 1
            continue
        raw = path.read_text(encoding="utf-8")
        try:
            response = json.loads(raw)
        except json.JSONDecodeError:
            counts["invalid"] += 1
            continue
        if not _valid(response, item["schema"]):
            counts["invalid"] += 1
            continue
        cache = caches.setdefault(item["model"], LLMCache(item["model"], cache_dir))
        if cache.row(item["key"]) is not None:
            counts["cached"] += 1
            continue
        usage = {
            "source": "external",
            "estimated": True,
            "input_tokens": round(item["prompt_chars"] / 4),
            "output_tokens": round(len(raw) / 4),
        }
        cache.put(item["key"], item["tag"], item["run"], response, usage)
        counts["imported"] += 1
    return counts
