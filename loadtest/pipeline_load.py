"""Нагрузка на конвейер сделок (сценарии B и C, дизайн-документ 4.3) и подготовка к сценарию A.

    # готовые сделки для теста API: 5 dev-компаний
    uv run python loadtest/pipeline_load.py prepare --host http://127.0.0.1:8000
    # пачка из N разных сделок сразу: очередь, время ожидания и прогона, пропускная способность
    uv run python loadtest/pipeline_load.py burst --host ... --deals 60 --out reports/load/b_w1.json
    # с моделью Ollama (сценарий C): --model glm-4.7-flash

Сделки различаются служебным файлом `extra/variant.txt` (пайплайн его не читает): у каждой
свой id и своя задача в очереди, а ответы LLM для одинаковых документов берутся из кэша.
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dd_verifier.service.__main__ import pack  # noqa: E402

DEV = ROOT / "data" / "synthetic" / "dev"
COMPANIES = ["pantrio", "brewbase", "clinicore", "routelane", "tallybird"]
FINAL = ("done", "partial", "failed")


def company_zip(company_dir: Path, variant: str | None = None) -> bytes:
    tmp = Path(tempfile.gettempdir()) / f"ddv_{company_dir.name}.zip"
    data = pack(company_dir, tmp).read_bytes()
    if variant is None:
        return data
    buf = io.BytesIO(data)
    with zipfile.ZipFile(buf, "a") as zf:
        zf.writestr(f"{company_dir.name}/extra/variant.txt", variant)
    return buf.getvalue()


def submit(host: str, payload: bytes, company: str, model: str | None) -> dict:
    data = {"company_id": company}
    if model:
        data["model"] = model
    r = requests.post(
        f"{host}/v1/deals",
        files={"file": ("deal.zip", payload, "application/zip")},
        data=data,
        timeout=120,
    )
    r.raise_for_status()
    return r.json()


def wait(host: str, ids: list[str], timeout: float, poll: float = 0.5) -> list[dict]:
    t0 = time.monotonic()
    done: dict[str, dict] = {}
    while len(done) < len(ids) and time.monotonic() - t0 < timeout:
        for i in ids:
            if i in done:
                continue
            d = requests.get(f"{host}/v1/deals/{i}", timeout=30).json()
            if d["status"] in FINAL:
                done[i] = d
        time.sleep(poll)
    return [done.get(i) or requests.get(f"{host}/v1/deals/{i}", timeout=30).json() for i in ids]


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(deals: list[dict], t_submit: float) -> dict:
    ok = [d for d in deals if d["status"] in ("done", "partial")]
    wait_s = [d["started_at"] - d["created_at"] for d in ok]
    proc = [d["finished_at"] - d["started_at"] for d in ok]
    e2e = [d["finished_at"] - d["created_at"] for d in ok]
    makespan = max(d["finished_at"] for d in ok) - t_submit if ok else float("nan")
    out = {
        "deals": len(deals),
        "statuses": {s: sum(d["status"] == s for d in deals) for s in FINAL},
        "makespan_s": round(makespan, 2),
        "throughput_deals_per_min": round(len(ok) / makespan * 60, 2) if ok else 0,
    }
    for name, xs in (("queue_wait_s", wait_s), ("processing_s", proc), ("end_to_end_s", e2e)):
        out[name] = {
            "mean": round(statistics.mean(xs), 3) if xs else None,
            "p50": round(pct(xs, 0.5), 3),
            "p95": round(pct(xs, 0.95), 3),
            "max": round(max(xs), 3) if xs else None,
        }
    tokens = [d["stats"].get("input_tokens", 0) for d in ok]
    llm = [d["stats"].get("llm_seconds", 0) for d in ok]
    out["llm_seconds_mean"] = round(statistics.mean(llm), 2) if llm else None
    out["input_tokens_mean"] = round(statistics.mean(tokens)) if tokens else None
    out["claims_total"] = sum(d["stats"].get("n_claims", 0) for d in ok)
    return out


def cmd_prepare(args: argparse.Namespace) -> None:
    ids = []
    for c in COMPANIES:
        d = submit(args.host, company_zip(DEV / c), c, args.model)
        ids.append(d["deal_id"])
    deals = wait(args.host, ids, args.timeout)
    for d in deals:
        print(d["deal_id"], d["company_id"], d["status"], d["stats"].get("n_claims"))


def cmd_burst(args: argparse.Namespace) -> None:
    payloads = []
    if args.scale:
        # тяжёлые сделки: Tallybird ×scale (loadtest/scale_dataroom.py), одинаковые документы
        sys.path.insert(0, str(ROOT / "loadtest"))
        from scale_dataroom import build

        big = Path(tempfile.gettempdir()) / f"ddv_scaled_{args.scale}" / "tallybird"
        if not big.exists():
            build(big, args.scale)
        for i in range(args.deals):
            payloads.append(("tallybird", company_zip(big, variant=f"{args.tag}-{i}")))
    for i in range(0 if args.scale else args.deals):
        c = COMPANIES[i % len(COMPANIES)]
        payloads.append((c, company_zip(DEV / c, variant=f"{args.tag}-{i}")))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:
        subs = list(pool.map(lambda p: submit(args.host, p[1], p[0], args.model), payloads))
    t_sub = time.time() - t0
    deals = wait(args.host, [s["deal_id"] for s in subs], args.timeout)
    summary = summarize(deals, t0)
    summary.update(tag=args.tag, model=args.model, submit_seconds=round(t_sub, 2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out:
        rows = [
            {k: d.get(k) for k in ("deal_id", "company_id", "status", "created_at", "started_at")}
            | {"finished_at": d.get("finished_at"), "worker": d.get("worker"), **d["stats"]}
            for d in deals
        ]
        Path(args.out).write_text(
            json.dumps({"summary": summary, "deals": rows}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "burst"):
        s = sub.add_parser(name)
        s.add_argument("--host", default="http://127.0.0.1:8000")
        s.add_argument("--model", default=None)
        s.add_argument("--timeout", type=float, default=3600)
    sub.choices["burst"].add_argument("--deals", type=int, default=50)
    sub.choices["burst"].add_argument("--tag", default="burst")
    sub.choices["burst"].add_argument("--out", default=None)
    sub.choices["burst"].add_argument("--scale", type=int, default=0, help="Tallybird ×k")
    args = p.parse_args()
    {"prepare": cmd_prepare, "burst": cmd_burst}[args.cmd](args)


if __name__ == "__main__":
    main()
