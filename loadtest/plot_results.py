"""Сводка и графики нагрузочного тестирования → reports/load/summary.md, reports/figures/hw4_*.png.

    uv run python loadtest/plot_results.py

Для сценария A (locust) по каждой ступени берутся последние 20 с (установившийся режим):
медианы по истории locust для RPS и перцентилей задержки (окно locust ≈ 10 с).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dd_verifier.service.settings import load_settings

ROOT = Path(__file__).resolve().parents[1]
LOAD = ROOT / "reports" / "load"
FIG = ROOT / "reports" / "figures"
# Категориальная палитра (проверена валидатором dataviz: CVD ΔE ≥ 12); контраст оранжевого
# с белым < 3:1, поэтому у серий есть маркеры разной формы и подписи, а числа — в таблицах.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
STEADY_S = 20


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2)


def api_steps(prefix: str) -> pd.DataFrame:
    """Ступени сценария A: пользователи → RPS, p50/p95/p99, доля ошибок."""
    h = pd.read_csv(LOAD / f"{prefix}_stats_history.csv")
    h = h[h["Name"] == "Aggregated"].copy()
    for c in ("50%", "95%", "99%"):
        h[c] = pd.to_numeric(h[c], errors="coerce")
    h["step"] = (h["User Count"] != h["User Count"].shift()).cumsum()
    rows = []
    for _, g in h.groupby("step"):
        users = int(g["User Count"].iloc[0])
        if users == 0 or len(g) < STEADY_S:
            continue
        tail = g.tail(STEADY_S)
        rows.append(
            {
                "users": users,
                "rps": round(tail["Requests/s"].median(), 1),
                "fail_rps": round(tail["Failures/s"].median(), 2),
                "p50_ms": tail["50%"].median(),
                "p95_ms": tail["95%"].median(),
                "p99_ms": tail["99%"].median(),
            }
        )
    df = pd.DataFrame(rows).groupby("users", as_index=False).last()
    return df


def api_endpoints(prefix: str) -> pd.DataFrame:
    s = pd.read_csv(LOAD / f"{prefix}_stats.csv")
    s = s[s["Name"] != "Aggregated"]
    return s[["Name", "Request Count", "Failure Count", "50%", "95%", "99%", "Max Response Time"]]


def plot_api(results: dict[str, pd.DataFrame]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    styles = {"1 процесс uvicorn": (BLUE, "o"), "4 процесса uvicorn": (ORANGE, "s")}
    for label, df in results.items():
        color, marker = styles[label]
        kw = {"color": color, "marker": marker, "lw": 2, "ms": 7, "label": label}
        axes[0].plot(df["users"], df["rps"], **kw)
        axes[1].plot(df["users"], df["p95_ms"], **kw)
        top = df.loc[df["rps"].idxmax()]
        offset = (0, 9) if marker == "s" else (14, -16)
        axes[0].annotate(
            f"макс. {top['rps']:.0f}/с",
            (top["users"], top["rps"]),
            textcoords="offset points",
            xytext=offset,
            color=INK,
            fontsize=9,
            ha="center",
        )
    ideal = max(df["users"].max() for df in results.values())
    xs = np.geomspace(10, ideal, 100)  # на лог-оси прямая y = x — это кривая
    axes[0].plot(xs, xs, color=INK2, lw=1, ls=":", label="≈ 1 запрос/с на пользователя")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([10, 50, 100, 200, 400, 800, 1600, 3200])
        ax.get_xaxis().set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
        ax.minorticks_off()
    _style(
        axes[0], "A. Пропускная способность API", "одновременных пользователей (лог.)", "запросов/с"
    )
    _style(axes[1], "A. Задержка p95", "одновременных пользователей (лог.)", "мс (лог.)")
    axes[1].set_yscale("log")
    axes[1].axhline(500, color=INK2, lw=1, ls="--")
    axes[1].text(11, 560, "SLO p95 ≤ 500 мс", color=INK2, fontsize=9)
    for ax in axes:
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out = FIG / "hw4_load_api.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_pipeline(pipe: pd.DataFrame, scale: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax = axes[0]
    ax.plot(pipe["workers"], pipe["throughput"], color=BLUE, marker="o", lw=2, ms=7)
    for _, r in pipe.iterrows():
        ax.annotate(
            f"{r['throughput']:.0f}",
            (r["workers"], r["throughput"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9,
            color=INK,
        )
    ax.set_xticks(pipe["workers"])
    ax.set_ylim(0, pipe["throughput"].max() * 1.15)
    _style(
        ax, "B. Пропускная способность воркеров", "процессов воркера", "сделок/мин (286 тыс. строк)"
    )
    ax = axes[1]
    ax.set_ylim(0, pipe["e2e_p95"].max() * 1.15)
    ax.plot(pipe["workers"], pipe["e2e_p50"], color=BLUE, marker="o", lw=2, ms=7, label="p50")
    ax.plot(pipe["workers"], pipe["e2e_p95"], color=ORANGE, marker="s", lw=2, ms=7, label="p95")
    ax.set_xticks(pipe["workers"])
    ax.legend(frameon=False, fontsize=9)
    _style(
        ax, "B. Время сделки при пачке из 24", "процессов воркера", "с, от отправки до готовности"
    )
    ax = axes[2]
    rows_m = scale["invoice_rows"] / 1e6
    ax.set_ylim(0, scale["deal_seconds"].max() * 1.15)
    ax.plot(rows_m, scale["deal_seconds"], color=BLUE, marker="o", lw=2, ms=7)
    for _, r in scale.iterrows():
        if r["factor"] in (105, 210):
            ax.annotate(
                f"{r['deal_seconds']:.1f} с · {r['peak_rss_mb'] / 1024:.1f} ГБ",
                (r["invoice_rows"] / 1e6, r["deal_seconds"]),
                textcoords="offset points",
                xytext=(-10, 0),
                ha="right",
                va="center",
                fontsize=9,
                color=INK,
            )
    _style(ax, "D. Прогон сделки от объёма биллинга", "млн строк инвойсов", "с на сделку (20 утв.)")
    fig.tight_layout()
    out = FIG / "hw4_load_pipeline.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    parts = ["# Нагрузочное тестирование: сводка (генерируется loadtest/plot_results.py)", ""]

    api = {}
    for w, label in ((1, "1 процесс uvicorn"), (4, "4 процесса uvicorn")):
        if (LOAD / f"a_api_w{w}_stats_history.csv").exists():
            df = api_steps(f"a_api_w{w}")
            high = LOAD / f"a_api_w{w}_high_stats_history.csv"
            if high.exists():  # предельный прогон: ступени выше основного
                extra = api_steps(f"a_api_w{w}_high")
                df = pd.concat([df, extra[extra["users"] > df["users"].max()]], ignore_index=True)
            api[label] = df
            parts += [f"## A. API, {label}", "", md_table(api[label]), ""]
            parts += ["По ручкам за весь прогон:", "", md_table(api_endpoints(f"a_api_w{w}")), ""]
    if api:
        plot_api(api)

    pipe_rows = []
    for w in (1, 2, 4):
        path = LOAD / f"b_pipeline_w{w}.json"
        if path.exists():
            s = json.loads(path.read_text())["summary"]
            pipe_rows.append(
                {
                    "workers": w,
                    "throughput": s["throughput_deals_per_min"],
                    "makespan_s": s["makespan_s"],
                    "processing_p50": s["processing_s"]["p50"],
                    "wait_p95": s["queue_wait_s"]["p95"],
                    "e2e_p50": s["end_to_end_s"]["p50"],
                    "e2e_p95": s["end_to_end_s"]["p95"],
                    "statuses": s["statuses"],
                }
            )
    pipe = pd.DataFrame(pipe_rows)
    if not pipe.empty:
        parts += ["## B. Конвейер: 24 сделки по 286 тыс. строк инвойсов", "", md_table(pipe), ""]

    settings = load_settings()
    llm_rows = []
    for path in sorted(LOAD.glob("c_llm_*_c*.json")):
        model, conc = path.stem.removeprefix("c_llm_").rsplit("_c", 1)
        data = json.loads(path.read_text())
        s, deals = data["summary"], data["deals"]
        ok = [d for d in deals if d["status"] in ("done", "partial")]
        # $ — по токенам и ценам модели из configs/service.yaml (источник истины по ценам)
        price = {**settings.price_per_mtok, **(settings.models[model].get("price_per_mtok") or {})}
        usd = sum(
            d.get("input_tokens", 0) * price["input"] / 1e6
            + d.get("output_tokens", 0) * price["output"] / 1e6
            for d in ok
        )
        llm_rows.append(
            {
                "model": model,
                "parallel": int(conc),
                "makespan_s": s["makespan_s"],
                "deals_per_hour": round(s["throughput_deals_per_min"] * 60, 1),
                "processing_p50": s["processing_s"]["p50"],
                "processing_max": s["processing_s"]["max"],
                "e2e_p95": s["end_to_end_s"]["p95"],
                "llm_calls": sum(d.get("llm_calls", 0) for d in ok),
                "in_tokens_per_deal": s["input_tokens_mean"],
                "usd_per_deal": round(usd / max(1, len(ok)), 4),
                "claims": s["claims_total"],
                "statuses": s["statuses"],
            }
        )
    if llm_rows:
        parts += ["## C. Реальные вызовы LLM, 5 dev-компаний, пустой кэш", ""]
        parts += [md_table(pd.DataFrame(llm_rows)), ""]

    scale = pd.DataFrame(json.loads((LOAD / "d_scale.json").read_text()))
    scale = scale.drop(columns=["warnings", "llm_pending"])
    parts += ["## D. Объём data room", "", md_table(scale), ""]
    if not pipe.empty:
        plot_pipeline(pipe, scale)
    (LOAD / "summary.md").write_text("\n".join(parts).rstrip() + "\n", encoding="utf-8")
    print("\n".join(parts))


if __name__ == "__main__":
    main()
