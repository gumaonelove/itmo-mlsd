"""График ДЗ №3: recall и precision флагов и L по системам на dev и dev_paraphrase.

Читает `reports/experiments/hw3_dev_metrics.json` (пишет `python -m dd_verifier.experiments run`)
и сохраняет `reports/figures/hw3_dev_vs_paraphrase.png`. Лучшая B1 — конфигурация `b1_*`
с минимальной L на dev.

    uv run python scripts/plot_hw3_results.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "reports" / "experiments" / "hw3_dev_metrics.json"
OUT = ROOT / "reports" / "figures" / "hw3_dev_vs_paraphrase.png"

# Палитра: категориальные слоты 1–2 и нейтральные цвета (проверено validate_palette.js).
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SPLITS = [("dev", "dev", "#2a78d6"), ("dev_paraphrase", "_para", "#eb6834")]
PANELS = [
    ("flag_recall", "Recall флагов", 0.9, "порог G1 0,9"),
    ("flag_precision", "Precision флагов", 0.7, "порог G1 0,7"),
    ("expected_cost", "L (ниже — лучше)", None, None),
]


def _fmt(x: float | None, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{digits}f}".replace(".", ",")


def main() -> None:
    data = json.loads(METRICS.read_text())["experiments"]
    b1 = [k for k in data if k.startswith("b1_") and not k.endswith("_para")]
    best_b1 = min(b1, key=lambda k: data[k]["mean"]["expected_cost"])
    systems = ["const", "b0", best_b1, "mvp_fs3", "mvp_fs3_glm"]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "text.color": TEXT})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, facecolor=SURFACE)
    h = 0.36
    for ax, (key, title, thr, thr_label) in zip(axes, PANELS, strict=True):
        ax.set_facecolor(SURFACE)
        xmax = 0.0
        for j, (split, suffix, color) in enumerate(SPLITS):
            labelled = False
            for i, s in enumerate(systems):
                name = s if suffix == "dev" else s + suffix
                y = i + (j - 0.5) * h
                val = data.get(name, {}).get("mean", {}).get(key)
                if val is None or math.isnan(val):
                    ax.text(
                        0.02,
                        y,
                        "нет прогона" if name not in data else "—",
                        va="center",
                        fontsize=8,
                        color=TEXT_2,
                    )
                    continue
                xmax = max(xmax, val)
                ax.barh(y, val, height=h - 0.04, color=color, label=None if labelled else split)
                labelled = True
                ax.text(val, y, " " + _fmt(val), va="center", fontsize=8, color=TEXT_2)
        if thr is not None:
            ax.axvline(thr, color=TEXT_2, lw=1, ls="--")
            ax.text(thr, -0.62, thr_label + " ", fontsize=8, color=TEXT_2, ha="right")
        ax.set_xlim(0, 1.15 if key != "expected_cost" else xmax * 1.25)
        ax.set_title(title, loc="left", fontsize=11, color=TEXT)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: _fmt(x, 1)))
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT_2, length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(systems)), systems)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False)
    fig.suptitle(
        "Исходные документы dev и перефразированные (dev_paraphrase), среднее по прогонам",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, facecolor=SURFACE)
    print(f"→ {OUT.relative_to(ROOT)} (лучшая B1: {best_b1})")


if __name__ == "__main__":
    main()
