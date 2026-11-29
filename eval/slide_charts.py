"""Charts for the presentation slides (large type for the screen), from eval/results/*.csv

    python -m eval.slide_charts      # -> eval/figures/slides/*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path("eval/results")
OUT = Path("eval/figures/slides")
OURS, GRAY, INK, MUTED = "#2563EB", "#B8BEC8", "#0F172A", "#475569"
BG = "#FFFFFF"

plt.rcParams.update({
    "font.size": 22, "axes.titlesize": 24, "axes.labelsize": 22, "xtick.labelsize": 21,
    "ytick.labelsize": 21, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
    "axes.linewidth": 1.2, "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def reliability():
    rel = pd.read_csv(RES / "reliability.csv")
    fig, ax = plt.subplots(figsize=(13, 6.2))
    colors = [GRAY, GRAY, GRAY, OURS, OURS]
    bars = ax.bar(rel["bin"], rel["median_rank"], color=colors, width=0.62)
    for bar, v in zip(bars, rel["median_rank"]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 4, f"{v:.0f}", ha="center", fontsize=24, fontweight="bold")
    ax.set_xlabel("League minutes the player had in that season")
    ax.set_ylabel("Median rank of his own profile")
    ax.set_ylim(0, 190)
    ax.grid(axis="y", color="#E2E8F0", linewidth=1)
    ax.set_axisbelow(True)
    save(fig, "reliability")


def main_results():
    main = pd.read_csv(RES / "main.csv")
    main = main[main["method"] != "Random"].reset_index(drop=True)
    names = ["Per-90 z-scores", "Percentiles", "z-scores + PCA", "StyleScout (ours)"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, setting, title in zip(axes, ("regular", "league_moved"), ("All regulars", "Players who changed league")):
        v = main[f"{setting}_MRR"].to_numpy()
        s = main[f"{setting}_MRR_std"].to_numpy()
        y = np.arange(len(v))
        ax.barh(y, v, xerr=s, color=[GRAY, GRAY, GRAY, OURS], height=0.6,
                error_kw={"elinewidth": 1.5, "capsize": 4, "ecolor": MUTED})
        for yy, val, sd in zip(y, v, s):
            ax.text(val + sd + 0.012, yy, f"{val:.3f}", va="center", fontsize=22,
                    fontweight="bold" if yy == 3 else "normal")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlim(0, max(v + s) * 1.42)
        ax.set_xlabel("MRR (higher is better)")
        ax.grid(axis="x", color="#E2E8F0", linewidth=1)
        ax.set_axisbelow(True)
    axes[0].set_yticks(np.arange(4), names)
    axes[0].invert_yaxis()
    save(fig, "main")


def ablation():
    abl = pd.read_csv(RES / "ablation.csv")
    base = abl.iloc[0]
    rows = abl.iloc[1:6].reset_index(drop=True)   # the four components + PCA
    names = ["No minutes weighting", "No league grouping", "Percentiles, not z-scores",
             "Euclidean, not cosine", "Adding PCA (90%)"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, setting, title in zip(axes, ("regular", "league_moved"), ("All regulars", "Changed league")):
        change = (rows[f"{setting}_MRR"] - base[f"{setting}_MRR"]).to_numpy() / base[f"{setting}_MRR"] * 100
        y = np.arange(len(change))
        ax.barh(y, change, color=["#1E3A8A" if c > 0 else GRAY for c in change], height=0.6)
        for yy, c in zip(y, change):
            ax.text(c + (1 if c >= 0 else -1), yy, f"{c:+.0f}%", va="center",
                    ha="left" if c >= 0 else "right", fontsize=22)
        ax.axvline(0, color=INK, linewidth=1.5)
        ax.set_xlim(-38, 16)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Change in MRR vs StyleScout")
        ax.grid(axis="x", color="#E2E8F0", linewidth=1)
        ax.set_axisbelow(True)
    axes[0].set_yticks(np.arange(len(names)), names)
    axes[0].invert_yaxis()
    save(fig, "ablation")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    reliability()
    main_results()
    ablation()
