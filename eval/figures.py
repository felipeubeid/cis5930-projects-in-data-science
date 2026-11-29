"""Figures of the report, as vector PDFs in eval/figures/

Data figures are drawn from the dataset; result figures from eval/results/*.csv
(run `python -m eval.evaluate` first)

    python -m eval.figures
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import src.similarity as sim

RES = Path("eval/results")
FIG = Path("eval/figures")
OURS = "#2563EB"      # blue: our method, everywhere
GRAY = "#9CA3AF"      # baselines and variants
INK = "#1F2937"
SERIES = {"regular": OURS, "league_moved": "#D97706", "low": "#0D9488"}
LABELS = {"regular": "All regulars", "league_moved": "Changed league", "low": "Under 450 min"}
WIDTH = 3.33          # one ACM column, inches

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": "#6B7280",
    "axes.linewidth": 0.6, "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def minutes_figure(data):
    """C1: many player-seasons are short, and short seasons give unreliable profiles"""
    full = data[data["season"] != "26/27"]
    rel = pd.read_csv(RES / "reliability.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH * 2.05, 1.75), gridspec_kw={"wspace": 0.3})
    a.hist(full["minutesPlayed"], bins=np.arange(0, 3500, 100), color=GRAY, edgecolor="white", linewidth=0.4)
    for x, text in ((450, "450"), (900, "900")):
        a.axvline(x, color=OURS, linewidth=1)
        a.text(x + 40, a.get_ylim()[1] * 0.92, text, color=OURS, fontsize=7)
    share = (full["minutesPlayed"] < 900).mean() * 100
    a.set_title(f"(a) Minutes per player-season ({share:.0f}% under 900)", loc="left")
    a.set_xlabel("League minutes in the season (22/23–25/26)")
    a.set_ylabel("Player-seasons")
    a.grid(axis="y", color="#E5E7EB", linewidth=0.5)
    a.set_axisbelow(True)

    bars = b.bar(rel["bin"], rel["median_rank"], color=[GRAY, GRAY, GRAY, OURS, OURS], width=0.62)
    for bar, v in zip(bars, rel["median_rank"]):
        b.text(bar.get_x() + bar.get_width() / 2, v + 4, f"{v:.0f}", ha="center", fontsize=7)
    b.set_title("(b) Rank of the player's own profile", loc="left")
    b.set_xlabel("League minutes in the season being matched")
    b.set_ylabel("Median rank (of ~840)")
    b.grid(axis="y", color="#E5E7EB", linewidth=0.5)
    b.set_axisbelow(True)
    save(fig, "minutes")


def league_figure(data):
    """C2: the same stat means different things in different leagues"""
    r = data[(data["minutesPlayed"] >= 900) & (data["season"] != "26/27")]
    stats = {"aerialDuelsWon": "Aerial duels won", "interceptions": "Interceptions",
             "dribbledPast": "Times dribbled past", "expectedGoals": "Expected goals (xG)",
             "fouls": "Fouls"}
    short = {"England Premier League": "Premier League", "Spain La Liga": "La Liga",
             "Germany Bundesliga": "Bundesliga", "Italy Serie A": "Serie A", "France Ligue 1": "Ligue 1"}
    markers = dict(zip(short, ["o", "s", "D", "^", "v"]))
    colors = dict(zip(short, ["#2563EB", "#D97706", "#0D9488", "#7C3AED", "#DC2626"]))
    fig, ax = plt.subplots(figsize=(WIDTH, 1.95))
    for i, (stat, name) in enumerate(stats.items()):
        per90 = r[stat] / r["minutesPlayed"] * 90
        means = per90.groupby(r["league"]).mean()
        rel = (means / per90.mean() - 1) * 100
        ax.plot([rel.min(), rel.max()], [i, i], color="#D1D5DB", linewidth=2, zorder=1)
        for league, v in rel.items():
            ax.scatter(v, i, marker=markers[league], color=colors[league], s=22, zorder=2,
                       edgecolor="white", linewidth=0.5, label=short[league] if i == 0 else None)
    ax.axvline(0, color="#6B7280", linewidth=0.6)
    ax.set_yticks(range(len(stats)), stats.values())
    ax.invert_yaxis()
    ax.set_xlabel("League average per 90 vs the five-league average (%)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.42, -0.3), frameon=False,
              handletextpad=0.2, columnspacing=0.8)
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.5)
    ax.set_axisbelow(True)
    save(fig, "leagues")


def main_figure():
    main = pd.read_csv(RES / "main.csv")
    names = {"Random": "Random", "Per-90 z-scores + Euclidean (pooled leagues, no weighting)": "Per-90 z + Euclidean",
             "Percentiles + Euclidean (FBref-style)": "Percentiles + Euclidean",
             "z-scores + PCA + Euclidean (proposal plan)": "z + PCA + Euclidean",
             "Ours (weighting + league z-scores + cosine)": "Ours"}
    main = main[main["method"] != "Random"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH * 2.05, 1.45), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, setting in zip(axes, ("regular", "league_moved", "low")):
        values = main[f"{setting}_MRR"].to_numpy()
        stds = main[f"{setting}_MRR_std"].to_numpy()
        colors = [OURS if m.startswith("Ours") else GRAY for m in main["method"]]
        y = np.arange(len(main))
        ax.barh(y, values, xerr=stds, color=colors, height=0.62,
                error_kw={"elinewidth": 0.6, "capsize": 1.5, "ecolor": "#4B5563"})
        for yy, v, s in zip(y, values, stds):
            ax.text(v + s + 0.008, yy, f"{v:.3f}", va="center", fontsize=6.5)
        ax.set_title(LABELS[setting], loc="left")
        ax.set_xlim(0, values.max() * 1.32)
        ax.set_xlabel("MRR (higher is better)")
        ax.grid(axis="x", color="#E5E7EB", linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(np.arange(len(main)), [names[m] for m in main["method"]])
    axes[0].invert_yaxis()
    save(fig, "main")


def ablation_figure():
    abl = pd.read_csv(RES / "ablation.csv")
    base = abl.iloc[0]
    rows = abl.iloc[1:]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH * 2.05, 1.6), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, setting in zip(axes, ("regular", "league_moved")):
        change = (rows[f"{setting}_MRR"] - base[f"{setting}_MRR"]).to_numpy() / base[f"{setting}_MRR"] * 100
        y = np.arange(len(rows))
        ax.barh(y, change, color=["#4B5563" if c > 0 else GRAY for c in change], height=0.62)
        for yy, c in zip(y, change):
            ax.text(c + (0.6 if c >= 0 else -0.6), yy, f"{c:+.1f}%", va="center",
                    ha="left" if c >= 0 else "right", fontsize=6.5)
        ax.axvline(0, color="#4B5563", linewidth=0.6)
        ax.set_title(f"{LABELS[setting]} (ours: MRR {base[f'{setting}_MRR']:.3f})", loc="left")
        ax.set_xlabel("Change in MRR vs ours (%)")
        lim = max(abs(change).max() * 1.45, 5)
        ax.set_xlim(-lim, lim * 0.6)
        ax.grid(axis="x", color="#E5E7EB", linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(np.arange(len(rows)), rows["method"])
    axes[0].invert_yaxis()
    save(fig, "ablation")


def sensitivity_figure():
    k = pd.read_csv(RES / "sensitivity_k.csv")
    pca = pd.read_csv(RES / "sensitivity_pca.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH * 2.05, 1.75), gridspec_kw={"wspace": 0.25})
    x = np.arange(len(k))
    for setting, marker in (("regular", "o"), ("league_moved", "s"), ("low", "^")):
        v = k[f"{setting}_MRR"] / k[f"{setting}_MRR"].max()
        a.plot(x, v, color=SERIES[setting], marker=marker, markersize=4, linewidth=1.4,
               label=LABELS[setting])
    a.axvline(list(k["K"]).index(900), color="#6B7280", linewidth=0.6, linestyle=":")
    a.set_xticks(x, [f"{v:,}" for v in k["K"]], fontsize=6.5)
    a.legend(loc="lower right", frameon=False, handlelength=1.5)
    a.set_xlabel("K in minutes (default 900, dotted)")
    a.set_ylabel("MRR / best MRR")
    a.set_title("(a) Flat for K from 100 to 7,200, worse at K = 0", loc="left")
    a.grid(axis="y", color="#E5E7EB", linewidth=0.5)

    labels = [str(v) if v != "none" else "no PCA" for v in pca["variance"]]
    xb = np.arange(len(pca))
    b.plot(xb, pca["MRR"], color=OURS, marker="o", markersize=4, linewidth=1.4)
    b.fill_between(xb, pca["MRR"] - pca["MRR_std"], pca["MRR"] + pca["MRR_std"], color=OURS, alpha=0.12, linewidth=0)
    b.set_xticks(xb, labels)
    b.set_xlabel("Share of variance kept by PCA (all regulars)")
    b.set_ylabel("MRR")
    b.set_title("(b) Every PCA cut loses information", loc="left")
    b.grid(axis="y", color="#E5E7EB", linewidth=0.5)
    save(fig, "sensitivity")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    data = sim.load_dataset()
    minutes_figure(data)
    league_figure(data)
    main_figure()
    ablation_figure()
    sensitivity_figure()


if __name__ == "__main__":
    main()
