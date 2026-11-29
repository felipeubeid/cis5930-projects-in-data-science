"""Evaluation of the similarity model (the numbers in the report's evaluation tables)

Test ("next-season retrieval"): a player's season is the query; all players at his position
in the NEXT season are the candidates, his own next season among them. A player's style
carries over between seasons, so a good similarity measure ranks his own next season near
the top. Three season pairs (22/23->23/24, 23/24->24/25, 24/25->25/26) act as three runs:
tables show mean ± std over them

Settings: "regular" (900+ minutes both seasons), "league_moved" (regulars who changed league),
"moved" (changed club), "low" (under 450 minutes in the query season)

    python -m eval.evaluate            # writes eval/results/*.csv (about 5 minutes)
    python -m eval.figures             # draws eval/figures/*.pdf from those results
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import src.similarity as sim

OUT = Path("eval/results")
PAIRS = [("22/23", "23/24"), ("23/24", "24/25"), ("24/25", "25/26")]
REGULAR = 900        # queries: 900+ league minutes in both seasons
POOL_MINUTES = 450   # candidates: 450+ minutes (the app's default)
RNG = np.random.default_rng(0)

# Same sections as the comments in OUTFIELD_FEATURES (for the equal-group-weight extension)
GROUPS = {
    "shooting": ["expectedGoals", "shotsFromInsideTheBox", "shotsFromOutsideTheBox", "offsides"],
    "creation": ["expectedAssists", "keyPasses", "bigChancesCreated"],
    "passing": ["totalOwnHalfPasses", "totalOppositionHalfPasses", "accuratePassesPercentage",
                "accurateFinalThirdPasses", "totalLongBalls", "accurateLongBallsPercentage",
                "totalChippedPasses", "totalCross", "accurateCrossesPercentage"],
    "on_ball": ["touches", "totalContest", "successfulDribblesPercentage", "possessionLost",
                "dispossessed", "wasFouled"],
    "defending": ["tackles", "tacklesWonPercentage", "interceptions", "clearances",
                  "possessionWonAttThird", "dribbledPast", "fouls"],
    "duels": ["groundDuelsWon", "groundDuelsWonPercentage", "aerialDuelsWon",
              "aerialDuelsWonPercentage"],
}


# ------------------------------------------------------------------ profiles
def profiles(data: pd.DataFrame, k=900, group=("league", "season", "position"), scale="zscore",
             pca=None, team_alpha=0.0, group_weights=False) -> pd.DataFrame:
    """One vector per player-season (rows = data.index). Outfield players and goalkeepers
    are built separately; the other group's columns are 0 and never compared"""
    sim.K_MINUTES = k
    parts = []
    for gk, features in ((False, sim.OUTFIELD_FEATURES), (True, sim.GOALKEEPER_FEATURES)):
        rows = data[(data["position"] == "G") == gk]
        groups = [rows[c] for c in group]
        weighted = sim.weight_by_minutes(sim.per90(rows, features), rows["minutesPlayed"], groups)
        scaled = sim.standardize(weighted, groups, scale)
        if team_alpha:   # subtract the club's (minutes-weighted) average profile
            w = rows["minutesPlayed"]
            key = [rows["team_id"], rows["season"]]
            team = scaled.mul(w, axis=0).groupby(key).transform("sum") \
                .div(w.groupby(key).transform("sum").replace(0, np.nan), axis=0).fillna(0)
            scaled = scaled - team_alpha * team
        if group_weights and not gk:
            for fs in GROUPS.values():
                scaled[fs] = scaled[fs] / np.sqrt(len(fs))
        if pca:
            scaled = pd.DataFrame(PCA(n_components=pca, svd_solver="full", random_state=0)
                                  .fit_transform(scaled), index=scaled.index)
        parts.append(scaled.add_prefix("gk_" if gk else "of_"))
    sim.K_MINUTES = 900
    return pd.concat(parts).reindex(data.index).fillna(0)


# ------------------------------------------------------------------ the test
def one_row_per_player(rows: pd.DataFrame) -> pd.DataFrame:
    """A player with two clubs in a season keeps the row with more minutes"""
    return rows.sort_values("minutesPlayed").groupby("player_id").tail(1)


def queries(data, s1, s2, setting="regular"):
    a = one_row_per_player(data[data["season"] == s1])
    b = one_row_per_player(data[data["season"] == s2])
    m = a.merge(b, on="player_id", suffixes=("_1", "_2"))
    m = m[(m["position_1"] == m["position_2"]) & (m["minutesPlayed_2"] >= REGULAR)]
    if setting == "regular":
        m = m[m["minutesPlayed_1"] >= REGULAR]
    elif setting == "low":
        m = m[(m["minutesPlayed_1"] > 0) & (m["minutesPlayed_1"] < POOL_MINUTES)]
    elif setting == "moved":        # changed club
        m = m[(m["minutesPlayed_1"] >= REGULAR) & (m["team_id_1"] != m["team_id_2"])]
    elif setting == "league_moved": # changed league: the league's own "fingerprint" can't help
        m = m[(m["minutesPlayed_1"] >= REGULAR) & (m["league_1"] != m["league_2"])]
    return m


def ranks(data, X, distance="cosine", setting="regular", pairs=PAIRS, random=False):
    """Rank of each query's own next season among the candidates. One DataFrame per pair"""
    V = X.to_numpy(dtype=float)
    pos = {i: n for n, i in enumerate(data.index)}
    if distance == "cosine":
        V = V / np.clip(np.linalg.norm(V, axis=1, keepdims=True), 1e-12, None)
    out = []
    for s1, s2 in pairs:
        q = queries(data, s1, s2, setting)
        pool_all = one_row_per_player(data[(data["season"] == s2) & (data["minutesPlayed"] >= POOL_MINUTES)])
        rows = []
        for position, qp in q.groupby("position_1"):
            pool = pool_all[pool_all["position"] == position]
            P = V[[pos[i] for i in pool.index]]
            where = {pid: n for n, pid in enumerate(pool["player_id"])}
            for _, r in qp.iterrows():
                me = where[r["player_id"]]
                if random:
                    score = RNG.random(len(pool))
                elif distance == "cosine":
                    score = P @ V[pos[r["row_1"]]]
                else:
                    score = -np.linalg.norm(P - V[pos[r["row_1"]]], axis=1)
                rows.append((position, (score > score[me]).sum() + 1, len(pool),
                             r["minutesPlayed_1"]))
        out.append(pd.DataFrame(rows, columns=["position", "rank", "pool", "minutes_1"]))
    return out


def league_share(data, X, distance="cosine", seasons=("23/24", "24/25", "25/26")):
    """Share of a regular player's top 5 (same season) that plays in his own league,
    and that share in the whole candidate pool. Equal = no league bias"""
    V = X.to_numpy(dtype=float)
    if distance == "cosine":
        V = V / np.clip(np.linalg.norm(V, axis=1, keepdims=True), 1e-12, None)
    pos = {i: n for n, i in enumerate(data.index)}
    top_share, pool_share = [], []
    for season in seasons:
        q_all = one_row_per_player(data[(data["season"] == season) & (data["minutesPlayed"] >= REGULAR)])
        pool_all = one_row_per_player(data[(data["season"] == season) & (data["minutesPlayed"] >= POOL_MINUTES)])
        for position, q in q_all.groupby("position"):
            pool = pool_all[pool_all["position"] == position]
            P = V[[pos[i] for i in pool.index]]
            leagues, ids = pool["league"].to_numpy(), pool["player_id"].to_numpy()
            for i, r in q.iterrows():
                score = P @ V[pos[i]] if distance == "cosine" else -np.linalg.norm(P - V[pos[i]], axis=1)
                score[ids == r["player_id"]] = -np.inf
                top = np.argsort(-score)[:5]
                top_share.append(np.mean(leagues[top] == r["league"]))
                pool_share.append(np.mean(leagues[ids != r["player_id"]] == r["league"]))
    return 100 * np.mean(top_share), 100 * np.mean(pool_share)


def metrics(r: pd.DataFrame) -> dict:
    return {"Hit@1": (r["rank"] == 1).mean() * 100, "Hit@5": (r["rank"] <= 5).mean() * 100,
            "Hit@10": (r["rank"] <= 10).mean() * 100, "MRR": (1 / r["rank"]).mean(),
            "MedRank": r["rank"].median(), "n": len(r)}


def summarize(name, runs) -> dict:
    per_run = pd.DataFrame([metrics(r) for r in runs])
    row = {"method": name}
    for c in per_run.columns:
        row[c] = per_run[c].mean()
        row[c + "_std"] = per_run[c].std(ddof=0)
    return row


# ------------------------------------------------------------------ main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = sim.load_dataset()
    data = data.assign(row=data.index)   # carried through the merge in queries() as row_1, row_2
    league_group = ("league", "season", "position")
    pooled = ("season", "position")

    t = time.perf_counter()
    ours = profiles(data)
    build_seconds = time.perf_counter() - t

    # Main comparison: baselines vs ours (regular players)
    methods = {
        "Random": (ours, "cosine", True),
        "Per-90 z-scores + Euclidean (pooled leagues, no weighting)":
            (profiles(data, k=0, group=pooled), "euclidean", False),
        "Percentiles + Euclidean (FBref-style)":
            (profiles(data, k=0, group=pooled, scale="percentile"), "euclidean", False),
        "z-scores + PCA + Euclidean (proposal plan)":
            (profiles(data, k=0, pca=0.9), "euclidean", False),
        "Ours (weighting + league z-scores + cosine)": (ours, "cosine", False),
    }
    main_rows = []
    for name, (X, dist, rnd) in methods.items():
        row = {"method": name}
        for setting in ("regular", "league_moved", "moved", "low"):
            sm = summarize(name, ranks(data, X, dist, setting, random=rnd))
            row |= {f"{setting}_{k}": v for k, v in sm.items() if k != "method"}
        if not rnd:
            row["league_share_top5"], row["league_share_pool"] = league_share(data, X, dist)
        main_rows.append(row)
    pd.DataFrame(main_rows).to_csv(OUT / "main.csv", index=False)

    # Ablation: remove (or swap) one component of ours at a time
    ablations = {
        "Ours": (ours, "cosine"),
        "w/o minutes weighting (K=0)": (profiles(data, k=0), "cosine"),
        "w/o league grouping (pooled z-scores)": (profiles(data, group=pooled), "cosine"),
        "percentiles instead of z-scores": (profiles(data, scale="percentile"), "cosine"),
        "Euclidean instead of cosine": (ours, "euclidean"),
        "+ PCA (90% variance)": (profiles(data, pca=0.9), "cosine"),
        "+ team-style adjustment (0.5)": (profiles(data, team_alpha=0.5), "cosine"),
        "+ equal weight per stat group": (profiles(data, group_weights=True), "cosine"),
    }
    abl = []
    for name, (X, dist) in ablations.items():
        row = {"method": name}
        for setting in ("regular", "league_moved", "low"):
            sm = summarize(name, ranks(data, X, dist, setting))
            row |= {f"{setting}_{k}": v for k, v in sm.items() if k != "method"}
        row["league_share_top5"], _ = league_share(data, X, dist)
        abl.append(row)
    pd.DataFrame(abl).to_csv(OUT / "ablation.csv", index=False)

    # Per position (ours)
    runs = ranks(data, ours, "cosine", "regular")
    per_pos = []
    for p in "GDMF":
        per_pos.append(summarize(p, [r[r["position"] == p] for r in runs])
                       | {"pool": np.mean([r.loc[r["position"] == p, "pool"].mean() for r in runs])})
    pd.DataFrame(per_pos).to_csv(OUT / "per_position.csv", index=False)

    # Sensitivity: K (regular and low-minute queries)
    sens = []
    for k in [0, 100, 300, 600, 900, 1800, 3600, 7200]:
        X = profiles(data, k=k)
        row = {"K": k}
        for setting in ("regular", "league_moved", "low"):
            sm = summarize("", ranks(data, X, "cosine", setting))
            row |= {f"{setting}_{m}": sm[m] for m in ("MRR", "MRR_std", "Hit@5", "Hit@5_std")}
        sens.append(row)
    pd.DataFrame(sens).to_csv(OUT / "sensitivity_k.csv", index=False)

    # Sensitivity: PCA variance kept (cosine)
    pcs = []
    for v in [0.6, 0.7, 0.8, 0.9, 0.95, 0.99, None]:
        X = ours if v is None else profiles(data, pca=v)
        pcs.append({"variance": "none" if v is None else v,
                    **{m: val for m, val in summarize("", ranks(data, X, "cosine", "regular")).items()
                       if m in ("MRR", "Hit@5", "MRR_std", "Hit@5_std")}})
    pd.DataFrame(pcs).to_csv(OUT / "sensitivity_pca.csv", index=False)

    # Reliability of a profile by minutes: a regular query, his own next season with few minutes
    rel = []
    for s1, s2 in PAIRS:
        a = one_row_per_player(data[data["season"] == s1])
        b = one_row_per_player(data[data["season"] == s2])
        m = a.merge(b, on="player_id", suffixes=("_1", "_2"))
        m = m[(m["position_1"] == m["position_2"]) & (m["minutesPlayed_1"] >= REGULAR) & (m["minutesPlayed_2"] > 0)]
        V = ours.to_numpy(); V = V / np.clip(np.linalg.norm(V, axis=1, keepdims=True), 1e-12, None)
        pos = {i: n for n, i in enumerate(data.index)}
        for position, mp in m.groupby("position_1"):
            pool = one_row_per_player(data[(data["season"] == s2) & (data["position"] == position)])
            P = V[[pos[i] for i in pool.index]]
            where = {pid: n for n, pid in enumerate(pool["player_id"])}
            for _, r in mp.iterrows():
                score = P @ V[pos[r["row_1"]]]
                me = where[r["player_id"]]
                rel.append((r["minutesPlayed_2"], (score > score[me]).sum() + 1, len(pool)))
    rel = pd.DataFrame(rel, columns=["minutes", "rank", "pool"])
    rel["bin"] = pd.cut(rel["minutes"], [0, 180, 450, 900, 1800, 4000],
                        labels=["1-180", "181-450", "451-900", "901-1800", "1801+"])
    rel.groupby("bin", observed=True).agg(median_rank=("rank", "median"), n=("rank", "size"),
                                          pool=("pool", "mean")).to_csv(OUT / "reliability.csv")

    # Efficiency
    t = time.perf_counter()
    model = sim.build_model(data)
    target = data.index[(data["player"] == "Rodri") & (data["season"] == "26/27")][0]
    built = time.perf_counter() - t
    t = time.perf_counter()
    for _ in range(100):
        sim.find_similar(model, target)
    query_ms = (time.perf_counter() - t) * 10
    pd.DataFrame([{"profiles_seconds": build_seconds, "build_model_seconds": built,
                   "query_ms": query_ms, "rows": len(data)}]).to_csv(OUT / "efficiency.csv", index=False)
    print(pd.DataFrame(main_rows)[["method", "regular_MRR", "league_moved_MRR", "low_MRR",
                                   "league_share_top5"]].round(3).to_string())


if __name__ == "__main__":
    main()
