"""Time and memory of StyleScout and the baselines, on the same machine

Build: computing every player-season's profile (median of 5 runs) and the peak memory it
takes. Query: scoring one player against all midfielders of 2025/26 with 450+ minutes and
picking the top five (mean over 200 queries from 2024/25)

    python -m eval.efficiency          # writes eval/results/efficiency_methods.csv
"""
import time
import tracemalloc

import numpy as np
import pandas as pd

import src.similarity as sim
from eval.evaluate import OUT, POOL_MINUTES, one_row_per_player, profiles

POOLED = ("season", "position")
METHODS = {
    "Per-90 z + Euclidean": (dict(k=0, group=POOLED), "euclidean"),
    "Percentiles + Euclidean": (dict(k=0, group=POOLED, scale="percentile"), "euclidean"),
    "z + PCA + Euclidean": (dict(k=0, pca=0.9), "euclidean"),
    "StyleScout": (dict(), "cosine"),
}


def query_ms(data, X, distance, n=200):
    V = X.to_numpy(dtype=float)
    if distance == "cosine":
        V = V / np.clip(np.linalg.norm(V, axis=1, keepdims=True), 1e-12, None)
    pos = {i: k for k, i in enumerate(data.index)}
    pool = one_row_per_player(data[(data["season"] == "25/26") & (data["position"] == "M")
                                   & (data["minutesPlayed"] >= POOL_MINUTES)])
    P = V[[pos[i] for i in pool.index]]
    asked = data[(data["season"] == "24/25") & (data["position"] == "M")].index[:n]
    t = time.perf_counter()
    for i in asked:
        q = V[pos[i]]
        score = P @ q if distance == "cosine" else -np.linalg.norm(P - q, axis=1)
        np.argpartition(-score, 5)[:5]
    return (time.perf_counter() - t) / len(asked) * 1000, len(pool)


def main():
    data = sim.load_dataset()
    rows = []
    for name, (kwargs, distance) in METHODS.items():
        times = []
        for _ in range(5):
            t = time.perf_counter()
            X = profiles(data, **kwargs)
            times.append(time.perf_counter() - t)
        tracemalloc.start()
        profiles(data, **kwargs)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        ms, pool = query_ms(data, X, distance)
        rows.append({"method": name, "build_seconds": np.median(times), "peak_mb": peak / 2**20,
                     "profile_mb": X.to_numpy(dtype=float).nbytes / 2**20,
                     "dims": X.shape[1], "query_ms": ms, "pool": pool})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "efficiency_methods.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
