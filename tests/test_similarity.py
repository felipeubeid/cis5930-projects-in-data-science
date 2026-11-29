import math

import numpy as np
import pandas as pd

from src.similarity import (GOALKEEPER_FEATURES, K_MINUTES, OPERATORS, OUTFIELD_FEATURES, build_model,
                            explain, find_similar, per90, standardize, weight_by_minutes)
from src.sofascore_schema import STAT_COLUMNS


def test_features_are_real_stats_listed_once():
    for features in (OUTFIELD_FEATURES, GOALKEEPER_FEATURES):
        assert len(features) == len(set(features))
        assert set(features) <= set(STAT_COLUMNS)


def test_per90_converts_counts_and_keeps_percentages():
    data = pd.DataFrame({"minutesPlayed": [2958, 0], "expectedGoals": [25.43, 0.0],
                         "accuratePassesPercentage": [65.62, None]})
    out = per90(data, ["expectedGoals", "accuratePassesPercentage"])
    assert round(out.loc[0, "expectedGoals"], 3) == round(25.43 / 2958 * 90, 3)   # Haaland 25/26
    assert out.loc[0, "accuratePassesPercentage"] == 65.62                       # unchanged
    assert math.isnan(out.loc[1, "expectedGoals"])                               # 0 minutes -> blank


def test_minutes_weighting_blends_with_group_average():
    values = pd.DataFrame({"x": [1.0, 0.0, None, 5.0]})
    minutes = pd.Series([900, 900, 0, 900])
    groups = [pd.Series(["a", "a", "a", "b"])]
    out = weight_by_minutes(values, minutes, groups)["x"]
    # group "a" average (minutes-weighted) = 0.5; 900 minutes = K_MINUTES -> halfway
    assert K_MINUTES == 900
    assert out[0] == 0.75 and out[1] == 0.25
    assert out[2] == 0.5            # no data -> the group average
    assert out[3] == 5.0            # alone in his group -> his own value


def test_zscores_are_within_group():
    values = pd.DataFrame({"x": [1.0, 3.0, 100.0, 300.0]})
    groups = [pd.Series(["a", "a", "b", "b"])]
    z = standardize(values, groups, "zscore")["x"]
    assert list(z) == [-1.0, 1.0, -1.0, 1.0]     # same place in their group, same score


def with_all_stats(data: pd.DataFrame) -> pd.DataFrame:
    """Add every stat column the data doesn't have yet, as 0"""
    missing = [c for c in STAT_COLUMNS + ["minutes_continental"] if c not in data]
    return pd.concat([data, pd.DataFrame(0, index=data.index, columns=missing)], axis=1)


def fake_dataset(rows_per_position=30, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for position in "GDMF":
        n = rows_per_position
        features = GOALKEEPER_FEATURES if position == "G" else OUTFIELD_FEATURES
        df = pd.DataFrame(rng.uniform(1, 50, (n, len(features))), columns=features)
        df["player"] = [f"{position}{i}" for i in range(n)]
        df["player_id"] = [f"{position}{i}" for i in range(n)]
        df["position"] = position
        df["league"] = "L"
        df["team"] = [f"Team {i % 5}" for i in range(n)]
        df["positions_detailed"] = "MC"
        df["season"] = ["25/26" if i < n // 2 else "26/27" for i in range(n)]
        df["minutesPlayed"] = rng.integers(0, 3000, n)
        df["market_value"] = rng.uniform(1e6, 1e8, n)
        df["age"] = rng.integers(17, 36, n)
        frames.append(df)
    return with_all_stats(pd.concat(frames, ignore_index=True))


def test_find_similar_respects_position_season_target_and_filters():
    model = build_model(fake_dataset())
    target = 20                          # a goalkeeper in 26/27
    result = find_similar(model, target, filters=[("age", "<", 30)], min_minutes=0)
    data = model.data
    assert len(result) == 5
    assert (result["position"] == "G").all() and (result["season"] == "26/27").all()
    assert data.loc[target, "player_id"] not in set(result["player_id"])
    assert (result["age"] < 30).all()
    assert result["similarity"].is_monotonic_decreasing
    # an exact copy of the target is the most similar player, with similarity 1
    copy = data.loc[[target]].assign(player_id="copy")
    model = build_model(pd.concat([data, copy], ignore_index=True))
    best = find_similar(model, target, min_minutes=0).iloc[0]
    assert best["player_id"] == "copy" and best["similarity"] == 1.0


def test_min_minutes_applies_to_candidates_not_target():
    data = fake_dataset()
    target = 20
    data.loc[target, "minutesPlayed"] = 10           # a target with almost no minutes still works
    result = find_similar(build_model(data), target, n=100, min_minutes=450)
    assert len(result) > 0 and (result["minutesPlayed"] >= 450).all()


def test_value_weight_prefers_cheaper_players():
    model = build_model(fake_dataset())
    target = 50                          # a defender in 26/27
    price = model.data.loc[target, "market_value"]
    ranked = find_similar(model, target, n=100, value_weight=1.0, min_minutes=0)
    cheaper = ranked["market_value"] < price
    assert cheaper.sum() > 0
    assert cheaper.iloc[:cheaper.sum()].all()                    # cheaper players come first
    assert ranked.loc[cheaper, "market_value"].is_monotonic_increasing   # cheapest first


def test_explain_returns_values():
    model = build_model(fake_dataset())
    reasons = explain(model, 50, 51)
    assert len(reasons["similar"]) == 3 and len(reasons["different"]) == 3
    feature, target_value, candidate_value = reasons["different"][0]
    assert feature in OUTFIELD_FEATURES
    assert abs(target_value - candidate_value) == max(abs(t - c) for _, t, c in reasons["different"])


def test_combine_seasons_adds_counts_and_recalculates_percentages():
    from src.similarity import combine_seasons
    data = pd.DataFrame({"player_id": [1, 1], "player": ["A", "A"], "season": ["25/26", "26/27"],
                         "team": ["Old", "New"], "minutesPlayed": [900, 450],
                         "goals": [10, 5], "totalShots": [40, 10], "minutes_continental": [0, 90]})
    data = with_all_stats(data)
    row = combine_seasons(data, ["25/26", "26/27"]).iloc[0]
    assert (row["goals"], row["minutesPlayed"], row["minutes_continental"]) == (15, 1350, 90)
    assert row["goalConversionPercentage"] == 30.0          # 15 / 50, not the average of 25% and 50%
    assert row["team"] == "New" and row["season"] == "25/26 + 26/27"


def test_contains_matches_any_code_in_a_comma_list():
    positions = pd.Series(["LW, RW", "RW, ST", "ST", "MC", None])
    assert OPERATORS["contains"](positions, "LW,RW").tolist() == [True, True, False, False, False]
    assert OPERATORS["contains"](positions, "st").tolist() == [False, True, True, False, False]
