"""The player similarity model

    season totals -> per 90 -> minutes weighting -> standardize -> cosine similarity

  * per 90: counts per 90 minutes; percentages stay as they are
  * minutes weighting: each player's numbers are blended with the average of his league,
    season and position, trusting his own numbers more the more he played (K_MINUTES)
  * standardize: within each league-season-position, as z-scores or percentiles
  * cosine similarity: how alike two players' profiles are in shape (more passing than
    duelling, etc.), not in how extreme they are. Outfield players and goalkeepers apart

Only FEATURES decide who "plays like" whom. Every other stat stays available for filters
and explanations (e.g. headed goals, free-kick goals, conversion %)

    python -m src.similarity "Rodri"
    python -m src.similarity "Rodri" --season 25/26
"""
import argparse
import operator
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.sofascore_schema import DERIVED_COLUMNS, STAT_COLUMNS, recompute_derived

# Same file build_dataset.py writes. Not imported from there, so the model doesn't need
# ScraperFC installed (e.g. for the Streamlit app later)
DATASET_FILE = Path("data/processed/player_dataset.csv.gz")

K_MINUTES = 900          # minutes at which a player's own numbers and the average count equally
STANDARDIZE = "zscore"   # "zscore" or "percentile"
MIN_MINUTES = 450        # default minimum minutes for players in the results (not the target)
GROUP = ["league", "season", "position"]

# Stats that describe how an outfield player plays. Counts are compared per 90 minutes;
# percentages as they are. outfielderBlocks and ballRecovery aren't used: SofaScore lacks
# them for whole league-seasons, so players there couldn't be compared on them
OUTFIELD_FEATURES = [
    # shooting
    "expectedGoals", "shotsFromInsideTheBox", "shotsFromOutsideTheBox", "offsides",
    # chance creation
    "expectedAssists", "keyPasses", "bigChancesCreated",
    # passing
    "totalOwnHalfPasses", "totalOppositionHalfPasses", "accuratePassesPercentage",
    "accurateFinalThirdPasses", "totalLongBalls", "accurateLongBallsPercentage",
    "totalChippedPasses", "totalCross", "accurateCrossesPercentage",
    # on the ball
    "touches", "totalContest", "successfulDribblesPercentage", "possessionLost",
    "dispossessed", "wasFouled",
    # defending
    "tackles", "tacklesWonPercentage", "interceptions", "clearances",
    "possessionWonAttThird", "dribbledPast", "fouls",
    # duels
    "groundDuelsWon", "groundDuelsWonPercentage", "aerialDuelsWon", "aerialDuelsWonPercentage",
]

# Same idea for goalkeepers (goalKicks isn't used for the same reason as above)
GOALKEEPER_FEATURES = [
    # shot stopping
    "saves", "savedShotsFromInsideTheBox", "savedShotsFromOutsideTheBox", "savesParried",
    "goalsPrevented",
    # claiming and sweeping
    "highClaims", "punches", "runsOut",
    # distribution
    "totalPasses", "accuratePassesPercentage", "totalLongBalls", "accurateLongBallsPercentage",
]

def contains_any(col: pd.Series, text: str) -> pd.Series:
    """True where the text contains any of the comma-separated parts ("LW,RW": either winger)"""
    parts = [part.strip() for part in str(text).split(",") if part.strip()]
    return pd.concat([col.str.contains(part, case=False, regex=False, na=False) for part in parts],
                     axis=1).any(axis=1)


# Operators allowed in filters, e.g. ("age", "<", 25) or ("positions_detailed", "contains", "AM")
OPERATORS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le,
             ">": operator.gt, ">=": operator.ge, "in": lambda col, values: col.isin(values),
             "contains": contains_any}


def load_dataset() -> pd.DataFrame:
    data = pd.read_csv(DATASET_FILE, low_memory=False)
    birth = pd.to_datetime(data["date_of_birth"])
    age = ((pd.Timestamp(date.today()) - birth).dt.days // 365.25).astype("Int64")   # age today
    # European minutes in all seasons in the data, e.g. for "has Champions League experience"
    european = data.groupby("player_id")["minutes_continental"].transform("sum")
    extra = pd.concat([age.rename("age"), european.rename("minutes_continental_all_seasons")], axis=1)
    return pd.concat([data, extra], axis=1).copy()   # copy: one memory block, no pandas warnings


def with_per90(data: pd.DataFrame, fields) -> pd.DataFrame:
    """Add the "<stat>_per90" columns among `fields`, e.g. goals_per90 = goals per 90 league
    minutes (blank with 0 minutes). Other fields are ignored"""
    minutes = data["minutesPlayed"].where(data["minutesPlayed"] > 0)
    new = {f: data[f.removesuffix("_per90")] / minutes * 90
           for f in set(fields) if f.endswith("_per90") and f not in data}
    return data.assign(**new) if new else data


def per90(data: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """The features per 90 minutes; percentages stay as they are. Blank stays blank, and a
    player with 0 minutes gets blank (there's nothing to measure)"""
    minutes = data["minutesPlayed"].where(data["minutesPlayed"] > 0)
    out = pd.DataFrame(index=data.index)
    for feature in features:
        if feature.endswith("Percentage"):
            out[feature] = data[feature]
        else:
            out[feature] = data[feature] / minutes * 90
    return out


def weight_by_minutes(values: pd.DataFrame, minutes: pd.Series, groups: list[pd.Series]) -> pd.DataFrame:
    """Blend each player's values with his group's average, by minutes played:
        (minutes * own + K_MINUTES * group average) / (minutes + K_MINUTES)
    The group average is minutes-weighted, so regulars define it. A blank own value
    (0 minutes, or a percentage with no attempts) becomes the group average"""
    out = pd.DataFrame(index=values.index)
    for feature in values.columns:
        own = values[feature]
        played = minutes.where(own.notna(), 0)
        group_total = (own.fillna(0) * played).groupby(groups).transform("sum")
        group_minutes = played.groupby(groups).transform("sum")
        average = group_total / group_minutes
        out[feature] = (played * own.fillna(0) + K_MINUTES * average) / (played + K_MINUTES)
    return out


def standardize(values: pd.DataFrame, groups: list[pd.Series], method: str) -> pd.DataFrame:
    """Make every feature comparable within its group: z-scores (0 = group average,
    1 = one standard deviation above) or percentiles (centred, so 0 = group median)"""
    grouped = values.groupby(groups)
    if method == "zscore":
        spread = grouped.transform("std", ddof=0).replace(0, np.nan)
        return ((values - grouped.transform("mean")) / spread).fillna(0)
    if method == "percentile":
        return grouped.rank(pct=True) - 0.5
    raise ValueError(f"STANDARDIZE must be 'zscore' or 'percentile', not {method!r}")


@dataclass
class Model:
    data: pd.DataFrame          # the dataset (one row per player-season), plus "age"
    standardized: pd.DataFrame  # standardized features, same rows as data


def build_model(data: pd.DataFrame, method: str = STANDARDIZE) -> Model:
    """Prepare every player-season once: per 90, minutes weighting, standardize.
    Outfield players and goalkeepers have their own features; the other group's columns are
    0 and never compared (only players of the same position are)"""
    standardized = []
    for is_goalkeeper, features in ((False, OUTFIELD_FEATURES), (True, GOALKEEPER_FEATURES)):
        rows = data[(data["position"] == "G") == is_goalkeeper]
        groups = [rows[col] for col in GROUP]
        weighted = weight_by_minutes(per90(rows, features), rows["minutesPlayed"], groups)
        standardized.append(standardize(weighted, groups, method))
    return Model(data, pd.concat(standardized).reindex(data.index).fillna(0))


def plain(text: str) -> str:
    """Lowercase without accents, so "Mbappe" finds "Mbappé"."""
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


def find_player(model: Model, name: str) -> pd.DataFrame:
    """Rows of the player(s) whose name matches (exactly, else containing the text),
    ignoring case and accents"""
    names = model.data["player"].map(plain)
    exact = model.data[names == plain(name)]
    return exact if len(exact) else model.data[names.str.contains(plain(name), regex=False)]


def find_similar(model: Model, target_row: int, season: str | None = None, n: int = 5,
                 filters: list[tuple] = (), value_weight: float = 0.0,
                 min_minutes: int = MIN_MINUTES) -> pd.DataFrame:
    """The n players most similar to the player-season `target_row` (an index of model.data)

    Candidates play the same position (G/D/M/F) in `season` (default: the latest season),
    have at least `min_minutes` that season (below ~450 a profile is mostly noise; 0 = everyone),
    pass every filter (field, operator, value), and aren't the target player himself

    similarity = cosine similarity of the standardized profiles: 1 = same profile,
    0 = unrelated, below 0 = opposite.
    score = (1 - value_weight) * similarity + value_weight * value_score, where
    value_score is how much cheaper the candidate is than the target (0 = same price or more,
    1 = free). value_weight = 0 ranks by similarity alone"""
    data = with_per90(model.data, [field for field, _, _ in filters])
    target = data.loc[target_row]
    season = season or data["season"].max()

    candidates = ((data["position"] == target["position"]) & (data["season"] == season)
                  & (data["player_id"] != target["player_id"])
                  & (data["minutesPlayed"] >= min_minutes))
    for field, op, value in filters:
        candidates &= OPERATORS[op](data[field], value)
    pool = data[candidates]

    profiles = model.standardized.loc[pool.index].to_numpy()
    target_profile = model.standardized.loc[target_row].to_numpy()
    norms = np.linalg.norm(profiles, axis=1) * np.linalg.norm(target_profile)
    similarity = profiles @ target_profile / np.where(norms > 0, norms, np.nan)
    similarity = np.nan_to_num(similarity)          # an exactly average profile: unrelated (0)

    cheaper = 1 - (pool["market_value"] / target["market_value"]).clip(upper=1)
    value_score = cheaper.fillna(0)                 # unknown price: no bonus
    score = (1 - value_weight) * similarity + value_weight * value_score

    result = pool.assign(similarity=similarity.round(3), value_score=value_score.round(3),
                         score=score.round(3))
    return result.sort_values("score", ascending=False).head(n)


def combine_seasons(data: pd.DataFrame, seasons: list[str]) -> pd.DataFrame:
    """One row per player for several seasons together: counts and minutes added up,
    percentages and averages recalculated from them. Club, league, position and profile
    are from his latest season; "season" says which seasons, e.g. "25/26 + 26/27"."""
    rows = data[data["season"].isin(seasons)].sort_values("season")
    counts = [c for c in STAT_COLUMNS if c not in DERIVED_COLUMNS and c in rows] + ["minutes_continental"]
    latest = rows.groupby("player_id").tail(1).set_index("player_id").drop(columns=counts)
    totals = rows.groupby("player_id")[counts].sum(min_count=1)
    combined = recompute_derived(latest.join(totals).reset_index())
    return combined.assign(season=" + ".join(sorted(seasons)))


def search_players(data: pd.DataFrame, filters: list[tuple] = (), sort_by: str = "minutesPlayed",
                   ascending: bool = False, n: int = 5, seasons: list[str] | None = None,
                   min_minutes: int = MIN_MINUTES) -> pd.DataFrame:
    """Players with no target: those in `seasons` (default: the latest; several seasons are
    added together) with at least `min_minutes` who pass every filter, ranked by `sort_by`
    (highest first by default), e.g. the top scorers under 23"""
    seasons = seasons or [data["season"].max()]
    pool = combine_seasons(data, seasons) if len(seasons) > 1 else data[data["season"] == seasons[0]]
    pool = with_per90(pool, [field for field, _, _ in filters] + [sort_by])
    keep = pool["minutesPlayed"] >= min_minutes
    for field, op, value in filters:
        keep &= OPERATORS[op](pool[field], value)
    return pool[keep].sort_values(sort_by, ascending=ascending, na_position="last").head(n)


def explain(model: Model, target_row: int, candidate_row: int, n: int = 3) -> dict:
    """Which features make two player-seasons similar, and where they differ most, as
    (feature, target value, candidate value) in standardized units (0 = group average).
    'similar': among the target's 8 most distinctive features (furthest from average),
    the n where the candidate is closest. 'different': the n biggest gaps"""
    features = OUTFIELD_FEATURES if model.data.loc[target_row, "position"] != "G" else GOALKEEPER_FEATURES
    target = model.standardized.loc[target_row, features]
    candidate = model.standardized.loc[candidate_row, features]
    gap = (candidate - target).abs()
    distinctive = target.abs().sort_values(ascending=False).index[:8]
    similar = gap[distinctive].sort_values().index[:n]
    different = gap.sort_values(ascending=False).index[:n]
    return {key: [(f, round(target[f], 2), round(candidate[f], 2)) for f in features]
            for key, features in (("similar", similar), ("different", different))}


def main(name: str, season: str | None) -> None:
    model = build_model(load_dataset())
    rows = find_player(model, name)
    if season:
        rows = rows[rows["season"] == season]
    if rows.empty:
        raise SystemExit(f"No player found for {name!r}" + (f" in {season}" if season else ""))
    if rows["player_id"].nunique() > 1:
        options = rows.drop_duplicates("player_id")[["player", "team", "season"]]
        raise SystemExit(f"Several players match {name!r}:\n{options.to_string(index=False)}")

    target_row = rows.sort_values("season").index[-1]     # his latest season (or the one asked for)
    target = model.data.loc[target_row]
    print(f"Players like {target.player} ({target.position}, {target.team}, {target.season}), "
          f"in {model.data['season'].max()}, with {MIN_MINUTES}+ minutes.\n"
          f"Values in brackets: {target.player} vs the candidate, 0 = average for the position\n")
    result = find_similar(model, target_row)
    for row, player in result.iterrows():
        reasons = explain(model, target_row, row)
        print(f"  {player.player:25s} {player.team:25s} age {player.age:2d}  "
              f"{player.minutesPlayed:4.0f} min  similarity {player.similarity:.2f}")
        for key in ("similar", "different"):
            text = ", ".join(f"{f} ({t:+.1f} vs {c:+.1f})" for f, t, c in reasons[key])
            print(f"      {key + ':':10s} {text}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help='player name, e.g. "Rodri"')
    ap.add_argument("--season", help="the target's season, e.g. 25/26 (default: his latest)")
    args = ap.parse_args()
    main(args.name, args.season)
