"""Step 3: build the final table, data/processed/player_dataset.csv.gz

One row per player per domestic-league season, with:
  * his league stats: the model's input. Percentages and averages are recalculated from
    the counts, so that "nothing to divide by" (e.g. no crosses attempted) is blank instead
    of SofaScore's 0%
  * minutes_continental, continental_competitions: his European games that season for
    that same club (information only, not part of the stats)
  * his profile, from players.csv

Only reads files already downloaded by steps 1-2, so it takes seconds

    python -m src.build_dataset
"""
import pandas as pd

from src.scrape_player_details import PLAYERS_FILE
from src.sofascore_schema import STAT_COLUMNS, recompute_derived
from src.scrape_stats import (CONTINENTAL_COMPETITIONS, DOMESTIC_LEAGUES, PROCESSED_DIR,
                              SEASONS, stats_file)

DATASET_FILE = PROCESSED_DIR / "player_dataset.csv.gz"

# Columns that go first in the final table, in this order (the stats follow)
FIRST_COLUMNS = [
    "player", "player_id", "team", "team_id", "season", "league", "position",
    "positions_detailed", "date_of_birth", "height_cm", "preferred_foot", "nationality",
    "current_team", "current_team_id", "market_value",
    "minutes_continental", "continental_competitions",
]


def read_files(competitions: list[str]) -> pd.DataFrame:
    """All downloaded files of these competitions, for every season, in one table"""
    frames = []
    for season in SEASONS:
        for competition in competitions:
            path = stats_file(season, competition)
            if path.exists():
                frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True)


def add_continental(stats: pd.DataFrame, continental: pd.DataFrame) -> pd.DataFrame:
    """Add each player's European minutes and competitions that season (0 / blank if none).
    Matched by club too, so a player with rows in two leagues (a mid-season move) gets
    each club's European games on that club's row only"""
    keys = ["season", "player_id", "team_id"]
    europe = continental.groupby(keys, as_index=False).agg(
        minutes_continental=("minutesPlayed", "sum"),
        continental_competitions=("competition", lambda c: ", ".join(c.unique())))
    out = stats.merge(europe, on=keys, how="left")
    out["minutes_continental"] = out["minutes_continental"].fillna(0).astype(int)
    return out


def main() -> None:
    stats = read_files(DOMESTIC_LEAGUES).rename(columns={"competition": "league"})
    stats = recompute_derived(stats)
    stats = add_continental(stats, read_files(CONTINENTAL_COMPETITIONS))
    stats = stats.merge(pd.read_csv(PLAYERS_FILE), on="player_id", how="left")

    missing_profiles = stats["date_of_birth"].isna().sum()
    if missing_profiles:
        print(f"warning: {missing_profiles} rows have no profile (run src.scrape_player_details)")

    # Identity and profile columns first, then the stats by category
    leftover = [col for col in stats.columns if col not in FIRST_COLUMNS + STAT_COLUMNS]
    if leftover:
        print(f"warning: stats not in sofascore_schema.py, put at the end: {leftover}")
    dataset = stats[FIRST_COLUMNS + STAT_COLUMNS + leftover]

    DATASET_FILE.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(DATASET_FILE, index=False)
    for season, rows in dataset.groupby("season"):
        print(f"{season}: {len(rows)} player-seasons ({(rows.minutes_continental > 0).sum()} with European minutes)")
    print(f"saved -> {DATASET_FILE}")


if __name__ == "__main__":
    main()
