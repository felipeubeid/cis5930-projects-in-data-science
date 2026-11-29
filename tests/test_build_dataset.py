import math

import pandas as pd
import pytest

import src.build_dataset as build
from src.scrape_stats import RAW_DIR
from src.sofascore_schema import STAT_COLUMNS

# Every count recompute_derived() divides (real SofaScore data always has them)
COUNT_STATS = [
    "goals", "totalShots", "accuratePasses", "totalPasses", "accurateCrosses", "totalCross",
    "accurateLongBalls", "totalLongBalls", "aerialDuelsWon", "aerialLost", "groundDuelsWon",
    "totalDuelsWon", "duelLost", "successfulDribbles", "totalContest", "tacklesWon", "tackles",
    "penaltyGoals", "penaltiesTaken", "freeKickGoal", "shotFromSetPiece", "countRating",
    "totalRating", "minutesPlayed",
]


def stats_row(**stats):
    """One fake stats row: every count starts at 0, then `stats` overrides some of them"""
    row = {stat: 0 for stat in COUNT_STATS}
    row.update(stats)
    return row


def test_percentages_and_averages_recomputed():
    df = pd.DataFrame([stats_row(accuratePasses=504, totalPasses=598, totalRating=190.0,
                                 countRating=25, minutesPlayed=1735, goals=6)])
    out = build.recompute_derived(df).iloc[0]
    assert out.accuratePassesPercentage == 84.28      # SofaScore shows 84.28 for this player
    assert out.rating == 7.6
    assert out.scoringFrequency == round(1735 / 6, 2)


def test_nothing_to_divide_is_blank_not_zero():
    out = build.recompute_derived(pd.DataFrame([stats_row(minutesPlayed=90)])).iloc[0]
    assert math.isnan(out.accurateCrossesPercentage)   # no crosses attempted
    assert math.isnan(out.scoringFrequency)            # no goals


def test_continental_minutes_summed_and_zero_without_europe():
    stats = pd.DataFrame([{"season": "24/25", "player_id": 1, "team_id": 10},
                          {"season": "24/25", "player_id": 2, "team_id": 10}])
    continental = pd.DataFrame([
        {"season": "24/25", "player_id": 1, "team_id": 10, "competition": "UEFA Champions League", "minutesPlayed": 600},
        {"season": "24/25", "player_id": 1, "team_id": 10, "competition": "UEFA Europa League", "minutesPlayed": 180},
        {"season": "24/25", "player_id": 99, "team_id": 50, "competition": "UEFA Europa League", "minutesPlayed": 900},
    ])
    out = build.add_continental(stats, continental).set_index("player_id")
    assert out.loc[1, "minutes_continental"] == 780
    assert out.loc[1, "continental_competitions"] == "UEFA Champions League, UEFA Europa League"
    assert out.loc[2, "minutes_continental"] == 0
    assert 99 not in out.index                      # Europe-only players aren't added


def test_continental_minutes_go_to_the_club_he_played_them_for():
    # Moved mid-season from club 10 (league A) to club 20 (league B), UCL games for both
    stats = pd.DataFrame([{"season": "25/26", "player_id": 1, "team_id": 10, "league": "A"},
                          {"season": "25/26", "player_id": 1, "team_id": 20, "league": "B"}])
    continental = pd.DataFrame([
        {"season": "25/26", "player_id": 1, "team_id": 10, "competition": "UEFA Champions League", "minutesPlayed": 450},
        {"season": "25/26", "player_id": 1, "team_id": 20, "competition": "UEFA Champions League", "minutesPlayed": 270},
    ])
    out = build.add_continental(stats, continental).set_index("league")
    assert out.loc["A", "minutes_continental"] == 450
    assert out.loc["B", "minutes_continental"] == 270


def test_schema_lists_every_stat_exactly_once():
    files = list((RAW_DIR / "sofascore" / "stats").glob("*/*.csv.gz"))
    if not files:
        pytest.skip("no downloaded stats yet (run src.scrape_stats)")
    columns = set()
    for path in files:
        columns |= set(pd.read_csv(path, nrows=1).columns)
    identity = {"season", "competition", "player_id", "player", "team_id", "team", "position"}
    assert len(STAT_COLUMNS) == len(set(STAT_COLUMNS))          # no stat in two categories
    assert set(STAT_COLUMNS) == columns - identity              # every stat, nothing extra
