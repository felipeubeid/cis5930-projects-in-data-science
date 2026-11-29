"""SofaScore stats grouped into categories, in the order they appear in the final table,
and how the percentages and averages among them are calculated from the counts

Every stat column in the data is listed in exactly one category
(tests/test_build_dataset.py checks this against the real files)
"""
import pandas as pd

CATEGORIES = {
    "Playing time": [
        "appearances", "matchesStarted", "minutesPlayed", "totwAppearances",
    ],
    "Rating": [
        "rating", "totalRating", "countRating",
    ],
    "Attacking": [
        "goals", "assists", "goalsAssistsSum", "expectedGoals", "expectedAssists",
        "goalConversionPercentage", "scoringFrequency", "goalsFromInsideTheBox",
        "goalsFromOutsideTheBox", "headedGoals", "leftFootGoals", "rightFootGoals",
        "freeKickGoal", "bigChancesCreated", "bigChancesMissed", "hitWoodwork", "offsides",
    ],
    "Shooting": [
        "totalShots", "shotsOnTarget", "shotsOffTarget", "blockedShots",
        "shotsFromInsideTheBox", "shotsFromOutsideTheBox", "shotFromSetPiece",
    ],
    "Passing": [
        "totalPasses", "accuratePasses", "accuratePassesPercentage", "inaccuratePasses",
        "totalOwnHalfPasses", "accurateOwnHalfPasses", "totalOppositionHalfPasses",
        "accurateOppositionHalfPasses", "accurateFinalThirdPasses", "totalLongBalls",
        "accurateLongBalls", "accurateLongBallsPercentage", "totalChippedPasses",
        "accurateChippedPasses", "totalCross", "accurateCrosses", "accurateCrossesPercentage",
        "keyPasses", "passToAssist", "totalAttemptAssist",
    ],
    "Dribbling / possession": [
        "totalContest", "successfulDribbles", "successfulDribblesPercentage", "dispossessed",
        "possessionLost", "possessionWonAttThird", "touches", "ballRecovery", "dribbledPast",
    ],
    "Defensive": [
        "tackles", "tacklesWon", "tacklesWonPercentage", "interceptions", "clearances",
        "outfielderBlocks", "duelLost", "totalDuelsWon", "totalDuelsWonPercentage",
        "groundDuelsWon", "groundDuelsWonPercentage", "aerialDuelsWon",
        "aerialDuelsWonPercentage", "aerialLost", "errorLeadToGoal", "errorLeadToShot",
        "wasFouled", "fouls",
    ],
    "Penalties / set pieces": [
        "attemptPenaltyMiss", "attemptPenaltyPost", "attemptPenaltyTarget", "penaltiesTaken",
        "penaltyConceded", "penaltyConversion", "penaltyFaced", "penaltyGoals", "penaltySave",
        "penaltyWon", "setPieceConversion",
    ],
    "Discipline": [
        "yellowCards", "redCards", "directRedCards", "yellowRedCards", "ownGoals",
    ],
    "Goalkeeping": [
        "cleanSheet", "crossesNotClaimed", "goalsConceded", "goalsConcededInsideTheBox",
        "goalsConcededOutsideTheBox", "goalsPrevented", "goalKicks", "highClaims", "punches",
        "runsOut", "successfulRunsOut", "savedShotsFromInsideTheBox",
        "savedShotsFromOutsideTheBox", "saves", "savesCaught", "savesParried",
    ],
}

# All stat columns, category by category
STAT_COLUMNS = [stat for stats in CATEGORIES.values() for stat in stats]


# Stats that are ratios of other stats: recalculated from the counts, never summed
DERIVED_COLUMNS = [
    "accuratePassesPercentage", "accurateCrossesPercentage", "accurateLongBallsPercentage",
    "aerialDuelsWonPercentage", "groundDuelsWonPercentage", "totalDuelsWonPercentage",
    "successfulDribblesPercentage", "tacklesWonPercentage", "goalConversionPercentage",
    "penaltyConversion", "setPieceConversion", "rating", "scoringFrequency",
]


def percent(part: pd.Series, total: pd.Series) -> pd.Series:
    """part / total as a percentage, blank (NaN) when total is 0, rounded to 2 decimals"""
    return (part / total.where(total != 0) * 100).round(2)


def divide(part: pd.Series, total: pd.Series) -> pd.Series:
    """part / total, blank (NaN) when total is 0, rounded to 2 decimals"""
    return (part / total.where(total != 0)).round(2)


def recompute_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Recalculate SofaScore's percentages and averages from the counts (blank, not 0,
    when there's nothing to divide by). Checked against SofaScore's values to +-0.005"""
    df = df.copy()
    # passing
    df["accuratePassesPercentage"] = percent(df["accuratePasses"], df["totalPasses"])
    df["accurateCrossesPercentage"] = percent(df["accurateCrosses"], df["totalCross"])
    df["accurateLongBallsPercentage"] = percent(df["accurateLongBalls"], df["totalLongBalls"])
    # duels (ground duels lost isn't reported directly: duelLost - aerialLost)
    df["aerialDuelsWonPercentage"] = percent(df["aerialDuelsWon"],
                                             df["aerialDuelsWon"] + df["aerialLost"])
    df["groundDuelsWonPercentage"] = percent(df["groundDuelsWon"],
                                             df["groundDuelsWon"] + df["duelLost"] - df["aerialLost"])
    df["totalDuelsWonPercentage"] = percent(df["totalDuelsWon"],
                                            df["totalDuelsWon"] + df["duelLost"])
    # dribbling and defending
    df["successfulDribblesPercentage"] = percent(df["successfulDribbles"], df["totalContest"])
    df["tacklesWonPercentage"] = percent(df["tacklesWon"], df["tackles"])
    # shooting
    df["goalConversionPercentage"] = percent(df["goals"], df["totalShots"])
    df["penaltyConversion"] = percent(df["penaltyGoals"], df["penaltiesTaken"])
    df["setPieceConversion"] = percent(df["freeKickGoal"], df["shotFromSetPiece"])
    # averages
    df["rating"] = divide(df["totalRating"], df["countRating"])        # average match rating
    df["scoringFrequency"] = divide(df["minutesPlayed"], df["goals"])  # minutes per goal
    return df
