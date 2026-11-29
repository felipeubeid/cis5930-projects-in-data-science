"""Step 2: download each player's profile into data/raw/sofascore/players.csv
(detailed positions, date of birth, height, foot, nationality, current club, market value)

Players come from the domestic-league files of step 1. Only players not in players.csv yet
are downloaded, and each one is saved the moment it arrives, so a rerun or a crash never
repeats work. Delete players.csv to refresh everyone (e.g. for new market values).
SofaScore only has the *current* club and market value

    python -m src.scrape_player_details
"""
from datetime import datetime, timezone

import pandas as pd
from tqdm import tqdm

from src.scrape_stats import (DOMESTIC_LEAGUES, RAW_DIR, SEASONS, Blocked, close_browser,
                              get_json, stats_file)

PLAYERS_FILE = RAW_DIR / "sofascore" / "players.csv"


def to_date(seconds):
    """Unix timestamp -> 'YYYY-MM-DD', or None if missing"""
    if seconds is None:
        return None
    return datetime.fromtimestamp(seconds, timezone.utc).date().isoformat()


def flatten(p: dict) -> dict:
    """Keep the profile fields we use, as one flat row"""
    # "or {}" / "or []": use an empty value if SofaScore left the field out (e.g. no club)
    team = p.get("team") or {}
    country = p.get("country") or {}
    market_value = p.get("proposedMarketValueRaw") or {}
    positions = p.get("positionsDetailed") or []
    return {
        "player_id": p["id"],
        "positions_detailed": ", ".join(positions) if positions else None,   # e.g. "AM, MC, DM"
        "date_of_birth": to_date(p.get("dateOfBirthTimestamp")),
        "height_cm": p.get("height"),
        "preferred_foot": p.get("preferredFoot"),
        "nationality": country.get("name"),
        "current_team": team.get("name"),
        "current_team_id": team.get("id"),
        "market_value": market_value.get("value"),          # SofaScore reports EUR
    }


def main() -> None:
    # Every player in the domestic-league files, each once
    ids = []
    for season in SEASONS:
        for league in DOMESTIC_LEAGUES:
            path = stats_file(season, league)
            if path.exists():
                ids += pd.read_csv(path, usecols=["player_id"])["player_id"].tolist()
    ids = list(dict.fromkeys(ids))   # drop repeats, keep order

    # Players already saved by earlier runs
    saved = set()
    if PLAYERS_FILE.exists():
        saved = set(pd.read_csv(PLAYERS_FILE, usecols=["player_id"])["player_id"])
    todo = [pid for pid in ids if pid not in saved]
    print(f"{len(ids)} players, {len(ids) - len(todo)} already saved, downloading {len(todo)}")

    failed = []
    try:
        for pid in tqdm(todo, ncols=100):
            try:
                row = flatten(get_json(f"https://www.sofascore.com/api/v1/player/{pid}")["player"])
            except Blocked:  # SofaScore is blocking us: stop instead of trying every player
                print("\nSofaScore is blocking requests, so stopping. Everything so far is saved; "
                      "wait a few hours, then run again to continue.")
                break
            except Exception as e:  # keep going; a rerun retries the failures
                failed.append((pid, repr(e)[:120]))
                continue
            # Add the row right away, so a crash keeps everything so far
            PLAYERS_FILE.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([row]).to_csv(PLAYERS_FILE, mode="a", index=False,
                                       header=not PLAYERS_FILE.exists())
    finally:
        close_browser()

    if failed:
        print(f"{len(failed)} failed (rerun to retry): {failed[:5]}")


if __name__ == "__main__":
    main()
