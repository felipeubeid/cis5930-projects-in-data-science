"""Step 1: download season totals for every player, per competition and season

Saves one gzip-compressed CSV per season and competition, e.g.
data/raw/sofascore/stats/24-25/england_premier_league.csv.gz

Seasons already downloaded are skipped, except CURRENT_SEASON, which is re-downloaded on
every run to pick up new matches. --season re-downloads just that one season

    python -m src.scrape_stats
    python -m src.scrape_stats --season 25/26
"""
import argparse
import functools
import json
import time
from pathlib import Path

import pandas as pd
import ScraperFC.sofascore as sf
from botasaurus_driver import Driver
from ScraperFC import Sofascore
from ScraperFC.scraperfc_exceptions import InvalidYearException

# ============================================================
# SETTINGS (competition names must match ScraperFC's list)
# ============================================================

# From 2022/23, the first season with xG/xA on SofaScore, so every season has the same stats
SEASONS = ["22/23", "23/24", "24/25", "25/26", "26/27"]

# Still being played: re-downloaded on every run to pick up new matches
CURRENT_SEASON = "26/27"

# The model uses domestic-league stats only. Players are only included if their league is
# listed here, so e.g. Benfica or PSV players are left out unless "Portugal Primeira Liga" or
# "Netherlands Eredivisie" is added
DOMESTIC_LEAGUES = [
    "England Premier League",
    "Spain La Liga",
    "Germany Bundesliga",
    "Italy Serie A",
    "France Ligue 1",
]

# Only used to count each player's European minutes (information, not model input)
CONTINENTAL_COMPETITIONS = [
    "UEFA Champions League",
    "UEFA Europa League",
    "UEFA Conference League",
]

# Scraped one group at a time so each row gets a position (the stats don't include one)
POSITION_GROUPS = {"Goalkeepers": "G", "Defenders": "D", "Midfielders": "M", "Forwards": "F"}

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def stats_file(season: str, competition: str) -> Path:
    """Where a competition-season is saved, e.g.
    ("24/25", "UEFA Champions League") -> data/raw/sofascore/stats/24-25/uefa_champions_league.csv.gz"""
    def slug(text: str) -> str:
        return text.lower().replace("/", "-").replace(" ", "_").replace(".", "_")
    return RAW_DIR / "sofascore" / "stats" / slug(season) / f"{slug(competition)}.csv.gz"


# ============================================================
# Fetching from SofaScore
#
# ScraperFC builds every SofaScore URL and reads the results, and every request goes
# through sf.botasaurus_browser_get_json. We replace that function with get_json() below:
#   1. it sends the request to www.sofascore.com instead of api.sofascore.com (which
#      SofaScore refuses from this Mac), without a trailing "/"
#   2. it reuses one Chrome for all requests instead of starting a new Chrome each time
#      (much faster, and avoids Chrome's occasional "Failed to establish a connection")
#   3. if a request fails, it restarts Chrome and retries (up to 3 tries)
#   4. it pauses briefly before every request, and if SofaScore's bot protection answers
#      with a "challenge" (too many requests), it waits a few minutes and retries
# ============================================================

REQUEST_PAUSE = 5        # seconds before each request: SofaScore blocked ~1,100 requests/hour at 3 s
CHALLENGE_WAIT = 300     # seconds to wait after a "challenge" before retrying

_browser = None   # the shared Chrome, started on the first request


class Blocked(RuntimeError):
    """SofaScore's bot protection keeps refusing requests: stop and try again later"""


def get_json(url: str) -> dict:
    """Fetch a SofaScore API URL with the shared Chrome and return the JSON"""
    global _browser
    url = url.replace("https://api.sofascore.com", "https://www.sofascore.com")
    url = url.replace("/?", "?")       # a "/" just before the "?..." part
    if url.endswith("/"):              # a "/" at the very end
        url = url[:-1]

    for attempt in range(1, 4):
        time.sleep(REQUEST_PAUSE)
        try:
            if _browser is None:
                _browser = Driver(headless=True, block_images_and_css=True)
            _browser.get(url)
            response = json.loads(_browser.page_text)
        except Exception as e:
            if attempt == 3:
                raise
            print(f"  browser error ({type(e).__name__}), restarting Chrome, retry in {10 * attempt}s...")
            close_browser()
            time.sleep(10 * attempt)
            continue

        # Anything but a bot "challenge" (data, or another error) is final
        if response.get("error", {}).get("reason") != "challenge" or attempt == 3:
            break
        print(f"  SofaScore challenge (too many requests), restarting Chrome, "
              f"retry in {CHALLENGE_WAIT // 60} min...")
        close_browser()
        time.sleep(CHALLENGE_WAIT)

    if response.get("error", {}).get("reason") == "challenge":
        raise Blocked(f"SofaScore is blocking requests (challenge) at {url}")
    if "error" in response:
        raise RuntimeError(f"SofaScore refused {url}: {response['error']}")
    return response


def close_browser() -> None:
    """Close the shared Chrome (call at the end of a script)"""
    global _browser
    if _browser is not None:
        try:
            _browser.close()
        except Exception:
            pass   # Chrome already crashed: nothing left to close
        _browser = None


# Make ScraperFC use get_json() for all its SofaScore requests
sf.botasaurus_browser_get_json = get_json

# ScraperFC downloads a competition's list of seasons again on every call (once per position
# group and season). Remember each answer instead, so it's downloaded once per run
Sofascore.get_valid_seasons = functools.cache(Sofascore.get_valid_seasons)

# ============================================================


def scrape_competition_season(sfc: Sofascore, competition: str, season: str) -> pd.DataFrame:
    """Season totals for every player in one competition-season, one position group at a time"""
    frames = []
    for group, code in POSITION_GROUPS.items():
        df = sfc.scrape_player_league_stats(season, competition, accumulation="total",
                                            selected_positions=[group])
        if df.empty:
            continue
        df = df.rename(columns={"player id": "player_id", "team id": "team_id"})
        df.insert(0, "position", code)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "competition", competition)
    out.insert(0, "season", season)
    return out


def main(only_season: str | None = None) -> None:
    if only_season is not None and only_season not in SEASONS:
        raise SystemExit(f"--season {only_season} is not in SEASONS {SEASONS}")
    seasons = [only_season] if only_season else SEASONS

    sfc = Sofascore()
    try:
        for competition in DOMESTIC_LEAGUES + CONTINENTAL_COMPETITIONS:
            for season in seasons:
                path = stats_file(season, competition)
                # Skip seasons already downloaded, except the current one or one asked for
                if path.exists() and season != CURRENT_SEASON and only_season is None:
                    print(f"skip  {season} {competition} (already downloaded)")
                    continue
                try:
                    df = scrape_competition_season(sfc, competition, season)
                except InvalidYearException:
                    print(f"skip  {season} {competition} (season not on SofaScore)")
                    continue
                if df.empty:   # e.g. a European competition whose stats aren't out yet
                    print(f"skip  {season} {competition} (no player stats yet)")
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(path, index=False)
                print(f"saved {season} {competition}: {len(df)} rows -> {path}")
    finally:
        close_browser()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", help="re-download only this season, e.g. --season 25/26")
    main(ap.parse_args().season)
