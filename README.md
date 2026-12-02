# StyleScout

Finds soccer players who play like a given player. First a data pipeline builds one table with a row
per player per domestic-league season: his profile (position, age, foot, market value...), his
European minutes, and ~110 SofaScore stats (from SofaScore through ScraperFC). Then the
similarity model compares players on that table.

## Quick start

```bash
pip install -r requirements.txt   # just the app; requirements-dev.txt has everything
cp .env.example .env        # then put your free Groq key in .env (https://console.groq.com/keys)
python -m src.recommend     # ask in plain English in the terminal; type quit to stop
streamlit run app.py        # or the same thing as a web page in your browser
```

```
> players like Rodri under 25, outside the Premier League
> same but good value
> who plays like Haaland did in 23/24?
> players who score as many goals as Mbappé
```

The final table, `data/processed/player_dataset.csv.gz`, is included so the app runs right
away. Steps 1–3 below rebuild or update it.

## Workflow

```
1. scrape_stats           SofaScore  ─► data/raw/sofascore/stats/<season>/<competition>.csv.gz
2. scrape_player_details  SofaScore  ─► data/raw/sofascore/players.csv
3. build_dataset          (no downloads) ─► data/processed/player_dataset.csv.gz   ◄── final table
4. similarity             the model: reads the final table, finds similar players
5. recommend              ask in plain English (AI via Groq) ─► similarity ─► answer
   app.py                 the same as a web page (Streamlit)
```

| Step | What it downloads or does | On a rerun |
|---|---|---|
| 1 | Season totals for every player, per competition, one position group (G/D/M/F) at a time | Skips seasons already downloaded, except `CURRENT_SEASON` |
| 2 | Each player's profile, one request per player | Only players not in `players.csv` yet |
| 3 | Joins everything into the final table | Rebuilds it from the files above, in seconds |

Settings (seasons, leagues) are at the top of `src/scrape_stats.py`.

## Run

From the project folder:

```bash
pip install -r requirements-dev.txt   # scraping, evaluation and tests too

python -m src.scrape_stats
python -m src.scrape_player_details
python -m src.build_dataset
python -m src.similarity "Rodri"    # the 5 players most like Rodri this season
python -m pytest -q                 # tests
```

Or with the Makefile: `make all` (all steps), `make scrape` (downloads only), `make build`.

To add the latest matches, run the three steps again: step 1 only re-downloads the current
season, and step 2 only downloads new players. `python -m src.scrape_stats --season 25/26`
re-downloads one season. To refresh player details (e.g. market values), delete
`data/raw/sofascore/players.csv` and run step 2.

Interrupted runs can simply be restarted: everything already saved is kept.

## The final table

`data/processed/player_dataset.csv.gz` (gzip-compressed; `pd.read_csv` opens it directly).

| Columns | Meaning |
|---|---|
| player, player_id, team, team_id, season, league | who, where, when |
| position | G/D/M/F that season |
| positions_detailed, date_of_birth, height_cm, preferred_foot, nationality, current_team, current_team_id, market_value | profile, as it is **today** (market value in EUR) |
| minutes_continental, continental_competitions | his European games that season (information only) |
| everything else | his domestic-league season totals from SofaScore |

## The similarity model (`src/similarity.py`)

```
season totals ─► per 90 ─► minutes weighting ─► standardize ─► cosine similarity ─► top 5
```

1. **Per 90**: counts per 90 minutes; percentages stay as they are.
2. **Minutes weighting**: each player's numbers are blended with the (minutes-weighted)
   average of his league, season and position:
   `(minutes × own + 900 × average) / (minutes + 900)`. At 900 minutes his own numbers count
   half; at 2,700, three quarters. A blank value (e.g. no crosses attempted, so no cross %)
   becomes the average.
3. **Standardize** within league-season-position: z-scores (0 = average, +1 = one standard
   deviation above). `STANDARDIZE = "percentile"` switches to percentiles.
4. **Cosine similarity** of the standardized profiles: it compares their *shape* (more passing
   than duelling, etc.), not how extreme they are. 1 = same profile, 0 = unrelated, below 0 =
   opposite. Outfield players and goalkeepers have their own stats.

Candidates: same position (G/D/M/F), the current season (any target season can be compared
with today's players, e.g. "who plays like Haaland did in 23/24"), **at least 450 minutes**
(`min_minutes`; 0 = everyone), never the target himself. The target himself can have any
number of minutes.

| In `find_similar(...)` | Meaning |
|---|---|
| `filters=[("age", "<", 25), ("market_value", "<=", 40e6)]` | any column, with `== != < <= > >= in` |
| `value_weight=0.3` | `score = 0.7 × similarity + 0.3 × value score`, where value score = how much cheaper than the target (0 = same price or more, 1 = free). Default 0: similarity only |
| `explain(...)` | the target's distinctive stats the candidate shares, and the biggest gaps, with both standardized values |

Only the stats in `OUTFIELD_FEATURES` / `GOALKEEPER_FEATURES` decide who plays like whom.
Outcomes (goals, assists, conversion %, headed or free-kick goals, cards...) are left out of
similarity on purpose, but every column can be used as a filter, e.g. `("headedGoals", ">=", 3)`.

### How the model was chosen

Test: a player's season is the target, and his *own next season* is hidden among all
~870 players at his position. Playing style carries over, so a good model ranks it near the
top. Regulars (900+ minutes both seasons, 23/24→24/25 and 24/25→25/26, 2,032 players):

| Setup | Median rank of his own next season | In top 5 |
|---|---|---|
| Euclidean distance + PCA (first version) | 14 | 38% |
| Cosine + PCA | 9 | 43% |
| **Cosine, no PCA (current)** | **7** | **47%** |
| Cosine, percentiles instead of z-scores | 11 | 37% |
| Cosine, no minutes weighting | 15 | 34% |

K = 300 to 2,700 all score about the same; 0 is clearly worse. The 450-minute floor comes
from the same test: a profile from under 180 minutes ranks its own player ~166th, 180–450
~80th, 450–900 ~40th, 900+ 7th–20th.

## The AI layer (`src/recommend.py`)

The AI only translates; every number comes from the similarity model.

```
"players like Rodri under 25"
   │  1. AI (Groq) ─► query: {player: "Rodri", filters: [["age", "<", 25]], ...}
   │     checked by the code: unknown stats or operators are dropped and reported
   ▼  2. find_similar + explain ─► table printed by the code
      3. AI writes 3–6 sentences, from the results' numbers only
```

* Two kinds of question: **similar** ("players like Rodri") and **search** ("top scorers under
  23", "players who score as many goals as Mbappé"). A filter can compare with another
  player's number (`goals >= player:Kylian Mbappé`); the code looks that number up.
* Follow-ups ("same but cheaper", "now in Spain") change the previous query; a question that
  stands on its own starts a new one.
* Any count stat can be used per 90 minutes by adding `_per90` (`goals_per90`), and
  `minutes_continental_all_seasons` counts European minutes over 22/23–26/27 ("experience").
* The summary gets the explanation stats as words ("far above average"), not numbers, so it
  can't misquote them.
* Anything in the table can be a filter, including stats left out of similarity on
  purpose (headed goals, free-kick goals, conversion...).
* Model: `openai/gpt-oss-120b` (`MODEL` at the top of the file), a Groq production model that
  returns JSON matching the query format exactly.
* The key lives in `.env`, which `.gitignore` keeps out of git. Without a key the program says
  how to add one.

## The web page (`app.py`)

`streamlit run app.py` opens the same search in the browser: a chat with a sortable table and
the AI summary for each question, example questions in the sidebar, and "New conversation"
to start over. It uses `run_turn()` from `src/recommend.py`, so the terminal and the page
always give the same results; only the display differs.

This repository is private because SofaScore's data isn't openly licensed. It includes only
the final table, which the app needs, not the raw downloads.

To put it online (Streamlit Community Cloud, free): create an app pointing at `app.py` and add
`GROQ_API_KEY = "..."` under the app's Settings → Secrets. Never commit `.env`.

## Evaluation and report

```bash
python -m eval.evaluate       # all numbers of the report's evaluation -> eval/results/*.csv (~5 min)
python -m eval.figures        # the report's figures -> eval/figures/*.pdf
python -m eval.parser_eval --runs 1   # AI parser accuracy (needs GROQ_API_KEY) -> eval/results/parser*.csv
                                     # Groq's free tier allows about one run a day: if it stops on
                                     # the daily limit, run it again later and it continues
```

The report (ACM sigconf) is kept out of this repository. Its figures come from
`eval/figures/`. Test: a player's own next season should rank near the top of the
next season's candidates at his position; see the report, Section 6.

## Design decisions

* **League stats only.** Every player in a league faces the same opponents, while European
  games are only played by top clubs, against very different opposition. European minutes
  are kept as information (e.g. for a "has Champions League experience" filter).
* **Percentages are recalculated from the counts**, so "nothing to divide by" (e.g. no
  crosses attempted) is blank, not SofaScore's 0%. Otherwise they match SofaScore to ±0.01.
* **No minimum-minutes cutoff.** Each player's numbers are blended with his group's average,
  more so the fewer minutes he played (K = 900 in `src/similarity.py`).
* **Seasons start at 2022/23**, the first with xG/xA on SofaScore.
* **Profiles are current, not historical**: we scout players to sign today.
* **SofaScore through ScraperFC**, a free Python library for soccer data.

## Known limitations / to-do

* `outfielderBlocks`, `ballRecovery` and `goalKicks` are in the table but not in the model:
  SofaScore has none for some whole league-seasons (mostly 22/23–24/25).
* SofaScore's "F" group mixes wingers and strikers (Saka is an F). Filter on
  `positions_detailed` to narrow it down.
* Early in a season fewer players reach 450 minutes (1,059 of 2,305 in 26/27 so far), and
  those who do have ~5–10 games, so lists get steadier as the season goes on.
* Filters use season totals (e.g. `headedGoals >= 3`), which are small early in a season;
  percentages work better for "good at" questions.
* Players from dominant clubs (Barça, City, Bayern, PSG...) tend to match each other: about
  half their top 5 come from the 20% most on-the-ball clubs. Adjusting for team style made the
  results worse, also for players who changed clubs, so the profile is mostly the player's own.
* Goalkeepers are the hardest to match: their numbers depend a lot on the team in front.
* `positions_detailed` is the player's current list, so older seasons show his current
  positions too.
