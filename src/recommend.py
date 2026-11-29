"""Ask for players in plain English, in the terminal

    python -m src.recommend
    > players like Rodri, under 25, cheaper than 40M
    > same but only in the Premier League
    > quit

The AI (Groq) only translates, in two steps:
  1. your request -> a query (target player, filters...) that the code checks
  2. the results  -> a short answer in plain English
Every number comes from src/similarity.py, never from the AI

Needs a free Groq API key in a file called .env in the project folder:
    GROQ_API_KEY=your-key-here
"""
import json
import os
import shutil

import pandas as pd
from dotenv import load_dotenv
from groq import Groq, GroqError

from src.similarity import (MIN_MINUTES, OPERATORS, Model, build_model, combine_seasons, explain,
                            find_player, find_similar, load_dataset, search_players)
from src.sofascore_schema import CATEGORIES, DERIVED_COLUMNS, STAT_COLUMNS

MODEL = "openai/gpt-oss-120b"   # a Groq production model that follows a JSON schema exactly

DEFAULT_QUERY = {"mode": "similar", "player": "", "season": "", "results_season": "",
                 "filters": [], "sort_by": "",
                 "ascending": False, "value_weight": 0.0, "n": 5, "min_minutes": MIN_MINUTES}

# The query the AI must return. Filter values are text; the code converts them
QUERY_SCHEMA = {
    "type": "object",
    "properties": {
        "mode": {"type": "string", "enum": ["similar", "search"]},
        "player": {"type": "string"},
        "season": {"type": "string"},
        "results_season": {"type": "string"},
        "filters": {"type": "array", "items": {
            "type": "object",
            "properties": {"field": {"type": "string"},
                           "op": {"type": "string", "enum": list(OPERATORS)},
                           "value": {"type": "string"}},
            "required": ["field", "op", "value"], "additionalProperties": False}},
        "sort_by": {"type": "string"},
        "ascending": {"type": "boolean"},
        "value_weight": {"type": "number"},
        "n": {"type": "integer"},
        "min_minutes": {"type": "integer"},
    },
    "required": list(DEFAULT_QUERY), "additionalProperties": False,
}

PARSER_PROMPT = f"""You turn a football scout's request into a JSON query for a player
database. Return only the query.

- mode: "similar" when the scout wants players LIKE a given player ("players like Rodri",
  "a cheaper Saka"); "search" when he wants players by stats or profile, with no player to be
  like ("top scorers under 23", "players who score as many goals as Mbappé", "tallest
  centre backs in Serie A").
- player: in "similar" mode, the player to be like, full name as usually written.
  In "search" mode always "".
- Seasons: 22/23, 23/24, 24/25, 25/26, 26/27. The current season is 26/27, so "last season"
  is 25/26 and "two seasons ago" is 24/25.
- season: in "similar" mode, the target player's season ("" = his latest), e.g. "players like
  Haaland in 23/24" -> season "23/24". In "search" mode "".
- results_season: the season the results come from ("" = 26/27, the current one). In
  "search" mode, any season the scout mentions ("top scorers last season" -> "25/26").
  Several seasons added together: comma-separated, "search" mode only ("in the last two
  seasons" -> "25/26,26/27"; "since 23/24" -> "23/24,24/25,25/26,26/27").
  In "similar" mode only if he asks for players from another season ("players who played
  like Rodri, in 24/25" -> season "" and results_season "24/25" only if he says so).
- filters: conditions on the results, each {{"field", "op", "value"}}. op is one of
  {list(OPERATORS)}. For "in", value is a comma-separated list. To compare with another
  player's number, use value "player:<full name>", e.g. as many goals as Mbappé:
  {{"field": "goals", "op": ">=", "value": "player:Kylian Mbappé"}}. Fields:
  * age (years), market_value (EUR: "40M" -> 40000000), height_cm, preferred_foot
    (Right/Left/Both), nationality, team, league (England Premier League, Spain La Liga,
    Germany Bundesliga, Italy Serie A, France Ligue 1), position (G/D/M/F),
    minutesPlayed (league minutes that season), minutes_continental (European minutes that
    season; 26/27 has only about 4 European games so far, max ~360),
    minutes_continental_all_seasons (European minutes 22/23-26/27: for "experience in Europe",
    e.g. >= 900), continental_competitions (that season's European competitions, e.g.
    "plays in the Champions League" -> continental_competitions contains Champions League),
    positions_detailed (a list of codes; use "contains" with one code, e.g. right wingers:
    positions_detailed contains RW, or a comma list for any of them, e.g. wingers: LW,RW). Codes: GK goalkeeper, DC centre back, DL left back,
    DR right back, DM defensive midfielder, MC central midfielder, AM attacking midfielder,
    ML left midfielder, MR right midfielder, LW left winger, RW right winger, ST striker.
  * any SofaScore stat below. Stats are SEASON TOTALS (26/27 is only about 10 games in);
    stats ending in Percentage are 0-100. Add "_per90" to any count stat for its rate per 90
    minutes (goals_per90, tackles_per90...): use it for "per 90"/"per game" and whenever
    players with different minutes are compared on output.
{json.dumps(CATEGORIES, indent=1)}
  Add ONLY filters the scout asked for. In "similar" mode results already play the target's
  position group, so add a position filter only if the scout names a position.
  Vague words: "experienced"/"older" -> age >= 27; "young" -> age <= 23;
  "cheap" -> market_value <= 15000000; "proven in Europe" -> minutes_continental >= 450.
- sort_by: in "search" mode, the field to rank by (e.g. "goals" for top scorers);
  ascending: false = highest first. In "similar" mode sort_by is "".
  When ranking or filtering by a Percentage, also require enough attempts, or 1 out of 1
  wins: goalConversionPercentage -> totalShots >= 20, accuratePassesPercentage ->
  totalPasses >= 300, aerialDuelsWonPercentage -> aerialDuelsWon >= 20, and similar.
- value_weight: "similar" mode only, 0 to 1, how much to favour cheaper players. 0 unless the
  scout asks for value or cheaper players; then 0.15 ("good value") to 0.3 ("as cheap as
  possible").
- n: how many players (default 5, max 20).
- min_minutes: minimum league minutes for results (default {MIN_MINUTES}; 0 if the scout wants
  everyone, including players who barely played).

A previous query may be given. Change it ONLY if the request clearly refers to it ("same but
younger", "now in Spain", "cheaper ones", "and left-footed?"): then keep everything not
mentioned. A request that makes sense on its own is a NEW query: start from the defaults,
even if it names a player from the previous query.
Defaults: {json.dumps(DEFAULT_QUERY)}"""

WRITER_PROMPT = """You are a football scout's assistant. Below are the results of a player
query, as JSON; the table is already printed. Write a short answer (2 to 5 sentences).
Rules:
- Use ONLY the numbers in the JSON. Never add stats, facts, transfers or opinions from memory.
- "similar" mode (players like a target): say who stands out and why, using "similar" and
  "different". Those are [stat, target, candidate], compared with the average player at that
  position in his league and season. Say what they mean for how he plays ("much more
  involved in build-up", "rarely crosses"), not the stat names.
  similarity is a percentage (100 = same profile, 0 = unrelated); write it like "78%".
  Above 70% is a close match, above 80% very close.
- "search" mode (players by stats): say who leads and anything notable in the numbers shown.
- market_value is in EUR and is today's value. age is today's age. minutes and stats are for
  the season of each row (league only); "25/26 + 26/27" means those seasons added together,
  and team is the latest one. Mention the season if it isn't 26/27.
- If there are no results, say so and suggest loosening a filter.
- Plain text, no tables, lists or headers."""


def ask_groq(client: Groq, system: str, user: str, schema: dict | None = None) -> str:
    """One Groq request. With a schema, the answer is JSON that follows it exactly"""
    response_format = None
    if schema:
        response_format = {"type": "json_schema",
                           "json_schema": {"name": "query", "strict": True, "schema": schema}}
    response = client.chat.completions.create(
        model=MODEL, temperature=0, response_format=response_format,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return response.choices[0].message.content


def to_value(text: str, op: str):
    """A filter value from the AI (always text) as the type the column needs"""
    def one(item: str):
        item = item.strip()
        try:
            number = float(item)
        except ValueError:
            return item
        return int(number) if number.is_integer() else number
    if op == "in":
        return [one(item) for item in text.split(",")]
    return text.strip() if op == "contains" else one(text)


def reference(model: Model, name: str, field: str, seasons: list[str]) -> tuple[pd.Series | None, str]:
    """The player a filter compares with ("player:Kylian Mbappé"), in the results' season(s),
    added up if there are several. If several players match, the one who played most
    (Kylian, not Ethan, Mbappé)"""
    rows = find_player(model, name)
    if rows.empty:
        return None, f"couldn't find {name!r} to compare {field}"
    main_id = rows.groupby("player_id")["minutesPlayed"].sum().idxmax()
    rows = rows[(rows["player_id"] == main_id) & rows["season"].isin(seasons)]
    if rows.empty:
        return None, f"{name} didn't play in the top 5 leagues in {' + '.join(seasons)}"
    return (combine_seasons(rows, seasons).iloc[0] if len(rows) > 1 else rows.iloc[0]), ""


def known_field(field: str, data: pd.DataFrame) -> bool:
    """A column of the data, or "<count stat>_per90"."""
    base = field.removesuffix("_per90")
    if field != base:
        return base in STAT_COLUMNS and base not in DERIVED_COLUMNS
    return field in data.columns


def words(value: float) -> str:
    """A standardized value (0 = average) in words, so the summary can't misquote numbers"""
    for limit, text in ((2, "far above average"), (1, "above average"), (-1, "about average"),
                        (-2, "below average")):
        if value >= limit:
            return text
    return "far below average"


def explained(model: Model, target_row: int, row: int) -> dict:
    """explain() with each value in words: {"similar": [[stat, target, candidate], ...], ...}"""
    return {key: [[stat, words(t), words(c)] for stat, t, c in pairs]
            for key, pairs in explain(model, target_row, row).items()}


def check_query(query: dict, model: Model) -> tuple[dict, list[str]]:
    """Keep only what the code can run; return the cleaned query and what was dropped.
    "player:<name>" filter values become that player's number, and he is left out of the
    results (query["references"] says who and what)"""
    data = model.data
    seasons = set(data["season"])
    asked = [x.strip() for x in query.get("results_season", "").split(",") if x.strip() in seasons]
    results_seasons = sorted(set(asked)) or [data["season"].max()]
    if query.get("mode") != "search" and len(results_seasons) > 1:
        results_seasons = results_seasons[-1:]   # similarity compares single seasons
    problems, filters, references, accepted = [], [], [], []
    for f in query.get("filters", []):
        field, op, value = f["field"], f["op"], f["value"]
        if not known_field(field, data):
            problems.append(f"unknown field {field!r}")
            continue
        if op not in OPERATORS:
            problems.append(f"unknown operator {op!r}")
            continue
        if value.startswith("player:"):
            row, problem = reference(model, value.removeprefix("player:").strip(), field,
                                     results_seasons)
            if row is None:
                problems.append(problem)
                continue
            value = row[field].item() if hasattr(row[field], "item") else row[field]
            references.append({"name": row["player"], "season": row["season"], field: value})
            filters.append(("player_id", "!=", row["player_id"]))
            filters.append((field, op, value))
        else:
            if field == "positions_detailed" and op == "in":   # a list of codes, e.g. "RW, ST"
                op = "contains"
            filters.append((field, op, to_value(value, op)))
        accepted.append(f)
    # "previous": the query as the AI wrote it (minus what was dropped), for follow-ups
    previous = {**DEFAULT_QUERY, **query, "filters": accepted}
    query = {**previous, "filters": filters, "references": references, "previous": previous,
             "results_seasons": results_seasons}
    query["n"] = max(1, min(int(query["n"]), 20))
    query["value_weight"] = max(0.0, min(float(query["value_weight"]), 1.0))
    query["min_minutes"] = max(0, int(query["min_minutes"]))
    if query["season"] not in seasons:
        query["season"] = ""
    if query["mode"] == "search":
        sort_by = query["sort_by"]
        if not known_field(sort_by, data) or not (sort_by.endswith("_per90")
                                                  or pd.api.types.is_numeric_dtype(data[sort_by])):
            if query["sort_by"]:
                problems.append(f"can't sort by {query['sort_by']!r}")
            numeric = [f for f, _, _ in filters if f != "player_id"
                       and (f.endswith("_per90") or pd.api.types.is_numeric_dtype(data[f]))]
            query["sort_by"] = numeric[0] if numeric else "minutesPlayed"
    return query, problems


def pick_target(model: Model, query: dict) -> tuple[int | None, str]:
    """The target player-season, or None and a message saying why not"""
    if not query["player"]:
        return None, 'Which player should I compare with? e.g. "players like Rodri"'
    rows = find_player(model, query["player"])
    if query["season"]:
        rows = rows[rows["season"] == query["season"]]
    if rows.empty:
        return None, f"I couldn't find {query['player']!r}" + \
            (f" in {query['season']}" if query["season"] else "") + " in the top 5 leagues."
    if rows["player_id"].nunique() > 1:
        names = rows.drop_duplicates("player_id").head(8)
        options = "; ".join(f"{r.player} ({r.team})" for r in names.itertuples())
        return None, f"Several players match {query['player']!r}: {options}. Which one?"
    return rows.sort_values("season").index[-1], ""


def shown_fields(query: dict) -> list[str]:
    """Columns worth showing besides the basics: the sort column and filtered columns"""
    fields = [query["sort_by"]] if query["mode"] == "search" else []
    fields += [f for f, _, _ in query["filters"] if f != "player_id"]
    return list(dict.fromkeys(fields))


def results_frame(result: pd.DataFrame, query: dict) -> pd.DataFrame:
    """The results as shown to the scout: basics, similarity, and the columns he asked about"""
    columns = ["player", "team", "position", "age", "minutesPlayed", "market_value"]
    if query["mode"] == "similar":
        columns.append("similarity")
    columns += [f for f in shown_fields(query) if f not in columns]
    table = result[columns].copy()
    table["market_value"] = table["market_value"].map(
        lambda v: f"€{v / 1e6:.1f}M" if pd.notna(v) else "?")
    table = table.round({c: 2 for c in table.columns if c.endswith("_per90")})
    if query["mode"] == "similar" and query["value_weight"] > 0:   # ranked by score
        table["score"] = result["score"]
    return table.rename(columns={"minutesPlayed": "minutes"})


def facts(model: Model, target_row: int | None, result: pd.DataFrame, query: dict) -> dict:
    """Everything the writer may use, as plain JSON"""
    fields = shown_fields(query)

    def player(p: pd.Series, extra=()):
        info = {"name": p["player"], "team": p["team"], "league": p["league"],
                "season": p["season"], "age": int(p["age"]), "minutes": int(p["minutesPlayed"]),
                "positions": p["positions_detailed"],
                "market_value": None if pd.isna(p["market_value"]) else int(p["market_value"])}
        return info | {f: p[f].item() if hasattr(p[f], "item") else p[f] for f in extra}   # numpy -> Python

    out = {"mode": query["mode"], "filters": [list(f) for f in query["filters"] if f[0] != "player_id"],
           "compared_with": query["references"]}
    if query["mode"] == "search":
        return out | {"sorted_by": query["sort_by"],
                      "results": [player(p, fields) for _, p in result.iterrows()]}
    return out | {"target": player(model.data.loc[target_row]), "value_weight": query["value_weight"],
                  "results": [player(p, fields) | {"similarity": round(100 * float(p.similarity))}
                              | explained(model, target_row, row) for row, p in result.iterrows()]}


def run_query(model: Model, query: dict) -> tuple[int | None, pd.DataFrame | None, str]:
    """Run a checked query: (target row or None, results, header line or error message)"""
    seasons = query["results_seasons"]
    season = " + ".join(seasons)
    if query["mode"] == "search":
        result = search_players(model.data, query["filters"], query["sort_by"], query["ascending"],
                                query["n"], seasons=seasons, min_minutes=query["min_minutes"])
        order = "lowest" if query["ascending"] else "highest"
        return None, result, f"Players in {season}, {order} {query['sort_by']} first"
    target_row, message = pick_target(model, query)
    if target_row is None:
        return None, None, message
    result = find_similar(model, target_row, season=seasons[0], n=query["n"], filters=query["filters"],
                          value_weight=query["value_weight"], min_minutes=query["min_minutes"])
    target = model.data.loc[target_row]
    header = f"Players like {target.player} ({target.team}, {target.season}), from {season}"
    if target.minutesPlayed < MIN_MINUTES:
        header += (f"\nNote: {target.player} played only {target.minutesPlayed:.0f} league minutes in "
                   f"{target.season}, so his profile is mostly the league average: weak matches.")
    return target_row, result, header


def run_turn(model: Model, ask, request: str, previous: dict | None) -> dict:
    """One question -> everything to show for it. `ask(system, user, schema)` is the AI.
    Keys: header (with any notes on extra lines), and unless the question couldn't be run:
    references, filters, ignored (lists of text), table (DataFrame), summary (text).
    "previous" is the query to give the next question (for follow-ups)"""
    user = request if previous is None else \
        f"Previous query: {json.dumps(previous)}\nRequest: {request}"
    query, problems = check_query(json.loads(ask(PARSER_PROMPT, user, QUERY_SCHEMA)), model)
    target_row, result, header = run_query(model, query)
    if result is None:
        return {"header": header, "previous": previous}
    references = [f"{r['name']} ({r['season']}): " +
                  ", ".join(f"{k} {v}" for k, v in r.items() if k not in ("name", "season"))
                  for r in query["references"]]
    filters = [f"{f} {op} " + (f"€{v / 1e6:g}M" if f == "market_value" else
                               ", ".join(map(str, v)) if isinstance(v, list) else str(v))
               for f, op, v in query["filters"] if f != "player_id"]
    summary = ask(WRITER_PROMPT, json.dumps(facts(model, target_row, result, query), default=str))
    return {"header": header, "references": references, "filters": filters, "ignored": problems,
            "table": results_frame(result, query), "summary": summary,
            "previous": query["previous"]}


def answer(model: Model, ask, request: str, previous: dict | None) -> tuple[str, dict | None]:
    """One turn as terminal text, and the query for follow-ups"""
    turn = run_turn(model, ask, request, previous)
    if "table" not in turn:
        return turn["header"], turn["previous"]
    lines = [turn["header"]]
    lines += [f"Compared with {ref}" for ref in turn["references"]]
    if turn["filters"]:
        lines += ["Filters:"] + [f"  {f}" for f in turn["filters"]]
    if turn["ignored"]:
        lines.append("Ignored: " + ", ".join(turn["ignored"]))
    # Wider than the terminal: the extra columns continue in a second block below
    width = shutil.get_terminal_size().columns
    table = turn["table"].to_string(index=False, line_width=width) if len(turn["table"]) \
        else "(no players match)"
    lines += ["", table, "", turn["summary"]]
    return "\n".join(lines), turn["previous"]


def main() -> None:
    load_dotenv()   # reads GROQ_API_KEY from .env
    if not os.environ.get("GROQ_API_KEY"):
        raise SystemExit("No Groq API key found. Create a file called .env in the project folder "
                         "with this line:\n    GROQ_API_KEY=your-key-here\n"
                         "(free key at https://console.groq.com/keys)")
    client = Groq()
    print("Loading players...")
    model = build_model(load_dataset())
    print('Ask for players, e.g. "players like Rodri under 25" or "top scorers under 23".'
          " Type quit to stop.")

    def ask(system, user, schema=None):
        return ask_groq(client, system, user, schema)

    previous = None
    while True:
        try:
            request = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if request.lower() in {"quit", "exit", "q"}:
            break
        if not request:
            continue
        try:
            text, previous = answer(model, ask, request, previous)
        except GroqError as e:
            text = f"Groq didn't answer ({type(e).__name__}): {e}. Try again in a moment."
        print(text)


if __name__ == "__main__":
    main()
