"""Evaluation of the AI parser: does a request in plain English become the right query?

30 requests (some are follow-ups to an earlier query), each with the query we expect.
A request counts as correct only if mode, player, both seasons and every filter are right,
and no filter was added that the scout didn't ask for. Several Groq models are compared,
plus the full prompt against a shorter one without the rules added after testing

Needs GROQ_API_KEY (in .env). Groq's free tier limits tokens per minute and per day, so the
script waits when it hits the per-minute limit. If it hits the daily limit, it saves what it
has and stops: run the same command again later and it continues where it left off.
Delete eval/results/parser_detail.csv to start over

    python -m eval.parser_eval              # 3 runs of every setting
    python -m eval.parser_eval --runs 1     # quicker
    python -m eval.parser_eval --show cheap # print the parser's answer to matching requests
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from groq import Groq, RateLimitError

import src.recommend as rec
from src.similarity import plain

OUT = Path("eval/results")
DETAIL = OUT / "parser_detail.csv"
PAUSE = 1     # seconds between requests
LONG_WAIT = 300   # a limit that resets later than this (seconds) is the daily one: stop


class DailyLimit(Exception):
    pass

# The rules added to the prompt after the first real tests (see the report's case study)
# The "short prompt" setting removes them to measure what they bring
ADDED_RULES = [
    """ Codes: GK goalkeeper, DC centre back, DL left back,
    DR right back, DM defensive midfielder, MC central midfielder, AM attacking midfielder,
    ML left midfielder, MR right midfielder, LW left winger, RW right winger, ST striker.""",
    """  Add ONLY filters the scout asked for. In "similar" mode results already play the target's
  position group, so add a position filter only if the scout names a position.
  Vague words: "experienced"/"older" -> age >= 27; "young" -> age <= 23;
  "cheap" -> market_value <= 15000000; "proven in Europe" -> minutes_continental >= 450.
""",
    """ Change it ONLY if the request clearly refers to it ("same but
younger", "now in Spain", "cheaper ones", "and left-footed?"): then keep everything not
mentioned. A request that makes sense on its own is a NEW query: start from the defaults,
even if it names a player from the previous query.""",
]


def short_prompt() -> str:
    prompt = rec.PARSER_PROMPT
    for rule in ADDED_RULES:
        assert rule in prompt, f"rule not found in the prompt: {rule[:40]!r}"
        prompt = prompt.replace(rule, "")
    return prompt


def q(**kw):
    """A previous query for follow-up cases, in the format the parser returns"""
    return {**rec.DEFAULT_QUERY, **kw}


# expect: mode, player (part of the name, accents ignored), season, results (list),
# filters [(field, kind, value)], forbid (fields that must not appear), allow (extra fields that are fine)
CASES = [
    ("players like Rodri", dict(mode="similar", player="rodri")),
    ("players like Rodri under 25", dict(mode="similar", player="rodri", filters=[("age", "<", 25)])),
    ("give me players like joao neves, but more experienced",
     dict(mode="similar", player="neves", filters=[("age", ">", 27)], forbid=["positions_detailed"])),
    ("who plays like Haaland did in 23/24?", dict(mode="similar", player="haaland", season="23/24")),
    ("players like Saka who play in the Champions League",
     dict(mode="similar", player="saka", filters=[("continental_competitions", "contains", "champions")])),
    ("cheaper alternatives to Declan Rice", dict(mode="similar", player="rice", value=True)),
    ("left-footed centre backs like Virgil van Dijk",
     dict(mode="similar", player="van dijk", filters=[("preferred_foot", "=", "left"),
                                                      ("positions_detailed", "contains", "dc")])),
    ("players like Pedri in La Liga or Serie A",
     dict(mode="similar", player="pedri", filters=[("league", "in", "la liga|serie a")])),
    ("players like Bastoni with Champions League experience",
     dict(mode="similar", player="bastoni", filters=[("minutes_continental_all_seasons", ">", None)])),
    ("players like Kimmich worth less than 20 million",
     dict(mode="similar", player="kimmich", filters=[("market_value", "<", 20e6)])),
    ("top scorers under 23", dict(mode="search", filters=[("age", "<", 23)], sort="goals")),
    ("top scorers per 90 last season", dict(mode="search", results=["25/26"], sort="goals_per90")),
    ("players that score as much as mbappe",
     dict(mode="search", filters=[("goals", ">", "player:mbappe")])),
    ("players who scored as many goals as Mbappé in the last two seasons",
     dict(mode="search", results=["25/26", "26/27"], filters=[("goals", ">", "player:mbappe")])),
    ("cheap strikers who are good in the air",
     dict(mode="search", filters=[("market_value", "<", 15e6), ("positions_detailed", "contains", "st"),
                                  ("aerialDuelsWonPercentage", ">", None)])),
    ("best young left backs in the Bundesliga",
     dict(mode="search", filters=[("age", "<", 23), ("positions_detailed", "contains", "dl"),
                                  ("league", "=", "bundesliga")])),
    ("tallest centre backs in Serie A",
     dict(mode="search", filters=[("positions_detailed", "contains", "dc"), ("league", "=", "serie a")],
          sort="height_cm")),
    ("most tackles per 90 in the Premier League this season",
     dict(mode="search", filters=[("league", "=", "premier league")], sort="tackles_per90")),
    ("goalkeepers who saved the most penalties since 23/24",
     dict(mode="search", results=["23/24", "24/25", "25/26", "26/27"], sort="penaltySave",
          allow=["positions_detailed"])),
    ("who has the most assists in Ligue 1 two seasons ago",
     dict(mode="search", results=["24/25"], filters=[("league", "=", "ligue 1")], sort="assists")),
    ("players with more than 5 headed goals last season",
     dict(mode="search", results=["25/26"], filters=[("headedGoals", ">", 5)])),
    ("Brazilian wingers under 21",
     dict(mode="search", filters=[("nationality", "=", "brazil"), ("age", "<", 21),
                                  ("positions_detailed", "in", "lw|rw")])),
    ("players like Musiala, including those who barely played",
     dict(mode="similar", player="musiala", min_minutes=0)),
    ("show me 10 players like Wirtz", dict(mode="similar", player="wirtz", n=10)),
    # follow-ups
    ("same but younger than 23",
     dict(mode="similar", player="rodri", filters=[("age", "<", 23)]),
     q(player="Rodri")),
    ("now only from the Premier League",
     dict(mode="similar", player="rodri", filters=[("age", "<", 25), ("league", "=", "premier league")]),
     q(player="Rodri", filters=[{"field": "age", "op": "<", "value": "25"}])),
    ("and cheaper ones?", dict(mode="similar", player="saka", value=True), q(player="Bukayo Saka")),
    ("in the last season", dict(mode="search", results=["25/26"], filters=[("goals", ">", "player:mbappe")]),
     q(mode="search", filters=[{"field": "goals", "op": ">=", "value": "player:Kylian Mbappé"}], sort_by="goals")),
    # stand-alone requests after an unrelated previous query (the "Lewandowski" bug)
    ("players that score as much goals as mbappe",
     dict(mode="search", filters=[("goals", ">", "player:mbappe")]), q(player="Robert Lewandowski")),
    ("give me players like joao neves",
     dict(mode="similar", player="neves", forbid=["positions_detailed", "age"]),
     q(player="João Neves", filters=[{"field": "positions_detailed", "op": "contains", "value": "DC"},
                                     {"field": "age", "op": ">=", "value": "28"}])),
]


def filter_ok(expected, got: list[dict]) -> bool:
    field, kind, value = expected
    for f in got:
        if f["field"] != field:
            continue
        op, v = f["op"], str(f["value"]).lower()
        if kind == "<" and op in ("<", "<="):
            return value is None or _close(v, value)
        if kind == ">" and op in (">", ">="):
            if isinstance(value, str):        # "player:<name>"
                return v.startswith("player:") and plain(value.split(":")[1]) in plain(v)
            return value is None or _close(v, value)
        if kind == "=" and op in ("==", "in", "contains"):
            return plain(value) in plain(v)
        if kind in ("contains", "in") and op in ("contains", "in", "=="):
            return all(plain(part) in plain(v) for part in value.split("|"))
    return False


def _close(text: str, number: float) -> bool:
    try:
        x = float(text)
    except ValueError:
        return False
    return abs(x - number) <= max(1.0, 0.15 * abs(number))   # e.g. "under 25" as <25 or <=24


def score(expect: dict, got: dict) -> dict:
    fields = [f["field"] for f in got.get("filters", [])]
    wanted = {f[0] for f in expect.get("filters", [])}
    checks = {
        "mode": got.get("mode") == expect["mode"],
        "player": plain(expect["player"]) in plain(got.get("player", "")) if expect.get("player")
                  else got.get("player", "") == "",
        "season": got.get("season", "") == expect.get("season", ""),
        "results": sorted(x.strip() for x in got.get("results_season", "").split(",") if x.strip())
                   == sorted(expect.get("results", [])) or
                   (not expect.get("results") and got.get("results_season", "") in ("", "26/27")),
        "filters": all(filter_ok(f, got.get("filters", [])) for f in expect.get("filters", []))
                   and not any(f in expect.get("forbid", []) for f in fields)
                   and set(fields) - wanted - {"minutesPlayed"} <= _allowed_extra(expect),
    }
    if "sort" in expect:
        checks["sort"] = got.get("sort_by") == expect["sort"]
    if expect.get("value"):
        checks["value"] = got.get("value_weight", 0) > 0
    if "min_minutes" in expect:
        checks["minutes"] = got.get("min_minutes") == expect["min_minutes"]
    if "n" in expect:
        checks["n"] = got.get("n") == expect["n"]
    checks["all"] = all(checks.values())
    return checks


def _allowed_extra(expect: dict) -> set:
    """Extra filters that are reasonable, e.g. a minimum of attempts for a percentage"""
    extra = {"totalShots", "aerialDuelsWon", "totalPasses", "position", "penaltyFaced",
             *expect.get("allow", [])}
    if any(f[0] == "goals" for f in expect.get("filters", [])):
        extra.add("player_id")
    return extra


def run(client, model: str, prompt: str, strict: bool, user: str) -> tuple[dict | None, float]:
    if strict:
        response_format = {"type": "json_schema",
                           "json_schema": {"name": "query", "strict": True, "schema": rec.QUERY_SCHEMA}}
    else:   # models without strict schemas: JSON mode, with the format described in the prompt
        response_format = {"type": "json_object"}
        prompt += "\nReturn a JSON object with exactly these keys: " + json.dumps(rec.DEFAULT_QUERY)
    for _ in range(10):
        start = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=model, temperature=0, response_format=response_format,
                messages=[{"role": "system", "content": prompt}, {"role": "user", "content": user}])
            text = response.choices[0].message.content
            return json.loads(text), time.perf_counter() - start
        except RateLimitError as e:   # not the model's fault: wait, or stop for the day
            wait = float(e.response.headers.get("retry-after", 30))
            if wait > LONG_WAIT:
                raise DailyLimit(str(e)) from e
            print(f"    rate limit, waiting {wait:.0f} s")
            time.sleep(wait + 1)
        except Exception as e:   # invalid JSON or a refused request: counts as wrong
            print(f"    {model}: {type(e).__name__}")
            return None, time.perf_counter() - start
    raise DailyLimit("still rate limited after 10 tries")


def show(text: str) -> None:
    """Print what our parser returns for the requests that contain `text` (nothing is saved)"""
    load_dotenv()
    client = Groq()
    for case in CASES:
        if text.lower() in case[0].lower():
            previous = case[2] if len(case) > 2 else None
            user = case[0] if previous is None else \
                f"Previous query: {json.dumps(previous)}\nRequest: {case[0]}"
            got, _ = run(client, "openai/gpt-oss-120b", rec.PARSER_PROMPT, True, user)
            print(f"\n{case[0]}\n  expected: {case[1]}\n  got: {json.dumps(got)}")
            time.sleep(PAUSE)


def main(runs: int) -> None:
    load_dotenv()
    client = Groq()
    settings = {
        "gpt-oss-120b, strict schema, full prompt (ours)": ("openai/gpt-oss-120b", rec.PARSER_PROMPT, True),
        "gpt-oss-20b, strict schema, full prompt": ("openai/gpt-oss-20b", rec.PARSER_PROMPT, True),
        "qwen3.8-27b, JSON mode, full prompt": ("qwen/qwen3.8-27b", rec.PARSER_PROMPT, False),
        "gpt-oss-120b, strict schema, short prompt": ("openai/gpt-oss-120b", short_prompt(), True),
    }
    rows = pd.read_csv(DETAIL).to_dict("records") if DETAIL.exists() else []
    done = {(r["setting"], r["run"], r["request"]) for r in rows}
    if done:
        print(f"Continuing: {len(done)} answers already saved in {DETAIL}")
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        for run_number in range(runs):
            for name, (model, prompt, strict) in settings.items():
                print(f"run {run_number + 1}/{runs}: {name}")
                for case in CASES:
                    request, expect = case[0], case[1]
                    if (name, run_number, request) in done:
                        continue
                    previous = case[2] if len(case) > 2 else None
                    user = request if previous is None else \
                        f"Previous query: {json.dumps(previous)}\nRequest: {request}"
                    got, seconds = run(client, model, prompt, strict, user)
                    checks = score(expect, got) if got else {"all": False, "valid": False}
                    rows.append({"setting": name, "run": run_number, "request": request,
                                 "follow_up": previous is not None, "valid": got is not None,
                                 "seconds": seconds, "query": json.dumps(got), **checks})
                    time.sleep(PAUSE)
    except DailyLimit as e:
        pd.DataFrame(rows).to_csv(DETAIL, index=False)
        print(f"\nGroq's daily limit: {e}\nSaved {len(rows)} answers. "
              "Run the same command again later and it continues from here.")
        return
    detail = pd.DataFrame(rows)
    detail.to_csv(DETAIL, index=False)
    per_run = detail.groupby(["setting", "run"]).agg(
        exact=("all", "mean"), valid=("valid", "mean"), mode=("mode", "mean"),
        player=("player", "mean"), seasons=("results", "mean"), filters=("filters", "mean"),
        seconds=("seconds", "median")).mul([100, 100, 100, 100, 100, 100, 1])
    summary = per_run.groupby("setting").agg(["mean", "std"]).round(2)
    summary.to_csv(OUT / "parser.csv")
    print(summary.to_string())
    wrong = detail[~detail["all"].astype(bool)].groupby(["setting", "request"]).size()
    print("\nRequests answered wrongly (times):\n" + wrong.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--show", help="only print our parser's answer to requests containing this text")
    args = ap.parse_args()
    show(args.show) if args.show is not None else main(args.runs)
