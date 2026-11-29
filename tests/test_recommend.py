import json

from src.recommend import PARSER_PROMPT, answer, check_query, to_value
from src.similarity import build_model
from tests.test_similarity import fake_dataset


def fake_ai(query: dict, calls: list):
    """Stands in for Groq: returns `query` to the parser, a fixed text to the writer"""
    def ask(system, user, schema=None):
        calls.append(user)
        return json.dumps(query) if system == PARSER_PROMPT else "summary"
    return ask


def test_values_are_converted():
    assert to_value("40000000", "<=") == 40000000.0
    assert to_value("Right", "==") == "Right"
    assert to_value("Spain La Liga, Italy Serie A", "in") == ["Spain La Liga", "Italy Serie A"]
    assert to_value("RW", "contains") == "RW"


def test_unknown_fields_are_dropped_and_limits_applied():
    model = build_model(fake_dataset())
    query, problems = check_query({"player": "D1", "season": "99/00", "n": 500, "value_weight": 3,
                                   "min_minutes": -5, "filters": [
                                       {"field": "age", "op": "<", "value": "25"},
                                       {"field": "speed", "op": ">", "value": "30"}]}, model)
    assert query["filters"] == [("age", "<", 25.0)]
    assert problems == ["unknown field 'speed'"]
    assert (query["n"], query["value_weight"], query["min_minutes"], query["season"]) == (20, 1.0, 0, "")


def test_answer_runs_the_search_and_keeps_the_query_for_follow_ups():
    model = build_model(fake_dataset())
    calls = []
    query = {"player": "D20", "season": "", "n": 3, "value_weight": 0, "min_minutes": 0,
             "filters": [{"field": "age", "op": "<", "value": "30"}]}
    text, previous = answer(model, fake_ai(query, calls), "players like D20 under 30", None)
    assert "Players like D20" in text and text.endswith("summary")
    facts = json.loads(calls[-1])                      # what the writer was given
    assert len(facts["results"]) <= 3 and all(r["age"] < 30 for r in facts["results"])
    assert previous["filters"] == [{"field": "age", "op": "<", "value": "30"}]

    answer(model, fake_ai(query, calls), "now younger", previous)
    assert calls[-2].startswith("Previous query:")     # the follow-up saw the last query


def test_answer_asks_when_the_player_is_unclear():
    model = build_model(fake_dataset())
    query = {"player": "D", "season": "", "n": 5, "value_weight": 0, "min_minutes": 450, "filters": []}
    text, previous = answer(model, fake_ai(query, []), "players like D", None)
    assert text.startswith("Several players match") and previous is None
    query["player"] = "Nobody"
    text, _ = answer(model, fake_ai(query, []), "players like Nobody", None)
    assert text.startswith("I couldn't find")


def test_search_mode_compares_with_another_players_number():
    model = build_model(fake_dataset())
    data = model.data
    reference = data[(data.season == "26/27") & (data.position == "F")].index[0]
    name, goals = data.loc[reference, "player"], data.loc[reference, "expectedGoals"]
    query = {"mode": "search", "player": "", "season": "", "sort_by": "expectedGoals",
             "ascending": False, "n": 20, "value_weight": 0, "min_minutes": 0,
             "filters": [{"field": "expectedGoals", "op": ">=", "value": f"player:{name}"}]}
    calls = []
    text, previous = answer(model, fake_ai(query, calls), f"as much xG as {name}", None)
    assert f"Compared with {name}" in text
    facts = json.loads(calls[-1])
    assert facts["mode"] == "search" and facts["results"]
    assert all(r["expectedGoals"] >= goals and r["name"] != name for r in facts["results"])
    values = [r["expectedGoals"] for r in facts["results"]]
    assert values == sorted(values, reverse=True)                  # highest first
    assert previous["filters"][0]["value"] == f"player:{name}"     # follow-ups keep the reference


def test_results_season_applies_to_results_and_references():
    model = build_model(fake_dataset())
    data = model.data
    reference = data[(data.season == "25/26") & (data.position == "F")].index[0]
    name = data.loc[reference, "player"]
    query = {"mode": "search", "player": "", "season": "", "results_season": "25/26",
             "sort_by": "expectedGoals", "ascending": False, "n": 20, "value_weight": 0,
             "min_minutes": 0,
             "filters": [{"field": "expectedGoals", "op": ">=", "value": f"player:{name}"}]}
    calls = []
    text, _ = answer(model, fake_ai(query, calls), "last season", None)
    assert text.startswith("Players in 25/26") and f"Compared with {name} (25/26)" in text
    assert {r["season"] for r in json.loads(calls[-1])["results"]} <= {"25/26"}


def test_several_seasons_are_added_together():
    model = build_model(fake_dataset())
    query = {"mode": "search", "player": "", "season": "", "results_season": "25/26,26/27",
             "sort_by": "expectedGoals", "ascending": False, "n": 100, "value_weight": 0,
             "min_minutes": 0, "filters": []}
    calls = []
    text, _ = answer(model, fake_ai(query, calls), "in the last two seasons", None)
    assert text.startswith("Players in 25/26 + 26/27")
    results = json.loads(calls[-1])["results"]
    names = [r["name"] for r in results]
    assert len(names) == 20 == len(set(names))                    # one row per player
    assert all(r["season"] == "25/26 + 26/27" for r in results)


def test_per90_fields_can_be_filtered_and_sorted():
    model = build_model(fake_dataset())
    query = {"mode": "search", "player": "", "season": "", "results_season": "", "n": 20,
             "sort_by": "expectedGoals_per90", "ascending": False, "value_weight": 0,
             "min_minutes": 450, "filters": [{"field": "tackles_per90", "op": ">", "value": "0"}]}
    calls = []
    text, _ = answer(model, fake_ai(query, calls), "most xG per 90", None)
    assert "Ignored" not in text
    results = json.loads(calls[-1])["results"]
    rates = [r["expectedGoals_per90"] for r in results]
    assert rates and rates == sorted(rates, reverse=True)
    data = model.data
    row = data[data.player == results[0]["name"]].iloc[0]
    assert abs(rates[0] - row.expectedGoals / row.minutesPlayed * 90) < 1e-9


def test_summary_gets_words_not_numbers():
    model = build_model(fake_dataset())
    query = {"mode": "similar", "player": "D20", "season": "", "results_season": "", "n": 2,
             "sort_by": "", "ascending": False, "value_weight": 0, "min_minutes": 0, "filters": []}
    calls = []
    answer(model, fake_ai(query, calls), "players like D20", None)
    stat, target, candidate = json.loads(calls[-1])["results"][0]["similar"][0]
    assert target.endswith("average") and candidate.endswith("average")


def test_summary_gets_similarity_as_a_whole_percentage():
    model = build_model(fake_dataset())
    query = {"mode": "similar", "player": "D20", "season": "", "results_season": "", "n": 3,
             "sort_by": "", "ascending": False, "value_weight": 0, "min_minutes": 0, "filters": []}
    calls = []
    answer(model, fake_ai(query, calls), "players like D20", None)
    values = [r["similarity"] for r in json.loads(calls[-1])["results"]]
    assert all(isinstance(v, int) and -100 <= v <= 100 for v in values)
