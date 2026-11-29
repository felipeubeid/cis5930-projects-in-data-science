"""The web page, run without a browser and with a stand-in for Groq"""
import json

from streamlit.testing.v1 import AppTest

import src.recommend as recommend

QUERY = {**recommend.DEFAULT_QUERY, "player": "Rodri",
         "filters": [{"field": "age", "op": "<", "value": "25"}]}


def fake_groq(client, system, user, schema=None):
    return json.dumps(QUERY) if schema else "summary"


def test_page_answers_a_question(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(recommend, "ask_groq", fake_groq)
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not app.exception
    app.chat_input[0].set_value("players like Rodri under 25").run()
    assert not app.exception
    texts = [m.value for m in app.markdown]
    assert any("Players like Rodri" in t for t in texts)
    table = app.dataframe[0].value
    assert len(table) == 5 and (table["Age"] < 25).all()   # readable column names
    assert "summary" in texts


def test_page_explains_a_missing_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)   # ignore a real .env
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert "No Groq API key" in app.error[0].value
