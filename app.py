"""The player search as a web page. Same model and AI as the terminal version
(src/recommend.py); only the display is different

    streamlit run app.py

The Groq key comes from .env (on your computer) or from the app's Secrets (Streamlit Cloud).
Colours and font are in .streamlit/config.toml
"""
import os
import re

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq, GroqError

from src.recommend import ask_groq, run_turn
from src.similarity import build_model, load_dataset

st.set_page_config(page_title="Player Similarity", layout="wide")

EXAMPLES = ["Players like Rodri under 25", "Cheap strikers who are good in the air",
            "Top scorers per 90 last season", "Players like Saka in the Champions League"]
POSITIONS = {"G": "Goalkeeper", "D": "Defender", "M": "Midfielder", "F": "Forward"}
# Names that the automatic tidy-up below gets wrong or too long
LABELS = {"market_value": "Market value", "minutes": "Minutes", "positions_detailed": "Positions",
          "minutes_continental": "European minutes",
          "minutes_continental_all_seasons": "European minutes (all seasons)",
          "continental_competitions": "European competition", "height_cm": "Height (cm)",
          "preferred_foot": "Foot", "expectedGoals": "xG", "expectedAssists": "xA"}


def label(field: str) -> str:
    """A column name as a person would write it: aerialDuelsWonPercentage -> Aerial duels won %"""
    per90 = field.endswith("_per90")
    field = field.removesuffix("_per90")
    if field in LABELS:
        text = LABELS[field]
    else:
        words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", field).replace("_", " ").lower().split()
        text = " ".join("%" if w == "percentage" else w for w in words).capitalize()
    return text + (" per 90" if per90 else "")


def tidy_filter(text: str) -> str:
    """'age < 25' -> 'Age < 25', 'market_value <= €30M' -> 'Market value ≤ €30M'"""
    field, rest = text.split(" ", 1)
    for op, symbol in (("<=", "≤"), (">=", "≥"), ("!=", "≠"), ("==", "="), ("contains", "includes")):
        rest = rest.replace(op, symbol, 1) if rest.startswith(op) else rest
    return f"{label(field)} {rest}"


def tidy_header(text: str) -> str:
    """'highest aerialDuelsWonPercentage first' -> 'highest aerial duels won % first'"""
    def readable(match):
        text = label(match.group())
        return text if text.startswith("x") else text[0].lower() + text[1:]
    return re.sub(r"\b[a-z]+(?:[A-Z][a-z]*|_[a-z0-9]+)+\b", readable, text)


def tidy_table(table: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Readable column names and positions, plus how to format the numbers (still numbers,
    so the columns sort correctly)"""
    table = table.copy()
    if "position" in table:
        table["position"] = table["position"].map(POSITIONS).fillna(table["position"])
    formats = {}
    for column in table.columns:
        if column in ("similarity", "score"):   # 0-1 -> whole percentages
            table[column] = (100 * table[column]).round()
        if column == "similarity":
            formats[label(column)] = st.column_config.ProgressColumn(
                format="%d%%", min_value=0, max_value=100, width="medium")
        elif column == "score":
            formats[label(column)] = st.column_config.NumberColumn(format="%d%%")
        elif column.endswith("_per90"):
            formats[label(column)] = st.column_config.NumberColumn(format="%.2f")
        elif column.endswith("Percentage"):
            formats[label(column)] = st.column_config.NumberColumn(format="%.1f")
    return table.rename(columns={c: label(c) for c in table.columns}), formats


@st.cache_resource(show_spinner="Loading players...")
def get_model():
    """Built once, then shared by every visitor"""
    return build_model(load_dataset())


def get_key() -> str | None:
    load_dotenv()
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:   # no Secrets file: running on your computer
        return os.environ.get("GROQ_API_KEY")


def show(turn: dict) -> None:
    header, *notes = turn["header"].split("\n")
    st.markdown(f"##### {tidy_header(header)}")
    for note in notes:
        st.warning(note.removeprefix("Note: "))
    if "table" not in turn:   # the question couldn't be run, e.g. an unclear player name
        return
    details = [f"**Compared with** {ref}" for ref in turn["references"]]
    if turn["filters"]:
        details.append("**Filters** " + " · ".join(tidy_filter(f) for f in turn["filters"]))
    if turn["ignored"]:
        details.append("**Ignored** " + ", ".join(turn["ignored"]))
    if details:
        st.caption("  \n".join(details))
    if len(turn["table"]):
        table, formats = tidy_table(turn["table"])
        st.dataframe(table, hide_index=True, width="stretch", column_config=formats)
        if "Similarity" in table:
            st.caption("Similarity compares playing style: above 70% is a close match, "
                       "above 80% very close.")
    else:
        st.info("No players match these filters.")
    st.markdown(turn["summary"])


st.title("Player Similarity")
st.caption("Find players by playing style or by stats in the top 5 European leagues, "
           "2022/23 to 2026/27 (SofaScore data). Ask in plain English, and follow up with "
           "changes such as “Same but cheaper”.")

key = get_key()
if not key:
    st.error("No Groq API key found. Add GROQ_API_KEY to .env (on your computer) or to the "
             "app's Secrets (Streamlit Cloud). Get a free key at https://console.groq.com/keys")
    st.stop()
client = Groq(api_key=key)


def ask(system, user, schema=None):
    return ask_groq(client, system, user, schema)


# Each visitor has their own conversation
if "history" not in st.session_state:
    st.session_state.history, st.session_state.previous = [], None

with st.sidebar:
    st.markdown("### Example questions")
    clicked = next((e for e in EXAMPLES if st.button(e, width="stretch")), None)
    st.divider()
    if st.button("New conversation", type="primary", width="stretch"):
        st.session_state.history, st.session_state.previous = [], None
        st.rerun()
    st.caption("Results come from the latest season unless you ask for another one. "
               "Players need 450+ league minutes to appear, unless you ask for everyone.")

AVATARS = {"user": ":material/person:", "assistant": ":material/sports_soccer:"}

for request, turn in st.session_state.history:
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(request)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        show(turn)

request = st.chat_input("Ask for players, e.g. Players like Rodri under 25") or clicked
if request:
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(request)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            with st.spinner("Searching..."):
                turn = run_turn(get_model(), ask, request, st.session_state.previous)
        except GroqError as e:
            st.error(f"Groq didn't answer ({type(e).__name__}). Please try again in a moment.")
            st.stop()
        show(turn)
    st.session_state.history.append((request, turn))
    st.session_state.previous = turn["previous"]
