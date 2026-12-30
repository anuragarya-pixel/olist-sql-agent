"""Streamlit app: chat with the Olist database and generate weekly reports.

Run locally with:  streamlit run app.py
"""

import os
import threading

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from agent import config
from agent.charts import answer_chart
from agent.metrics import DEFINITIONS, SCOPE
from agent.database import connect_readonly, ensure_database
from agent.graph import build_agent, get_llm, stream_agent
from agent.reports import available_weeks, default_week, generate_report

load_dotenv()
st.set_page_config(page_title="Olist AI Data Analyst", page_icon="🛒", layout="wide")

EXAMPLES = [
    "Show monthly revenue in 2017.",
    "What were the top 10 product categories by revenue in 2018?",
    "How many distinct orders used each payment method?",
    "Show the distribution of order values in R$100 bins.",
    "What percentage of delivered orders arrived late, and how did that affect review scores?",
    "How many new customers did we get each month in 2018?",
    "What do customers complain about in 1-star reviews that mention delivery?",
    "By what percentage did orders grow from October to November 2017?",
]
TOOL_ICONS = {"run_sql": "🗄️", "search_reviews": "💬", "calculator": "🧮"}


# ---------- setup ----------
@st.cache_resource
def _build_lock():
    return threading.Lock()


def get_database():
    """Download the data and build the database the first time the app runs (~1 minute)."""
    with _build_lock():
        if not config.DB_PATH.exists():
            with st.status("First run: downloading the Olist dataset and building the database...", expanded=True) as s:
                ensure_database(config.DB_PATH, progress=st.write)
                s.update(label="Database ready", state="complete", expanded=False)
    return config.DB_PATH


def get_api_key() -> str:
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:  # no secrets file
        key = ""
    return key or os.getenv("GROQ_API_KEY", "")


def get_agent(api_key: str, model: str):
    """One agent per browser session (rebuilt if the model or key changes)."""
    cache_key = (model, hash(api_key))
    if st.session_state.get("agent_key") != cache_key:
        st.session_state.agent = build_agent(get_llm(api_key, model), DB_PATH)
        st.session_state.agent_key = cache_key
    return st.session_state.agent


def history_messages(max_turns: int = 3):
    """The last few questions and answers, so follow-up questions work."""
    msgs = []
    for m in st.session_state.messages[-2 * max_turns :]:
        msgs.append(HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]))
    return msgs


def show_step(step: dict):
    if step["type"] == "tool_call":
        icon = TOOL_ICONS.get(step["name"], "🔧")
        st.markdown(f"{icon} **{step['name']}**")
        args = step["args"]
        if step["name"] == "run_sql":
            st.code(args.get("query", ""), language="sql")
        else:
            st.code(", ".join(f"{k}={v!r}" for k, v in args.items()), language="text")
    else:
        art = step.get("artifact") or {}
        if art.get("rows") is not None and art.get("columns"):
            st.dataframe(pd.DataFrame(art["rows"], columns=art["columns"]), hide_index=True, height=min(35 * (len(art["rows"]) + 1) + 3, 300))
        else:
            st.caption(step["content"][:1500])


def show_chart(question, steps, message_index):
    fig = answer_chart(question, steps)
    if fig is not None:
        st.plotly_chart(fig, key=f"sql_chart_{message_index}", width="stretch",
                        config={"displaylogo": False, "scrollZoom": False})
        st.caption("Based on the final SQL result. Open the agent steps to inspect the data.")


DB_PATH = get_database()
st.session_state.setdefault("messages", [])

# ---------- sidebar ----------
with st.sidebar:
    st.header("Settings")
    api_key = get_api_key()
    if not api_key:
        api_key = st.text_input("Groq API key", type="password", help="Free key: https://console.groq.com/keys")
    model = st.selectbox("LLM", config.GROQ_MODELS)
    st.divider()
    with st.expander("Metric definitions"):
        st.caption(SCOPE)
        for name, meaning in DEFINITIONS.items():
            st.markdown(f"**{name}**")
            st.write(meaning)
    st.subheader("Try asking")
    for example in EXAMPLES:
        if st.button(example, width="stretch"):
            st.session_state.pending = example
    st.divider()
    if st.button("Clear chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    st.caption(
        "Data: [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) "
        "(CC BY-NC-SA 4.0), ~100k orders from 2016-2018."
    )

st.title("🛒 Olist AI Data Analyst")
st.caption("An agentic LLM assistant that answers business questions with SQL · LangGraph + Groq + SQLite")
chat_tab, report_tab = st.tabs(["💬 Ask the data", "📊 Weekly report"])

# ---------- chat ----------
with chat_tab:
    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg.get("steps"):
                with st.expander(f"Agent steps ({sum(s['type'] == 'tool_call' for s in msg['steps'])} tool calls)"):
                    for step in msg["steps"]:
                        show_step(step)
            st.markdown(msg["content"])
            if msg.get("steps") and msg.get("question"):
                show_chart(msg["question"], msg["steps"], i)

    typed = st.chat_input("Ask a question about orders, revenue, customers, deliveries or reviews")
    question = typed or st.session_state.pop("pending", None)

    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            chart_question = None
            if not api_key:
                answer, steps = "Please add your Groq API key in the sidebar first.", []
                st.markdown(answer)
            else:
                steps, answer = [], ""
                history = history_messages()
                with st.status("Planning and querying the database...", expanded=True) as status:
                    try:
                        for event in stream_agent(get_agent(api_key, model), question, history):
                            if event["type"] == "answer":
                                answer = event["content"]
                            else:
                                steps.append(event)
                                show_step(event)
                        chart_question = question
                        n_calls = sum(s["type"] == "tool_call" for s in steps)
                        status.update(label=f"Done: {n_calls} tool call(s)", state="complete", expanded=False)
                    except Exception as err:  # bad key, rate limit, network...
                        answer = f"Sorry, the request failed: `{err}`"
                        status.update(label="Failed", state="error")
                st.markdown(answer)
                if chart_question:
                    show_chart(question, steps, len(st.session_state.messages) + 1)
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append({"role": "assistant", "content": answer, "steps": steps,
                                          "question": chart_question})

# ---------- weekly report ----------
with report_tab:
    conn = connect_readonly(DB_PATH)
    default = default_week(conn)
    weeks = available_weeks(conn) or [default]
    col1, col2 = st.columns([2, 1])
    week = col1.selectbox(
        "Week", weeks, index=weeks.index(default) if default in weeks else 0,
        format_func=lambda d: f"Week of {d:%d %b %Y}",
        help="The dataset tails off after mid-Aug 2018, so later weeks have very few orders.",
    )
    use_llm = col2.toggle("LLM summary", value=bool(api_key), disabled=not api_key,
                          help="Off = rule-based summary (no API call)")
    if st.button("Generate report", type="primary"):
        with st.spinner("Computing metrics..."):
            try:
                llm = get_llm(api_key, model) if use_llm else None
                st.session_state.report = generate_report(conn, week, llm, model)
            except Exception as err:
                st.error(f"Report failed: {err}")
    if "report" in st.session_state:
        markdown, metrics = st.session_state.report
        st.download_button("Download as Markdown", markdown, file_name=f"weekly_report_{metrics['week_start']}.md")
        # smaller headings inside the app; the downloaded file keeps the originals
        st.markdown(markdown.replace("\n## ", "\n#### ").replace("# Weekly", "### Weekly", 1))
