import json
import sqlite3
from datetime import date

import pytest
from langchain_core.messages import AIMessage

from agent import config
from agent.database import connect_readonly
from agent.graph import build_agent, run_agent
from agent.guardrails import GuardrailError, UNVERIFIED_NOTE, execute_readonly, validate_sql
from agent.prompts import build_system_prompt, get_schema
from agent.reports import generate_report, week_metrics
from agent.tools import make_tools, safe_calculate
from evaluate import QUESTIONS, answer_contains, results_match


def call(name, args, id="1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id}])


# ---------- database ----------
def test_database_tables_and_english_categories(db_path):
    conn = connect_readonly(db_path)
    assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 4
    cats = dict(conn.execute("SELECT product_id, category FROM products"))
    assert cats == {"p1": "health_beauty", "p2": "bed_bath_table", "p3": "pc_gamer"}


def test_database_is_read_only(db_path):
    conn = connect_readonly(db_path)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM orders")


# ---------- guardrails ----------
@pytest.mark.parametrize("sql", [
    "SELECT 1", "  select * from orders;  ", "WITH t AS (SELECT 1) SELECT * FROM t",
    "SELECT * FROM reviews WHERE review_comment_message LIKE '%delete%'",
    "SELECT REPLACE(customer_city, ' ', '_') FROM customers",
])
def test_allowed_queries(sql):
    assert validate_sql(sql)


@pytest.mark.parametrize("sql", [
    "DROP TABLE orders", "SELECT 1; DROP TABLE orders", "PRAGMA table_info(orders)",
    "UPDATE orders SET order_status = 'x'", "ATTACH 'x.db' AS x", "", "INSERT INTO sellers VALUES (1)",
])
def test_blocked_queries(sql):
    with pytest.raises(GuardrailError):
        validate_sql(sql)


def test_row_cap(db_path, monkeypatch):
    monkeypatch.setattr(config, "MAX_ROWS_FETCHED", 2)
    cols, rows, truncated = execute_readonly(connect_readonly(db_path), "SELECT * FROM orders")
    assert len(rows) == 2 and truncated and cols[0] == "order_id"


# ---------- tools ----------
def test_run_sql_tool(db_path):
    run_sql = make_tools(db_path)[0]
    msg = run_sql.invoke({"type": "tool_call", "name": "run_sql", "id": "1",
                          "args": {"query": "SELECT order_status, COUNT(*) AS n FROM orders GROUP BY 1"}})
    assert "delivered | 3" in msg.content
    assert msg.artifact["rows"] == [("canceled", 1), ("delivered", 3)]


def test_run_sql_tool_returns_errors_to_the_llm(db_path):
    run_sql = make_tools(db_path)[0]
    assert run_sql.invoke({"query": "SELECT nope FROM orders"}).startswith("Error: no such column")
    assert "read-only" in run_sql.invoke({"query": "DELETE FROM orders"})


def test_search_reviews_tool(db_path):
    search = make_tools(db_path)[1]
    out = search.invoke({"keywords": "atraso", "max_score": 2})
    assert out.startswith("1 matching review(s), average score 1.00")


def test_calculator():
    assert safe_calculate("(7544 - 4631) / 4631 * 100") == pytest.approx(62.902, abs=1e-3)
    assert safe_calculate("round(2,345.678 / 3, 1)") == 781.9
    with pytest.raises(Exception):
        safe_calculate("__import__('os').system('ls')")


# ---------- prompt ----------
def test_prompt_contains_schema_and_examples(db_path):
    prompt = build_system_prompt(get_schema(db_path))
    assert "orders(order_id, customer_id" in prompt
    assert "customer_unique_id identifies a real person" in prompt
    assert prompt.count("SQL: SELECT") == 5


# ---------- agent graph ----------
def test_agent_uses_tools_then_answers(db_path, scripted):
    llm = scripted(
        call("run_sql", {"query": "SELECT COUNT(*) AS n FROM orders"}),
        AIMessage(content="There are 4 orders."),
    )
    result = run_agent(build_agent(llm, db_path), "How many orders?")
    assert result["answer"] == "There are 4 orders."
    assert result["last_sql"]["rows"] == [(4,)]
    assert [s["type"] for s in result["steps"]] == ["tool_call", "tool_result"]


def test_agent_recovers_from_sql_error(db_path, scripted):
    llm = scripted(
        call("run_sql", {"query": "SELECT COUNT(*) FROM order"}, "1"),
        call("run_sql", {"query": "SELECT COUNT(*) FROM orders"}, "2"),
        AIMessage(content="4 orders."),
    )
    result = run_agent(build_agent(llm, db_path), "How many orders?")
    assert result["steps"][1]["content"].startswith("Error")
    assert result["last_sql"]["rows"] == [(4,)]


def test_output_check_flags_unverified_numbers(db_path, scripted):
    result = run_agent(build_agent(scripted(AIMessage(content="Revenue was 1,000,000.")), db_path), "Revenue?")
    assert result["answer"].endswith(UNVERIFIED_NOTE)


def test_step_limit_stops_tool_loops(db_path, scripted):
    llm = scripted(*[call("calculator", {"expression": "1+1"}, str(i)) for i in range(2)],
                   AIMessage(content="Stopped after the step limit."))
    result = run_agent(build_agent(llm, db_path, max_steps=2), "loop forever")
    assert sum(s["type"] == "tool_call" for s in result["steps"]) == 2
    assert result["answer"] == "Stopped after the step limit."


# ---------- weekly report ----------
def test_week_metrics(db_path):
    m = week_metrics(connect_readonly(db_path), date(2018, 8, 13))
    assert m["orders"] == 2 and m["revenue"] == 200.0
    assert m["returning_customers"] == 1  # u1 ordered before (o1)
    assert m["new_customers"] == 1
    assert m["cancel_rate_pct"] == 50.0
    assert m["top_categories"][0]["category"] == "health_beauty"


def test_report_markdown_without_llm(db_path):
    markdown, _ = generate_report(connect_readonly(db_path), date(2018, 8, 15))
    assert markdown.startswith("# Weekly Sales & Retention Report: 13 Aug")
    assert "| Orders | 2 | 2 | +0.0% |" in markdown
    assert "rule-based template" in markdown


# ---------- evaluation ----------
def test_reference_sql_runs(db_path):
    conn = connect_readonly(db_path)
    questions = json.loads(QUESTIONS.read_text())
    assert len(questions) == 40
    for q in questions:
        conn.execute(q["sql"]).fetchall()


def test_results_match():
    assert results_match([(4.28,), (2.55,)], [("late", 2.551, 10), ("on time", 4.279, 90)])
    assert results_match([(0.0811,)], [(8.11,)])  # fraction vs percent
    assert results_match([("SP",)], [("SP", 41746)])
    assert not results_match([(96096,)], [(99441,)])
    assert not results_match([("a", 1.0), ("b", 2.0)], [("a", 1.0)])


def test_answer_contains():
    assert answer_contains([(62.9,)], "Orders grew by about 62.90%.")
    assert answer_contains([("Monday",)], "Monday is the busiest day.")
    assert not answer_contains([(16008872.12,)], "About R$ 16 million.")
