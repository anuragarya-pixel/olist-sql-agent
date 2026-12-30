"""Offline checks for charts, metric math and the two Streamlit tabs."""

import sqlite3
from datetime import date
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from agent import config, graph
from agent.charts import answer_chart, make_chart
from agent.database import connect_readonly
from agent.metrics import DEFINITIONS, period_metrics
from agent.prompts import build_system_prompt
from agent.reports import generate_report, week_metrics


def table(columns, rows, **kwargs):
    return dict(columns=columns.split(), rows=rows, **kwargs)


def test_months_are_ordered_with_values():
    fig = make_chart("Monthly revenue", table("month revenue", [("2017-10", 8), ("2017-02", 7)]))
    assert fig.data[0].mode == "lines+markers"
    assert list(fig.data[0].y) == [7, 8]
    assert "R$" in fig.layout.yaxis.title.text


def test_bar_orientation():
    fig = make_chart("Top categories", table("category revenue", [("toys", 20), ("food", 8)]))
    assert fig.data[0].orientation == "h" and list(fig.data[0].y) == ["toys", "food"]
    fig = make_chart("Orders by payment method", table("orders payment_type", [(4, "card"), (2, "cash")]))
    assert fig.data[0].orientation == "v" and list(fig.data[0].x) == ["card", "cash"]


def test_histogram_and_sql_bins():
    q = "Distribution of order values"
    assert make_chart(q, table("order_value", [(5,), (7,), (8,)])).data[0].type == "histogram"
    bins = table("bin_start order_count", [(0, 85000), (200, 15000)])
    fig = make_chart(q, bins)
    assert list(fig.data[0].x) == [50, 250] and sum(fig.data[0].y) == 100000
    assert make_chart(q, table("order_value", [(1,), (2,)], sql="SELECT value FROM t LIMIT 2")) is None


@pytest.mark.parametrize("result", [
    {}, table("n", [(1,)]), table("month revenue", [("Jan", 5), ("Feb", None)]),
    table("state count", [("SP", 1), ("SP", 2)]), table("order_id price", [("a", 2), ("b", 9)]),
    table("month orders", [(1, 7), (2, 4)], truncated=True),
    table("x y z", [("a", 5, 6), ("b", 8, 9)]),
])
def test_skip_incomplete_or_unclear_tables(result):
    assert make_chart("Show results", result) is None


def test_skip_intermediate_queries():
    def step(artifact):
        return dict(type="tool_result", name="run_sql", artifact=artifact)
    steps = [step(table("state orders", [("RJ", 4), ("SP", 6)])), step(table("total", [(10,)]))]
    assert answer_chart("How many orders?", steps) is None


def test_metric_definitions_and_export(db_path):
    conn = connect_readonly(db_path)
    report, data = generate_report(conn, date(2018, 8, 13))
    assert data["customer_retention_pct"] == 50
    assert data["repeat_purchase_rate_to_date_pct"] == 33.33
    assert data["avg_order_value"] == 100 and data["late_delivery_pct"] == 0
    for key, definition in DEFINITIONS.items():
        assert key in report and definition in report
        assert definition in build_system_prompt("schema")
    first = week_metrics(conn, date(2018, 8, 6))
    assert first["customer_retention_pct"] is None and first["late_delivery_pct"] == 50
    empty = week_metrics(conn, date(2018, 8, 20))
    assert empty["customer_retention_pct"] == 0 and empty["avg_order_value"] is None
    assert empty["late_delivery_pct"] is None
    conn.close()


def test_split_payments_and_duplicate_customers(db_path):
    conn = sqlite3.connect(":memory:")
    source = connect_readonly(db_path)
    source.backup(conn)
    source.close()
    conn.execute("UPDATE payments SET payment_value = 100 WHERE order_id = 'o3'")
    conn.execute("INSERT INTO payments VALUES ('o3', 2, 'voucher', 1, 45)")
    conn.execute("UPDATE customers SET customer_unique_id = 'u1' WHERE customer_id = 'c4'")
    data = period_metrics(conn, date(2018, 8, 13), date(2018, 8, 20))
    assert data["revenue"] == 200 and data["avg_order_value"] == 100
    assert data["customer_retention_pct"] == 50
    conn.close()


def test_app_charts_survive_reruns(db_path, scripted, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", db_path)
    monkeypatch.setenv("GROQ_API_KEY", "offline")
    sql = "SELECT payment_type, COUNT(DISTINCT order_id) AS orders FROM payments GROUP BY payment_type"
    def messages(i):
        yield AIMessage(content="", tool_calls=[dict(name="run_sql", args={"query": sql}, id=str(i))])
        yield AIMessage(content="Credit card was used for two orders.")
    llm = scripted(*messages(1), *messages(2))
    monkeypatch.setattr(graph, "get_llm", lambda *args: llm)
    app = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app), default_timeout=60).run()
    for count in (1, 2):
        at.chat_input[0].set_value("Orders by payment method").run()
        assert not at.exception and len(at.get("plotly_chart")) == count
    at.run()
    assert not at.exception and len(at.get("plotly_chart")) == 2
    next(b for b in at.button if b.label == "Clear chat").click().run()
    assert not at.exception and not at.get("plotly_chart")
