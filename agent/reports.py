"""Automated weekly sales and customer-retention report.

The numbers are computed with fixed SQL queries (so they are always correct); the LLM only
writes the short executive summary on top. Without an API key, a rule-based summary is used.

    python -m agent.reports                      # latest full week, LLM summary if GROQ_API_KEY is set
    python -m agent.reports --week 2018-07-02    # a specific week (any date inside it)
    python -m agent.reports --no-llm             # skip the LLM
"""

import argparse
import json
import os
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

from agent import config
from agent.database import connect_readonly

WEEK_START_SQL = "date(o.order_purchase_timestamp, 'weekday 0', '-6 days')"  # Monday of that week


def week_monday(day: date) -> date:
    return day - timedelta(days=day.weekday())


def available_weeks(conn: sqlite3.Connection, min_orders: int = 100) -> list[date]:
    """Mondays of weeks with enough orders to report on, newest first."""
    rows = conn.execute(
        f"SELECT {WEEK_START_SQL} AS wk, COUNT(*) FROM orders o GROUP BY wk HAVING COUNT(*) >= ? ORDER BY wk DESC",
        (min_orders,),
    ).fetchall()
    return [date.fromisoformat(r[0]) for r in rows]


def default_week(conn: sqlite3.Connection) -> date:
    """Latest full-volume week. The dataset tails off in late Aug 2018, so the last weeks
    are incomplete; a normal mid-2018 week has 1,500-2,000 orders."""
    weeks = available_weeks(conn, min_orders=1500) or available_weeks(conn, min_orders=1)
    return weeks[0]


def _one(conn, sql, params=()):
    return conn.execute(sql, params).fetchone()[0]


def week_metrics(conn: sqlite3.Connection, start: date) -> dict:
    s, e = start.isoformat(), (start + timedelta(days=7)).isoformat()
    in_week = "o.order_purchase_timestamp >= ? AND o.order_purchase_timestamp < ?"
    p = (s, e)

    orders = _one(conn, f"SELECT COUNT(*) FROM orders o WHERE {in_week}", p)
    revenue = _one(conn, f"SELECT COALESCE(SUM(pay.payment_value), 0) FROM orders o JOIN payments pay ON pay.order_id = o.order_id WHERE {in_week}", p)
    customers = _one(conn, f"SELECT COUNT(DISTINCT c.customer_unique_id) FROM orders o JOIN customers c ON c.customer_id = o.customer_id WHERE {in_week}", p)
    new_customers = _one(
        conn,
        f"""WITH first_order AS (
                SELECT c.customer_unique_id AS uid, MIN(o.order_purchase_timestamp) AS first_ts
                FROM orders o JOIN customers c ON c.customer_id = o.customer_id GROUP BY uid)
            SELECT COUNT(DISTINCT c.customer_unique_id)
            FROM orders o JOIN customers c ON c.customer_id = o.customer_id
            JOIN first_order f ON f.uid = c.customer_unique_id
            WHERE {in_week} AND f.first_ts >= ? AND f.first_ts < ?""",
        (*p, *p),
    )
    repeat_rate = _one(
        conn,
        """SELECT 100.0 * SUM(n > 1) / COUNT(*) FROM (
               SELECT c.customer_unique_id, COUNT(*) AS n FROM orders o
               JOIN customers c ON c.customer_id = o.customer_id
               WHERE o.order_purchase_timestamp < ? GROUP BY c.customer_unique_id)""",
        (e,),
    )
    avg_review = _one(conn, f"SELECT AVG(r.review_score) FROM orders o JOIN reviews r ON r.order_id = o.order_id WHERE {in_week}", p)
    late_rate = _one(
        conn,
        f"""SELECT 100.0 * SUM(o.order_delivered_customer_date > o.order_estimated_delivery_date) / COUNT(*)
            FROM orders o WHERE {in_week} AND o.order_status = 'delivered'
            AND o.order_delivered_customer_date IS NOT NULL""",
        p,
    )
    cancel_rate = _one(conn, f"SELECT 100.0 * SUM(o.order_status = 'canceled') / COUNT(*) FROM orders o WHERE {in_week}", p) if orders else None
    top_categories = conn.execute(
        f"""SELECT pr.category, ROUND(SUM(oi.price), 2) AS revenue, COUNT(DISTINCT o.order_id) AS orders
            FROM orders o JOIN order_items oi ON oi.order_id = o.order_id
            JOIN products pr ON pr.product_id = oi.product_id
            WHERE {in_week} AND pr.category IS NOT NULL
            GROUP BY pr.category ORDER BY revenue DESC LIMIT 5""",
        p,
    ).fetchall()
    top_states = conn.execute(
        f"""SELECT c.customer_state, COUNT(*) AS orders FROM orders o JOIN customers c ON c.customer_id = o.customer_id
            WHERE {in_week} GROUP BY c.customer_state ORDER BY orders DESC LIMIT 3""",
        p,
    ).fetchall()

    returning = customers - new_customers
    return {
        "week_start": s,
        "week_end": (start + timedelta(days=6)).isoformat(),
        "orders": orders,
        "revenue": round(revenue, 2),
        "avg_order_value": round(revenue / orders, 2) if orders else None,
        "customers": customers,
        "new_customers": new_customers,
        "returning_customers": returning,
        "returning_share_pct": round(100 * returning / customers, 2) if customers else None,
        "repeat_purchase_rate_to_date_pct": round(repeat_rate, 2) if repeat_rate is not None else None,
        "avg_review_score": round(avg_review, 2) if avg_review is not None else None,
        "late_delivery_pct": round(late_rate, 2) if late_rate is not None else None,
        "cancel_rate_pct": round(cancel_rate, 2) if cancel_rate is not None else None,
        "top_categories": [{"category": c, "revenue": r, "orders": n} for c, r, n in top_categories],
        "top_states": [{"state": st, "orders": n} for st, n in top_states],
    }


def pct_change(new, old) -> Optional[float]:
    if new is None or not old:
        return None
    return round(100 * (new - old) / old, 1)


KPIS = [  # (key, label, format)
    ("orders", "Orders", "{:,}"),
    ("revenue", "Revenue (R$)", "{:,.2f}"),
    ("avg_order_value", "Average order value (R$)", "{:,.2f}"),
    ("customers", "Customers", "{:,}"),
    ("new_customers", "New customers", "{:,}"),
    ("returning_customers", "Returning customers", "{:,}"),
    ("returning_share_pct", "Returning customer share (%)", "{:.2f}"),
    ("repeat_purchase_rate_to_date_pct", "Repeat purchase rate to date (%)", "{:.2f}"),
    ("avg_review_score", "Average review score (1-5)", "{:.2f}"),
    ("late_delivery_pct", "Late deliveries (%)", "{:.2f}"),
    ("cancel_rate_pct", "Canceled orders (%)", "{:.2f}"),
]


def rule_based_summary(cur: dict, prev: dict) -> str:
    def trend(key, label):
        change = pct_change(cur[key], prev[key])
        if change is None:
            return f"{label}: {cur[key]}"
        word = "up" if change >= 0 else "down"
        return f"{label} {word} {abs(change)}% week over week"

    top = cur["top_categories"][0]["category"] if cur["top_categories"] else "n/a"
    return "\n".join([
        f"- {cur['orders']:,} orders and R$ {cur['revenue']:,.2f} revenue ({trend('revenue', 'revenue')}).",
        f"- {cur['new_customers']:,} new and {cur['returning_customers']:,} returning customers; "
        f"repeat purchase rate to date is {cur['repeat_purchase_rate_to_date_pct']}%.",
        f"- Average review score {cur['avg_review_score']}; {cur['late_delivery_pct']}% of delivered orders arrived late.",
        f"- Top category by revenue: {top}.",
    ])


SUMMARY_PROMPT = """You write the weekly business summary for Olist's management team.
Using ONLY the metrics below (this week vs previous week), write 4-5 short bullet points:
sales trend, customers and retention, customer experience (reviews, late deliveries),
top categories, and one practical recommendation. Quote exact numbers. No title, no preamble.

This week:
{cur}

Previous week:
{prev}"""


def llm_summary(llm, cur: dict, prev: dict) -> str:
    prompt = SUMMARY_PROMPT.format(cur=json.dumps(cur, indent=1), prev=json.dumps(prev, indent=1))
    return llm.invoke(prompt).content.strip()


def render_markdown(cur: dict, prev: dict, summary: str, summary_source: str) -> str:
    start = date.fromisoformat(cur["week_start"])
    end = date.fromisoformat(cur["week_end"])
    lines = [
        f"# Weekly Sales & Retention Report: {start:%d %b} – {end:%d %b %Y}",
        "",
        "## Summary",
        summary,
        "",
        "## Key metrics",
        "| Metric | This week | Previous week | Change |",
        "|---|---:|---:|---:|",
    ]
    for key, label, fmt in KPIS:
        c, p = cur[key], prev[key]
        change = pct_change(c, p)
        lines.append(
            f"| {label} | {fmt.format(c) if c is not None else '–'} | "
            f"{fmt.format(p) if p is not None else '–'} | "
            f"{f'{change:+.1f}%' if change is not None else '–'} |"
        )
    lines += ["", "## Top categories by revenue", "| Category | Revenue (R$) | Orders |", "|---|---:|---:|"]
    lines += [f"| {t['category']} | {t['revenue']:,.2f} | {t['orders']:,} |" for t in cur["top_categories"]]
    lines += ["", "## Top states by orders", "| State | Orders |", "|---|---:|"]
    lines += [f"| {t['state']} | {t['orders']:,} |" for t in cur["top_states"]]
    lines += [
        "",
        f"_Generated automatically on {datetime.now():%d %b %Y %H:%M}. Figures are computed with SQL; "
        f"summary written by {summary_source}._",
        "",
    ]
    return "\n".join(lines)


def generate_report(conn: sqlite3.Connection, week: Optional[date] = None, llm=None, model_name: str = "") -> tuple[str, dict]:
    start = week_monday(week) if week else default_week(conn)
    cur = week_metrics(conn, start)
    prev = week_metrics(conn, start - timedelta(days=7))
    summary = llm_summary(llm, cur, prev) if llm is not None else ""
    if summary:
        source = model_name or "an LLM"
    else:
        summary, source = rule_based_summary(cur, prev), "rule-based template"
    return render_markdown(cur, prev, summary, source), cur


def save_report(markdown: str, week_start: str, out_dir: Path = config.REPORTS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"weekly_report_{week_start}.md"
    path.write_text(markdown, encoding="utf-8")
    return path


def main():
    from dotenv import load_dotenv

    from agent.database import ensure_database
    from agent.graph import get_llm

    parser = argparse.ArgumentParser(description="Generate the weekly sales & retention report.")
    parser.add_argument("--week", type=date.fromisoformat, help="any date in the week (YYYY-MM-DD)")
    parser.add_argument("--no-llm", action="store_true", help="use the rule-based summary")
    parser.add_argument("--model", default=config.DEFAULT_MODEL)
    args = parser.parse_args()

    load_dotenv()
    conn = connect_readonly(ensure_database(progress=print))
    key = os.getenv("GROQ_API_KEY")
    llm = None if args.no_llm or not key else get_llm(key, args.model)
    markdown, cur = generate_report(conn, args.week, llm, args.model)
    print(f"Saved {save_report(markdown, cur['week_start'])}")


if __name__ == "__main__":
    main()
