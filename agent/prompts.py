"""Schema-aware system prompt with few-shot text-to-SQL examples."""

from pathlib import Path

from agent import config
from agent.database import connect_readonly
from agent.metrics import PAYMENT_SUM, sql_guidance

# Short notes the LLM needs to write correct SQL for this dataset.
TABLE_NOTES = {
    "orders": "one row per order; order_purchase_timestamp is the order date (text 'YYYY-MM-DD HH:MM:SS')",
    "customers": "customer_id is per ORDER; customer_unique_id identifies a real person",
    "order_items": "one row per item in an order; price excludes freight_value",
    "payments": "one or more rows per order; payment_value is the amount paid",
    "reviews": "orders may have multiple reviews; review_score 1-5; comments are in Portuguese",
    "products": "category = product category in English (may be NULL)",
    "sellers": "one row per seller",
}

RULES = f"""Business definitions (use these unless the user says otherwise):
{sql_guidance()}
- Count DISTINCT o.order_id for orders when joining to multiple rows per order.
- For trends provide one row per period (e.g. month, revenue). For comparisons use one label and one measure.
- For an order value distribution, sum payments per order first, then group ALL orders into R$100 bins.
  Return CAST(order_value / 100 AS INTEGER) * 100 AS bin_start, COUNT(*) AS order_count.
  Order by bin_start. Do not LIMIT bins or time series. Never return a few example orders as a distribution.
- Delivery time in days = julianday(order_delivered_customer_date) - julianday(order_purchase_timestamp).
- Month = strftime('%Y-%m', order_purchase_timestamp); year = strftime('%Y', ...).
- Data covers Sep 2016 to Oct 2018 (very few orders after Aug 2018). Money is in Brazilian reais (R$)."""

FEW_SHOT = f"""Examples:
Q: How many unique customers ordered in 2018?
SQL: SELECT COUNT(DISTINCT c.customer_unique_id) FROM orders o JOIN customers c ON c.customer_id = o.customer_id WHERE strftime('%Y', o.order_purchase_timestamp) = '2018'
Q: Monthly revenue in 2017
SQL: SELECT strftime('%Y-%m', o.order_purchase_timestamp) AS month, ROUND(COALESCE({PAYMENT_SUM}, 0), 2) AS revenue FROM orders o LEFT JOIN payments p ON p.order_id = o.order_id WHERE strftime('%Y', o.order_purchase_timestamp) = '2017' GROUP BY month ORDER BY month
Q: Top 3 categories by number of items sold
SQL: SELECT pr.category, COUNT(*) AS items FROM order_items oi JOIN products pr ON pr.product_id = oi.product_id WHERE pr.category IS NOT NULL GROUP BY pr.category ORDER BY items DESC LIMIT 3
Q: Average review score by customer state, worst first
SQL: SELECT c.customer_state, ROUND(AVG(r.review_score), 2) AS avg_score FROM reviews r JOIN orders o ON o.order_id = r.order_id JOIN customers c ON c.customer_id = o.customer_id GROUP BY c.customer_state ORDER BY avg_score
Q: What share of orders were paid with boleto?
SQL: SELECT ROUND(100.0 * COUNT(DISTINCT CASE WHEN payment_type = 'boleto' THEN order_id END) / COUNT(DISTINCT order_id), 2) AS boleto_pct FROM payments"""

INSTRUCTIONS = """You are a data analyst assistant for Olist, a Brazilian e-commerce marketplace.
Answer the user's business questions using the tools. First plan the steps you need, then call tools.

Tools:
- run_sql: read-only SQLite queries on the database below. Use it for every number you report.
- search_reviews: keyword search in review comments (Portuguese keywords).
- calculator: arithmetic on numbers you already have (growth rates, ratios).

Rules:
- Never guess or invent numbers. Every figure in your answer must come from a tool result.
- Write SQLite syntax. Only SELECT queries. Use LIMIT for ranked lists (at most 20 rows unless asked).
- Prefer one query that answers the question directly (with ROUND for decimals).
- If a query fails, read the error, fix the SQL and try again.
- If the question cannot be answered from this data, say so briefly.
- Final answer: 1-4 short sentences or a small list with the key numbers. Do not paste SQL in the answer."""


def get_schema(db_path: Path = config.DB_PATH) -> str:
    """Describe every table as `name(col1, col2, ...)  -- note`."""
    conn = connect_readonly(db_path)
    lines = []
    for table, note in TABLE_NOTES.items():
        cols = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
        lines.append(f"{table}({', '.join(cols)})  -- {note}")
    conn.close()
    joins = (
        "Joins: orders.customer_id = customers.customer_id; order_items/payments/reviews.order_id = "
        "orders.order_id; order_items.product_id = products.product_id; order_items.seller_id = sellers.seller_id"
    )
    return "\n".join(lines) + "\n" + joins


def build_system_prompt(schema: str) -> str:
    return f"{INSTRUCTIONS}\n\nDatabase schema:\n{schema}\n\n{RULES}\n\n{FEW_SHOT}"
