"""Business vocabulary and calculations shared by chat and the weekly report."""

from datetime import date, timedelta
import sqlite3

# Keep the wording plain. These definitions also appear in the sidebar and export.
DEFINITIONS = {
    "Revenue": "Sum all payments in Brazilian reais (R$). For a category, product or seller, "
               "use item prices excluding freight so a payment is never counted once per item.",
    "Average order value": "Divide total payment revenue by the number of distinct orders. "
                           "Count a split payment as one order and an unpaid order as zero revenue.",
    "Repeat customer rate": "Percentage of distinct customers with at least two distinct orders. "
                            "Use all orders through the period end unless asked to count only within a period.",
    "Late delivery rate": "Among delivered orders with both dates recorded, the percentage whose "
                          "actual delivery timestamp is later than the estimated timestamp.",
    "Customer retention rate": "Percentage of distinct customers from the previous period who also "
                               "ordered in the current period. Weekly reports compare consecutive "
                               "Monday–Sunday weeks.",
}

SCOPE = ("Use purchase dates and all order statuses unless a metric or question specifies otherwise. "
         "Identify each customer by customer_unique_id. An empty denominator gives an undefined rate.")

# Use the same expressions in the report queries and the SQL-writing instructions.
PAYMENT_SUM = "SUM(p.payment_value)"
ITEM_SUM = "SUM(oi.price)"
AOV = f"1.0 * COALESCE({PAYMENT_SUM}, 0) / NULLIF(COUNT(DISTINCT o.order_id), 0)"
LATE = "o.order_delivered_customer_date > o.order_estimated_delivery_date"
DELIVERED = """o.order_status = 'delivered' AND o.order_delivered_customer_date IS NOT NULL
               AND o.order_estimated_delivery_date IS NOT NULL"""
REPEAT = "100.0 * SUM(n >= 2) / NULLIF(COUNT(*), 0)"
RETENTION = "100.0 * COUNT(current_buyers.uid) / NULLIF(COUNT(*), 0)"


def glossary() -> str:
    return SCOPE + "\n" + "\n".join(f"- {name} — {meaning}" for name, meaning in DEFINITIONS.items())


def sql_guidance() -> str:
    return f"""{glossary()}
- Use orders o LEFT JOIN payments p ON p.order_id = o.order_id for revenue ({PAYMENT_SUM}) and AOV ({AOV}).
- For category, product or seller revenue use {ITEM_SUM} from order_items oi without joining payments.
- Late delivery percentage = 100.0 * AVG({LATE}) WHERE {DELIVERED}.
- Repeat purchase rate = {REPEAT} over one row per customer with COUNT(DISTINCT o.order_id) AS n.
- Retention = {RETENTION} from previous_buyers LEFT JOIN current_buyers USING (uid).
  Each set contains DISTINCT customer_unique_id AS uid. Use consecutive periods and name both.
- Returning share uses current buyers as denominator and any prior order. It differs from retention."""


def period_metrics(conn: sqlite3.Connection, start: date, end: date) -> dict:
    """Five KPIs for [start, end). Repeat purchases are cumulative through end."""
    if end <= start:
        raise ValueError("The end of the period must be after its start.")
    params = {"start": start.isoformat(), "end": end.isoformat(),
              "previous": (start - (end - start)).isoformat()}
    window = "o.order_purchase_timestamp >= :start AND o.order_purchase_timestamp < :end"
    revenue, aov = conn.execute(f"""
        SELECT COALESCE({PAYMENT_SUM}, 0), {AOV}
        FROM orders o LEFT JOIN payments p ON p.order_id = o.order_id
        WHERE {window}""", params).fetchone()
    late = conn.execute(f"""
        SELECT 100.0 * AVG({LATE}) FROM orders o
        WHERE {window} AND {DELIVERED}""", params).fetchone()[0]
    repeat = conn.execute(f"""
        SELECT {REPEAT} FROM (
            SELECT c.customer_unique_id, COUNT(DISTINCT o.order_id) AS n
            FROM orders o JOIN customers c ON c.customer_id = o.customer_id
            WHERE o.order_purchase_timestamp < :end AND c.customer_unique_id IS NOT NULL
            GROUP BY c.customer_unique_id
        )""", params).fetchone()[0]
    retention = conn.execute(f"""
        WITH buyers AS (
            SELECT c.customer_unique_id AS uid, o.order_purchase_timestamp AS purchased
            FROM orders o JOIN customers c ON c.customer_id = o.customer_id
            WHERE o.order_purchase_timestamp >= :previous AND o.order_purchase_timestamp < :end
              AND c.customer_unique_id IS NOT NULL
        ), previous_buyers AS (SELECT DISTINCT uid FROM buyers WHERE purchased < :start),
           current_buyers AS (SELECT DISTINCT uid FROM buyers WHERE purchased >= :start)
        SELECT {RETENTION} FROM previous_buyers LEFT JOIN current_buyers USING (uid)
    """, params).fetchone()[0]
    values = {"revenue": revenue, "avg_order_value": aov, "late_delivery_pct": late,
              "repeat_purchase_rate_to_date_pct": repeat, "customer_retention_pct": retention}
    return {key: round(value, 2) if value is not None else None for key, value in values.items()}
