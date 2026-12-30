"""The three tools the agent can call: run_sql, search_reviews and calculator."""

import ast
import operator
import re
import sqlite3
from pathlib import Path

from langchain_core.tools import tool

from agent import config
from agent.database import connect_readonly
from agent.guardrails import GuardrailError, execute_readonly


def format_table(columns: list[str], rows: list[tuple], max_rows: int = config.MAX_ROWS_TO_LLM) -> str:
    """Render rows as a compact pipe-separated table for the LLM."""

    def cell(value):
        if isinstance(value, float):
            return f"{value:.4g}" if abs(value) < 1e6 else f"{value:.0f}"
        text = "NULL" if value is None else str(value)
        return text if len(text) <= 120 else text[:117] + "..."

    lines = [" | ".join(columns)]
    lines += [" | ".join(cell(v) for v in row) for row in rows[:max_rows]]
    if len(rows) > max_rows:
        lines.append(f"... ({len(rows) - max_rows} more rows not shown)")
    return "\n".join(lines)


# ---------- calculator (safe: only arithmetic, no eval) ----------
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max}


def safe_calculate(expression: str) -> float:
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError("Only numbers, + - * / % ** and round/abs/min/max are allowed")

    expression = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expression)  # 7,544 -> 7544
    return ev(ast.parse(expression.replace("^", "**"), mode="eval"))


# ---------- tool factory ----------
def make_tools(db_path: Path = config.DB_PATH) -> list:
    conn = connect_readonly(db_path)

    @tool(response_format="content_and_artifact")
    def run_sql(query: str):
        """Run ONE read-only SQLite SELECT query on the Olist database and return the result table.

        Use it for any question about orders, revenue, customers, products, sellers,
        payments, deliveries or review scores.
        """
        try:
            columns, rows, truncated = execute_readonly(conn, query)
        except (GuardrailError, sqlite3.Error) as err:
            return (
                f"Error: {str(err).rstrip('.')}. Fix the query and try again.",
                {"sql": query, "error": str(err)},
            )
        note = f"\n(Result capped at {config.MAX_ROWS_FETCHED} rows.)" if truncated else ""
        content = f"{len(rows)} row(s)\n{format_table(columns, rows)}{note}"
        return content, {"sql": query, "columns": columns, "rows": rows, "truncated": truncated}

    @tool(response_format="content_and_artifact")
    def search_reviews(keywords: str, min_score: int = 1, max_score: int = 5, limit: int = 8):
        """Full-text search over customer review comments. Reviews are written in PORTUGUESE,
        so pass Portuguese keywords (e.g. 'atraso atrasado' for late delivery, 'quebrado' for broken,
        'recomendo' for recommend). Any keyword can match. Optionally filter by review score (1-5).
        Returns how many reviews match, their average score and a few example comments.
        """
        words = re.findall(r"\w+", keywords, flags=re.UNICODE)
        if not words:
            return "Error: give at least one keyword.", {"error": "no keywords"}
        match = " OR ".join(f'"{w}"' for w in words)
        base = (
            "FROM reviews_fts f JOIN reviews r ON r.review_id = f.review_id "
            "WHERE reviews_fts MATCH ? AND r.review_score BETWEEN ? AND ?"
        )
        params = (match, min_score, max_score)
        total, avg = conn.execute(f"SELECT COUNT(*), AVG(r.review_score) {base}", params).fetchone()
        columns = ["review_score", "review_date", "order_id", "comment"]
        rows = conn.execute(
            "SELECT r.review_score, substr(r.review_creation_date, 1, 10), r.order_id, "
            "trim(coalesce(r.review_comment_title || ': ', '') || coalesce(r.review_comment_message, '')) "
            f"{base} ORDER BY r.review_creation_date DESC LIMIT ?",
            (*params, max(1, min(limit, 20))),
        ).fetchall()
        avg_text = f"{avg:.2f}" if avg is not None else "n/a"
        content = (
            f"{total} matching review(s), average score {avg_text}. Most recent examples:\n"
            + format_table(columns, rows)
        )
        return content, {"query": match, "columns": columns, "rows": rows, "total": total}

    @tool
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression, e.g. '(7544 - 4631) / 4631 * 100'.
        Use it for percentages, growth rates and other maths on numbers you already have."""
        try:
            return str(round(safe_calculate(expression), 6))
        except Exception as err:
            return f"Error: {err}"

    return [run_sql, search_reviews, calculator]
