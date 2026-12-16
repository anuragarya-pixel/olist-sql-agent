"""Safety checks that run before and after the LLM touches the database.

1. Input check  - only a single read-only SELECT/WITH query is allowed.
2. Execution    - the database is opened read-only, queries time out, rows are capped.
3. Output check - the final answer is flagged if it quotes numbers that no tool produced.
"""

import re
import sqlite3
import time

from agent import config


class GuardrailError(ValueError):
    """Raised when a query is not allowed to run."""


BLOCKED = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum|reindex|truncate)\b"
    r"|\breplace\s+into\b",
    re.IGNORECASE,
)


def _strip_strings_and_comments(sql: str) -> str:
    """Remove 'string literals' and -- / /* */ comments so keywords inside them are ignored."""
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)
    sql = re.sub(r"--[^\n]*", " ", sql)
    return re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)


def validate_sql(query: str) -> str:
    """Return the cleaned query, or raise GuardrailError explaining why it was rejected."""
    query = query.strip().rstrip(";").strip()
    code = _strip_strings_and_comments(query).strip()
    if not code:
        raise GuardrailError("The query is empty.")
    if ";" in code:
        raise GuardrailError("Only one SQL statement can be run at a time.")
    if not re.match(r"^(select|with)\b", code, re.IGNORECASE):
        raise GuardrailError("Only SELECT queries are allowed (read-only access).")
    match = BLOCKED.search(code)
    if match:
        raise GuardrailError(f"'{match.group(0).upper()}' is not allowed: the database is read-only.")
    return query


def execute_readonly(conn: sqlite3.Connection, query: str) -> tuple[list[str], list[tuple], bool]:
    """Run a validated query with a time limit and a row cap.

    Returns (column names, rows, truncated?).
    """
    query = validate_sql(query)
    deadline = time.monotonic() + config.QUERY_TIMEOUT_SECONDS
    # SQLite calls this every 10k steps; returning True stops the query.
    conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    try:
        cursor = conn.execute(query)
        rows = cursor.fetchmany(config.MAX_ROWS_FETCHED + 1)
    except sqlite3.OperationalError as err:
        if "interrupted" in str(err):
            raise GuardrailError(
                f"The query took longer than {config.QUERY_TIMEOUT_SECONDS}s. Simplify it or add filters."
            ) from err
        raise
    finally:
        conn.set_progress_handler(None, 0)
    columns = [d[0] for d in cursor.description or []]
    truncated = len(rows) > config.MAX_ROWS_FETCHED
    return columns, rows[: config.MAX_ROWS_FETCHED], truncated


NUMBER = re.compile(r"\d[\d,]*\.?\d*")


def unsupported_answer(answer: str, tool_outputs: list[str]) -> bool:
    """True if the answer contains figures but no tool returned any data this turn."""
    has_numbers = bool(NUMBER.search(answer))
    has_data = any(out and not out.startswith("Error") for out in tool_outputs)
    return has_numbers and not has_data


UNVERIFIED_NOTE = (
    "\n\n> ⚠️ These figures were not checked against the database. Ask again to get a verified answer."
)
