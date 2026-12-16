"""Measure text-to-SQL accuracy on the 40 questions in eval/questions.json.

For each question the agent runs from scratch. It counts as correct if either:
  * sql_match:    the result of the agent's last SQL query matches the reference query's result, or
  * answer_match: the final answer text contains the reference answer (for questions where the
                  agent finishes with the calculator, e.g. growth rates).

Progress is saved after every question in eval/results.jsonl, so if you hit Groq's free-tier
limit you can simply run the command again later and it continues where it stopped.

    python evaluate.py                    # run all remaining questions
    python evaluate.py --limit 10         # only the next 10
    python evaluate.py --fresh            # start over
    python evaluate.py --summary          # just rebuild eval/summary.md
"""

import argparse
import json
import os
import re
import sqlite3
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from agent import config

ROOT = Path(__file__).resolve().parent
QUESTIONS = ROOT / "eval" / "questions.json"
RESULTS = ROOT / "eval" / "results.jsonl"
SUMMARY = ROOT / "eval" / "summary.md"


# ---------- comparing results ----------
def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _num_equal(a: float, b: float) -> bool:
    """Equal within rounding, also accepting 0.0811 vs 8.11 (fraction vs percentage)."""
    return any(abs(a * f - b) <= 0.011 + 0.001 * abs(b) for f in (1, 100, 0.01))


def _norm_text(v) -> str:
    return str(v).strip().lower().replace("_", " ")


def _columns_equal(gold_col: list, pred_col: list) -> bool:
    if all(_is_number(v) for v in gold_col if v is not None):
        if not all(_is_number(v) or v is None for v in pred_col):
            return False
        g = sorted(v for v in gold_col if v is not None)
        p = sorted(v for v in pred_col if v is not None)
        return len(g) == len(p) and all(_num_equal(x, y) for x, y in zip(p, g))
    return sorted(map(_norm_text, gold_col)) == sorted(map(_norm_text, pred_col))


def results_match(gold_rows: list, pred_rows: list) -> bool:
    """True if every important gold column appears (in any order) among the predicted columns.

    Numeric columns are the answer; 0/1 flag columns and labels next to numbers are skipped,
    because the agent may label groups differently (e.g. 'late' instead of 1).
    """
    if len(gold_rows) != len(pred_rows) or not gold_rows:
        return len(gold_rows) == len(pred_rows)
    gold_cols = [list(c) for c in zip(*gold_rows)]
    pred_cols = [list(c) for c in zip(*pred_rows)]

    def is_flag(col):
        return set(col) <= {0, 1}

    numeric = [c for c in gold_cols if all(_is_number(v) for v in c if v is not None) and not is_flag(c)]
    required = numeric or gold_cols
    return all(any(_columns_equal(g, p) for p in pred_cols) for g in required)


def _answer_numbers(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in re.findall(r"-?\d[\d,]*\.?\d*", text)]


def answer_contains(gold_rows: list, answer: str) -> bool:
    """True if every value of a small gold result is mentioned in the answer text."""
    if not gold_rows or len(gold_rows) > 5:
        return False
    numbers = _answer_numbers(answer)
    text = _norm_text(answer)
    for row in gold_rows:
        for v in row:
            if v is None or (isinstance(v, int) and v in (0, 1) and len(row) > 1):
                continue
            if _is_number(v):
                if not any(_num_equal(n, v) or abs(n - v) <= 0.051 + 0.001 * abs(v) for n in numbers):
                    return False
            elif _norm_text(v) not in text:
                return False
    return True


# ---------- running ----------
def load_done() -> dict:
    if not RESULTS.exists():
        return {}
    rows = [json.loads(line) for line in RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: r for r in rows}


def evaluate_question(agent, gold_conn, q: dict) -> dict:
    from agent.graph import run_agent

    gold = gold_conn.execute(q["sql"]).fetchall()
    start = time.time()
    out = run_agent(agent, q["question"])
    pred = out["last_sql"]
    sql_ok = bool(pred) and results_match(gold, [tuple(r) for r in pred["rows"]])
    answer_ok = answer_contains(gold, out["answer"])
    return {
        "id": q["id"], "level": q["level"], "question": q["question"],
        "correct": sql_ok or answer_ok, "sql_match": sql_ok, "answer_match": answer_ok,
        "predicted_sql": pred["sql"] if pred else None, "reference_sql": q["sql"],
        "answer": out["answer"],
        "tool_calls": sum(1 for s in out["steps"] if s["type"] == "tool_call"),
        "seconds": round(time.time() - start, 1),
    }


def write_summary(model: str = "") -> str:
    done = sorted(load_done().values(), key=lambda r: r["id"])
    if not done:
        return "No results yet."
    by_level = defaultdict(list)
    for r in done:
        by_level[r["level"]].append(r["correct"])
    total = sum(r["correct"] for r in done)
    lines = [
        "# Text-to-SQL evaluation",
        "",
        f"**Accuracy: {total}/{len(done)} = {100 * total / len(done):.1f}%**"
        + (f" (model: `{model}`)" if model else ""),
        "",
        "| Level | Correct | Accuracy |",
        "|---|---:|---:|",
    ]
    for level in ("easy", "medium", "hard"):
        if by_level[level]:
            n, c = len(by_level[level]), sum(by_level[level])
            lines.append(f"| {level} | {c}/{n} | {100 * c / n:.0f}% |")
    avg_calls = sum(r["tool_calls"] for r in done) / len(done)
    lines += ["", f"Average tool calls per question: {avg_calls:.1f}", "", "## Failed questions", ""]
    failed = [r for r in done if not r["correct"]]
    if not failed:
        lines.append("None 🎉")
    for r in failed:
        lines += [
            f"**Q{r['id']}. {r['question']}**",
            "",
            f"- Agent's SQL: `{r['predicted_sql'] or 'no successful query'}`",
            f"- Reference SQL: `{r['reference_sql']}`",
            f"- Agent's answer: {r['answer'][:300]}",
            "",
        ]
    lines.append(f"_Updated {datetime.now():%d %b %Y %H:%M}_")
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines[2]


def main():
    from dotenv import load_dotenv

    from agent.database import connect_readonly, ensure_database
    from agent.graph import build_agent, get_llm

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=config.DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, help="run at most N questions")
    parser.add_argument("--delay", type=float, default=3.0, help="seconds to wait between questions")
    parser.add_argument("--fresh", action="store_true", help="delete previous results first")
    parser.add_argument("--summary", action="store_true", help="only rebuild eval/summary.md")
    args = parser.parse_args()

    if args.summary:
        print(write_summary(args.model))
        return
    load_dotenv()
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise SystemExit("Set GROQ_API_KEY in your .env file first.")
    if args.fresh:
        RESULTS.unlink(missing_ok=True)

    db_path = ensure_database(progress=print)
    gold_conn = connect_readonly(db_path)
    agent = build_agent(get_llm(key, args.model), db_path)
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    todo = [q for q in questions if q["id"] not in load_done()][: args.limit]
    print(f"{len(todo)} question(s) to run with {args.model}")

    for i, q in enumerate(todo, 1):
        try:
            result = evaluate_question(agent, gold_conn, q)
        except sqlite3.Error as err:
            raise SystemExit(f"Reference SQL for Q{q['id']} failed: {err}")
        except Exception as err:  # rate limit, network, ...
            print(f"Q{q['id']}: stopped by error: {err}\nRun the same command later to continue.")
            break
        with open(RESULTS, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"[{i}/{len(todo)}] Q{q['id']} {'✅' if result['correct'] else '❌'} {q['question']}")
        if i < len(todo):
            time.sleep(args.delay)

    print("\n" + write_summary(args.model))
    print(f"Details: {SUMMARY.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
