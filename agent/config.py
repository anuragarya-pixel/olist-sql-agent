"""Project settings."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DB_PATH = Path(os.getenv("OLIST_DB_PATH", DATA_DIR / "olist.db"))  # env var used by tests
REPORTS_DIR = ROOT / "reports"

# Brazilian E-Commerce Public Dataset by Olist (Kaggle, CC BY-NC-SA 4.0).
# Downloaded from a public GitHub copy, pinned to one commit so the data never changes.
DATA_URL = (
    "https://raw.githubusercontent.com/mara/mara-olist-ecommerce-data/"
    "663660edff1b4cd711a172027081915771628b9f/data/olist-ecommerce/"
)

# LLMs served by Groq (https://console.groq.com/docs/models). All support tool calling.
GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]
DEFAULT_MODEL = GROQ_MODELS[0]

# Guardrails
MAX_ROWS_TO_LLM = 30  # rows of a query result shown to the LLM
MAX_ROWS_FETCHED = 1000  # hard cap on rows any query can return
QUERY_TIMEOUT_SECONDS = 10
MAX_AGENT_STEPS = 8  # max tool calls per question
