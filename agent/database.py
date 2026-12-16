"""Download the Olist CSVs and load them into a local SQLite database.

Run once from the command line (the app also does this automatically):
    python -m agent.database
"""

import sqlite3
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from agent import config

# table name in our database -> CSV file name in the dataset
CSV_FILES = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

INDEXES = [
    "CREATE INDEX idx_orders_customer ON orders(customer_id)",
    "CREATE INDEX idx_orders_purchase ON orders(order_purchase_timestamp)",
    "CREATE INDEX idx_customers_unique ON customers(customer_unique_id)",
    "CREATE INDEX idx_items_order ON order_items(order_id)",
    "CREATE INDEX idx_items_product ON order_items(product_id)",
    "CREATE INDEX idx_items_seller ON order_items(seller_id)",
    "CREATE INDEX idx_payments_order ON payments(order_id)",
    "CREATE INDEX idx_reviews_order ON reviews(order_id)",
]

Progress = Optional[Callable[[str], None]]


def download_csvs(raw_dir: Path = config.RAW_DIR, progress: Progress = None) -> None:
    """Download any CSV that is not already in `raw_dir`."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in CSV_FILES.values():
        target = raw_dir / name
        if target.exists():
            continue
        if progress:
            progress(f"Downloading {name}...")
        tmp = target.with_suffix(".part")
        urllib.request.urlretrieve(config.DATA_URL + name, tmp)
        tmp.rename(target)


def _read(raw_dir: Path, table: str) -> pd.DataFrame:
    # utf-8-sig removes the invisible byte-order mark at the start of one of the files
    return pd.read_csv(raw_dir / CSV_FILES[table], dtype=str, encoding="utf-8-sig")


def build_database(
    raw_dir: Path = config.RAW_DIR, db_path: Path = config.DB_PATH, progress: Progress = None
) -> Path:
    """Load the CSVs into SQLite with clean table names, types and indexes."""
    tables = {t: _read(raw_dir, t) for t in CSV_FILES}

    # numbers stored as text in the CSV -> real numbers
    numeric = {
        "order_items": ["order_item_id", "price", "freight_value"],
        "payments": ["payment_sequential", "payment_installments", "payment_value"],
        "reviews": ["review_score"],
        "products": [
            "product_name_lenght", "product_description_lenght", "product_photos_qty",
            "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm",
        ],
    }
    for table, cols in numeric.items():
        for col in cols:
            tables[table][col] = pd.to_numeric(tables[table][col])

    # fix the dataset's spelling ("lenght") and add English category names to products
    products = tables["products"].rename(
        columns={"product_name_lenght": "product_name_length",
                 "product_description_lenght": "product_description_length"}
    )
    tables["products"] = products.merge(
        tables["category_translation"], on="product_category_name", how="left"
    ).rename(columns={"product_category_name_english": "category"})
    # two categories have no English translation in the dataset: keep the Portuguese name
    missing = tables["products"]["category"].isna()
    tables["products"].loc[missing, "category"] = tables["products"].loc[missing, "product_category_name"]
    del tables["category_translation"]

    # build into a temporary file first, so a failed build never leaves a broken database
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix(".building")
    tmp_path.unlink(missing_ok=True)
    with sqlite3.connect(tmp_path) as conn:
        for table, df in tables.items():
            if progress:
                progress(f"Loading {table} ({len(df):,} rows)...")
            df.to_sql(table, conn, index=False)
        for statement in INDEXES:
            conn.execute(statement)

        # full-text index over review text (reviews are written in Portuguese)
        conn.execute(
            "CREATE VIRTUAL TABLE reviews_fts USING fts5("
            "review_id UNINDEXED, review_comment_title, review_comment_message, "
            "tokenize='unicode61 remove_diacritics 2')"
        )
        conn.execute(
            "INSERT INTO reviews_fts SELECT review_id, review_comment_title, review_comment_message "
            "FROM reviews WHERE review_comment_message IS NOT NULL OR review_comment_title IS NOT NULL"
        )
    conn.close()
    tmp_path.replace(db_path)
    return db_path


def ensure_database(db_path: Path = config.DB_PATH, progress: Progress = None) -> Path:
    """Return the database path, downloading and building it the first time."""
    if not db_path.exists():
        download_csvs(progress=progress)
        build_database(db_path=db_path, progress=progress)
    return db_path


def connect_readonly(db_path: Path = config.DB_PATH) -> sqlite3.Connection:
    """Open the database so that it physically cannot be changed."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    conn.execute("PRAGMA query_only = ON")
    return conn


if __name__ == "__main__":
    path = ensure_database(progress=print)
    with connect_readonly(path) as c:
        for (name,) in c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'reviews_fts%'"):
            print(f"{name:12} {c.execute(f'SELECT COUNT(*) FROM {name}').fetchone()[0]:>8,} rows")
