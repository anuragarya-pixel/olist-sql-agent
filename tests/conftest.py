"""Test fixtures: a tiny fake Olist database, so tests run offline in a few seconds."""

import csv
import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.database import CSV_FILES, build_database  # noqa: E402

ROWS = {
    "customers": [
        ["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city", "customer_state"],
        ["c1", "u1", "01000", "sao paulo", "SP"],
        ["c2", "u2", "20000", "rio de janeiro", "RJ"],
        ["c3", "u1", "01000", "sao paulo", "SP"],  # same person as c1 -> repeat customer
        ["c4", "u3", "30000", "belo horizonte", "MG"],
    ],
    "orders": [
        ["order_id", "customer_id", "order_status", "order_purchase_timestamp", "order_approved_at",
         "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date"],
        ["o1", "c1", "delivered", "2018-08-06 10:00:00", "2018-08-06 11:00:00", "2018-08-07 10:00:00", "2018-08-10 10:00:00", "2018-08-15 00:00:00"],
        ["o2", "c2", "delivered", "2018-08-07 09:00:00", "2018-08-07 10:00:00", "2018-08-08 10:00:00", "2018-08-20 10:00:00", "2018-08-15 00:00:00"],
        ["o3", "c3", "delivered", "2018-08-14 12:00:00", "2018-08-14 13:00:00", "2018-08-15 10:00:00", "2018-08-18 10:00:00", "2018-08-25 00:00:00"],
        ["o4", "c4", "canceled", "2018-08-15 15:00:00", "", "", "", "2018-08-30 00:00:00"],
    ],
    "order_items": [
        ["order_id", "order_item_id", "product_id", "seller_id", "shipping_limit_date", "price", "freight_value"],
        ["o1", "1", "p1", "s1", "2018-08-08 00:00:00", "100.00", "10.00"],
        ["o2", "1", "p2", "s2", "2018-08-09 00:00:00", "50.00", "5.00"],
        ["o3", "1", "p1", "s1", "2018-08-16 00:00:00", "100.00", "12.00"],
        ["o3", "2", "p3", "s2", "2018-08-16 00:00:00", "30.00", "3.00"],
        ["o4", "1", "p2", "s2", "2018-08-17 00:00:00", "50.00", "5.00"],
    ],
    "payments": [
        ["order_id", "payment_sequential", "payment_type", "payment_installments", "payment_value"],
        ["o1", "1", "credit_card", "3", "110.00"],
        ["o2", "1", "boleto", "1", "55.00"],
        ["o3", "1", "credit_card", "2", "145.00"],
        ["o4", "1", "voucher", "1", "55.00"],
    ],
    "reviews": [
        ["review_id", "order_id", "review_score", "review_comment_title", "review_comment_message",
         "review_creation_date", "review_answer_timestamp"],
        ["r1", "o1", "5", "", "Produto excelente, recomendo", "2018-08-11 00:00:00", "2018-08-12 00:00:00"],
        ["r2", "o2", "1", "Atraso", "Entrega com muito atraso", "2018-08-21 00:00:00", "2018-08-22 00:00:00"],
        ["r3", "o3", "4", "", "", "2018-08-19 00:00:00", "2018-08-20 00:00:00"],
    ],
    "products": [
        ["product_id", "product_category_name", "product_name_lenght", "product_description_lenght",
         "product_photos_qty", "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"],
        ["p1", "beleza_saude", "40", "300", "1", "500", "20", "10", "10"],
        ["p2", "cama_mesa_banho", "35", "200", "2", "800", "30", "10", "20"],
        ["p3", "pc_gamer", "30", "100", "1", "300", "10", "5", "5"],
    ],
    "sellers": [
        ["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"],
        ["s1", "13000", "campinas", "SP"],
        ["s2", "80000", "curitiba", "PR"],
    ],
    "category_translation": [
        ["product_category_name", "product_category_name_english"],
        ["beleza_saude", "health_beauty"],
        ["cama_mesa_banho", "bed_bath_table"],
    ],
}


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    for table, rows in ROWS.items():
        with open(raw / CSV_FILES[table], "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
    return build_database(raw_dir=raw, db_path=raw.parent / "test.db")


class ScriptedModel(GenericFakeChatModel):
    """Fake LLM that returns pre-written messages (including tool calls) in order."""

    def bind_tools(self, tools, **kwargs):
        return self


@pytest.fixture
def scripted():
    def make(*messages):
        return ScriptedModel(messages=iter(messages))
    return make
