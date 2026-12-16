from pathlib import Path

from streamlit.testing.v1 import AppTest

from agent import config

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_starts(db_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", db_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "🛒 Olist AI Data Analyst"
    assert len(at.tabs) == 2


def test_chat_without_key_asks_for_it(db_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", db_path)
    monkeypatch.setenv("GROQ_API_KEY", "")

    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets["GROQ_API_KEY"] = ""
    at.run()

    at.chat_input[0].set_value("How many orders?").run()

    assert not at.exception
    assert any("Groq API key" in m.value for m in at.markdown)


def test_weekly_report_tab(db_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", db_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=60).run()
    [b for b in at.button if b.label == "Generate report"][0].click().run()
    assert not at.exception
    assert any("Weekly Sales & Retention Report" in m.value for m in at.markdown)
