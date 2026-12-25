"""Tests for the Streamlit web app, using Streamlit's built-in test runner.  Run:  pytest -v"""
import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("FAKENEWS_ARTIFACTS", str(ROOT / "artifacts"))
APP = str(ROOT / "app.py")


def run_with(text):
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.text_area[0].input(text)
    at.button[0].click().run()
    return at


def test_app_loads_with_best_model_selected():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert at.selectbox[0].value == "bilstm"


def test_app_predicts_and_shows_all_models():
    at = run_with("The government said on Tuesday that the budget would be presented to "
                  "parliament next month, officials told reporters after the cabinet meeting.")
    assert not at.exception
    verdicts = [m.value for m in at.success] + [m.value for m in at.error]
    assert any("prediction" in v for v in verdicts)
    assert len(at.table) == 1  # comparison table of the three models


def test_app_warns_on_short_input():
    at = run_with("hello world")
    assert not at.exception
    assert len(at.warning) == 1
