"""Tests for the REST API and the trained models.  Run:  pytest -v"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FAKENEWS_ARTIFACTS", str(ROOT / "artifacts"))

from fastapi.testclient import TestClient  # noqa: E402

from api import app  # noqa: E402
from fakenews_core import clean_text  # noqa: E402

client = TestClient(app)

REAL_TEXT = ("The Federal Reserve kept interest rates unchanged on Wednesday, saying the labour "
             "market remained strong while inflation had moved closer to its 2 percent target, "
             "according to a statement released after the two-day policy meeting.")
FAKE_TEXT = ("BREAKING: You won't BELIEVE what this senator was caught doing!!! The mainstream "
             "media is HIDING the truth from you and this video proves everything. Share before "
             "it gets deleted!")


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "models_loaded": 3}


def test_models_lists_all_three_with_metrics():
    r = client.get("/models").json()
    assert set(r) == {"cnn", "lstm", "bilstm"}
    for info in r.values():
        assert 0.9 < info["test_metrics"]["f1"] <= 1.0


def test_predict_default_model_returns_valid_output():
    r = client.post("/predict", json={"text": REAL_TEXT})
    assert r.status_code == 200
    pred = r.json()["predictions"]
    assert len(pred) == 1 and pred[0]["model"] == "BiLSTM"
    assert pred[0]["prediction"] in {"REAL", "FAKE"}
    assert 0.0 <= pred[0]["probability_fake"] <= 1.0
    assert 0.5 <= pred[0]["confidence"] <= 1.0


def test_predict_all_models():
    r = client.post("/predict", json={"text": REAL_TEXT, "model": "all"})
    assert r.status_code == 200
    assert [p["model"] for p in r.json()["predictions"]] == ["CNN", "LSTM", "BiLSTM"]


def test_neutral_wire_text_is_real():
    pred = client.post("/predict", json={"text": REAL_TEXT}).json()["predictions"][0]
    assert pred["prediction"] == "REAL"


def test_sensational_text_is_fake():
    pred = client.post("/predict", json={"text": FAKE_TEXT}).json()["predictions"][0]
    assert pred["prediction"] == "FAKE"


def test_prediction_is_deterministic():
    a = client.post("/predict", json={"text": FAKE_TEXT}).json()
    b = client.post("/predict", json={"text": FAKE_TEXT}).json()
    assert a == b


def test_short_text_rejected():
    r = client.post("/predict", json={"text": "too short"})
    assert r.status_code == 422


def test_unknown_model_rejected():
    r = client.post("/predict", json={"text": REAL_TEXT, "model": "gpt"})
    assert r.status_code == 422


def test_reuters_dateline_is_removed():
    # The source give-away must not reach the model
    assert "reuters" not in clean_text("WASHINGTON (Reuters) - The Senate voted on Tuesday.")
