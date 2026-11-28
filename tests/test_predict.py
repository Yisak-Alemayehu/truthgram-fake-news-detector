"""Tests for prediction CLI helpers (requires trained model)."""

from pathlib import Path

import joblib
import pytest

from src.predict import load_model, predict_text
from src.train import train

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "truthgram_model.joblib"


@pytest.fixture(scope="module", autouse=True)
def ensure_model():
    if not MODEL.exists():
        train()


def test_load_model():
    meta = load_model()
    assert "pipeline" in meta
    assert meta["best_model_name"]


def test_predict_fake_pattern():
    text = "BREAKING!!! Share before deleted!!! secret sources 100% PROVEN conspiracy"
    label, conf = predict_text(text)
    assert label in ("fake", "real")
    assert 0.0 <= conf <= 1.0


def test_predict_real_pattern():
    text = (
        "According to officials, the ministry published an update citing "
        "verified statistics from last quarter."
    )
    label, conf = predict_text(text)
    assert label in ("fake", "real")
    assert 0.0 <= conf <= 1.0