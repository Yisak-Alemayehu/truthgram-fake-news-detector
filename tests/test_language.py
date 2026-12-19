"""Tests for language tagging and the language-only baseline."""

import pandas as pd
import pytest

from src.language import LanguageBaseline, detect_language
from src.train import _preprocess_df, per_language_metrics


@pytest.mark.parametrize(
    "text,expected",
    [
        ("የኢትዮጵያ መንግሥት ዛሬ አዲስ መመሪያ አወጣ።", "am"),
        ("The ministry announced a new policy for the coming year.", "en"),
        ("Mootummaan naannoo Oromiyaa kan baay'ee barbaachisaa ta'e labsii haaraa baaseera.", "om"),
        ("Breaking: ጠቅላይ ሚኒስትሩ ዛሬ ንግግር አደረጉ at the parliament today in Addis", "mixed"),
        ("👍🔥", "other"),
        ("", "other"),
    ],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected


def test_language_baseline_predicts_majority_per_language():
    X = ["english news one here", "english news two here", "english fake three here",
         "የአማርኛ ዜና አንድ ነው", "የአማርኛ ዜና ሁለት ነው"]
    y = ["fake", "fake", "real", "real", "real"]
    model = LanguageBaseline().fit(X, y)
    assert model.predict(["another english sentence here", "ሌላ የአማርኛ ዜና ነው"]) == ["fake", "real"]


def test_preprocess_adds_language_and_keeps_tigrinya_hint():
    df = pd.DataFrame(
        {
            "text": ["The ministry announced a new policy today.", "ናይ ትግራይ ዜና ሎሚ ተዘርጊሑ ኣሎ።"],
            "label": ["real", "fake"],
            "language": ["", "ti"],
        }
    )
    out = _preprocess_df(df)
    assert list(out["language"]) == ["en", "ti"]


def test_per_language_metrics():
    res = per_language_metrics(["fake", "real", "fake", "real"], ["fake", "real", "real", "real"], ["en", "en", "am", "am"])
    assert res["en"]["accuracy"] == 1.0
    assert res["am"]["accuracy"] == 0.5
    assert res["am"]["n_fake"] == 1
