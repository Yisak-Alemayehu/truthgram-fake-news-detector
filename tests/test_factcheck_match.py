"""Tests for matching posts against fact-checked claims."""

import pandas as pd
import pytest

from src import factcheck_match as fm
from src.predict import analyze_text, format_prediction_with_reasoning
from src.stopwords import is_uninformative


@pytest.fixture
def factcheck_csv(tmp_path, monkeypatch):
    path = tmp_path / "haqcheck_20260101.csv"
    pd.DataFrame(
        {
            "text": [
                "Congratulations! 20th anniversary of Coca-Cola! Claim your free gift now",
                "የኢትዮጵያ ንግድ ባንክ ለደንበኞቹ የገና ስጦታ 75 ሺህ ብር እየሰጠ ነው",
                "The ministry confirmed the new national exam schedule for grade twelve",
            ],
            "rating": ["Scam", "False", "True"],
            "source_url": ["https://haqcheck.org/a/", "https://haqcheck.org/b/", "https://haqcheck.org/c/"],
            "note": ["HaqCheck: Is Coca-Cola giving away prizes?", "HaqCheck: ባንኩ ስጦታ እየሰጠ ነው?", "HaqCheck: Exam schedule"],
            "date": ["2021-06-07", "2024-12-30", "2025-01-01"],
        }
    ).to_csv(path, index=False)
    monkeypatch.setenv("FACTCHECK_PATH", str(path))
    return path


def test_no_factcheck_file_means_no_index():
    assert fm.get_index() is None
    assert fm.find_factcheck("anything at all that is long enough to search") is None


def test_strong_match_english(factcheck_csv):
    m = fm.find_factcheck("BREAKING Congratulations! 20th anniversary of Coca-Cola! Claim your free gift now!!")
    assert m is not None and m.strong
    assert m.rating == "Scam" and m.verdict_label == "fake"
    assert m.url == "https://haqcheck.org/a/"


def test_strong_match_amharic(factcheck_csv):
    m = fm.find_factcheck("ሰበር፦ የኢትዮጵያ ንግድ ባንክ ለደንበኞቹ የገና ስጦታ 75 ሺህ ብር እየሰጠ ነው። ሊንኩን ይጫኑ")
    assert m is not None and m.strong and m.verdict_label == "fake"


def test_unrelated_post_does_not_match(factcheck_csv):
    assert fm.find_factcheck("Heavy rain is expected in Bahir Dar this weekend according to forecasters") is None


def test_short_text_is_not_searched(factcheck_csv):
    assert fm.find_factcheck("Coca-Cola") is None


def test_true_rating_maps_to_real(factcheck_csv):
    m = fm.find_factcheck("The ministry confirmed the new national exam schedule for grade twelve students")
    assert m is not None and m.verdict_label == "real"


def test_analyze_text_strong_match_decides_verdict(factcheck_csv, monkeypatch):
    from src.explain import PredictionExplanation

    monkeypatch.setattr(
        "src.predict._analyze_with_model",
        lambda text, path: PredictionExplanation("real", 0.7, (), ("gift",), "s", True),
    )
    result = analyze_text("Congratulations! 20th anniversary of Coca-Cola! Claim your free gift now")
    assert result.label == "fake"
    assert result.model_label == "real" and result.model_confidence == 0.7
    out = format_prediction_with_reasoning(result)
    assert "Matches a claim HaqCheck rated SCAM" in out
    assert "https://haqcheck.org/a/" in out
    assert "Word-pattern model (weaker signal)" in out


def test_analyze_text_related_match_does_not_change_verdict(factcheck_csv, monkeypatch):
    from src.explain import PredictionExplanation

    monkeypatch.setattr(
        "src.predict._analyze_with_model",
        lambda text, path: PredictionExplanation("real", 0.6, (), (), "s", True),
    )
    weak = fm.FactCheckMatch("c", "t", "Scam", "https://haqcheck.org/a/", "2021-06-07", 0.4, strong=False)
    monkeypatch.setattr("src.predict.find_factcheck", lambda text: weak)
    result = analyze_text("Some post loosely about prizes and anniversaries in Ethiopia today")
    assert result.label == "real"
    out = format_prediction_with_reasoning(result)
    assert "Related fact-check you may want to read" in out
    assert "did not change the verdict" in out


def test_no_match_says_word_patterns_only(factcheck_csv, monkeypatch):
    from src.explain import PredictionExplanation

    monkeypatch.setattr(
        "src.predict._analyze_with_model",
        lambda text, path: PredictionExplanation("real", 0.6, (), (), "s", True),
    )
    out = format_prediction_with_reasoning(
        analyze_text("Heavy rain is expected in Bahir Dar this weekend according to forecasters")
    )
    assert "No matching fact-check found among 3 HaqCheck claims" in out


@pytest.mark.parametrize(
    "term,expected",
    [("ላይ", True), ("the", True), ("of the", True), ("2024", True), ("ሁለንተናዊ", False), ("safaricom", False)],
)
def test_stopwords(term, expected):
    assert is_uninformative(term) is expected
