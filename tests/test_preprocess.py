"""Tests for text preprocessing."""

from src.preprocess import clean_text, normalize_amharic


def test_removes_urls_and_mentions():
    raw = "Check https://evil.example/news @channel_name now"
    out = clean_text(raw)
    assert "https" not in out
    assert "@" not in out
    assert "check" in out


def test_strips_ethiopic_punctuation():
    raw = "ይህ ፈተና ነው። እንዲሁም፣ ቃላት"
    out = clean_text(raw)
    assert "።" not in out
    assert "፣" not in out
    assert "ይህ" in out


def test_amharic_normalization():
    assert normalize_amharic("ሐበሻ") == normalize_amharic("ሀበሻ")


def test_empty_input():
    assert clean_text("") == ""
    assert clean_text("   ") == ""