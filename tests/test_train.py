"""Tests for de-duplication, split modes, and cross-validation in training."""

import pandas as pd
import pytest

from src.train import _preprocess_df, cross_validate_models, split_data


def _df(n_per_channel: int = 6, channels=("a_news", "b_news", "c_news", "d_news", "e_news")):
    rows = []
    day = 0
    for ch in channels:
        for i in range(n_per_channel):
            label = "fake" if i % 2 else "real"
            word = "shocking leak" if label == "fake" else "ministry statement"
            rows.append(
                {
                    "text": f"{word} number {ch} {i}",
                    "label": label,
                    "channel": ch,
                    "date": f"2026-01-{day % 28 + 1:02d}",
                }
            )
            day += 1
    return pd.DataFrame(rows)


def test_preprocess_drops_exact_duplicates():
    df = pd.DataFrame(
        {
            "text": ["Same post here", "same post here!!", "Other post", "Third post"],
            "label": ["fake", "fake", "real", "real"],
        }
    )
    out = _preprocess_df(df)
    assert len(out) == 3
    assert out["text"].is_unique


def test_preprocess_drops_conflicting_labels():
    df = pd.DataFrame(
        {
            "text": ["Disputed claim", "Disputed claim", "Fake one", "Real one"],
            "label": ["fake", "real", "fake", "real"],
        }
    )
    out = _preprocess_df(df)
    assert "disputed claim" not in set(out["text"])
    assert len(out) == 2


def test_preprocess_keeps_channel_and_date():
    out = _preprocess_df(_df())
    assert {"channel", "date"} <= set(out.columns)


def test_random_split_has_no_text_overlap():
    df = _preprocess_df(_df())
    train_df, test_df = split_data(df, "random")
    assert not set(train_df["text"]) & set(test_df["text"])


def test_channel_split_keeps_channels_disjoint():
    df = _preprocess_df(_df())
    train_df, test_df = split_data(df, "channel")
    assert not set(train_df["channel"]) & set(test_df["channel"])
    assert len(test_df) > 0


def test_date_split_tests_on_newest_posts():
    df = _preprocess_df(_df())
    train_df, test_df = split_data(df, "date")
    assert pd.to_datetime(train_df["date"]).max() <= pd.to_datetime(test_df["date"]).min()


def test_channel_split_requires_channel_column():
    df = _preprocess_df(_df()[["text", "label"]])
    with pytest.raises(ValueError, match="channel"):
        split_data(df, "channel")


def test_cross_validation_includes_baseline():
    df = _preprocess_df(_df())
    rows = cross_validate_models(df, "random", folds=3)
    names = {r["model"] for r in rows}
    assert "baseline_majority" in names
    assert "logistic_regression" in names
    for r in rows:
        assert 0.0 <= r["f1_mean"] <= 1.0
        assert r["f1_std"] >= 0.0
