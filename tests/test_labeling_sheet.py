"""Tests for building the labeling sheet from raw scraped CSVs."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import create_labeling_sheet as cls  # noqa: E402


def _write_raw(raw_dir: Path) -> None:
    raw_dir.mkdir()
    pd.DataFrame(
        {
            "text": ["Tikvah post one", "Tikvah post one", "Tikvah post two"],
            "date": ["2026-12-01", "2026-12-01", "2026-12-02"],
            "channel": ["tikvahethiopia"] * 3,
            "views": [1, 1, 2],
            "message_id": [10, 10, 11],
            "label": ["real"] * 3,
        }
    ).to_csv(raw_dir / "tikvah.csv", index=False)
    pd.DataFrame(
        {
            "text": ["Other channel claim"],
            "date": ["2026-12-03"],
            "channel": ["othernews"],
            "views": [5],
            "message_id": [99],
        }
    ).to_csv(raw_dir / "other.csv", index=False)


def test_sheet_columns_and_suggestions(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUSTED_CHANNELS", "tikvahethiopia")
    raw = tmp_path / "raw"
    _write_raw(raw)
    out = tmp_path / "sheet.csv"
    cls.main(["-o", str(out), "--raw-dir", str(raw)])

    sheet = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert list(sheet.columns) == cls.OUTPUT_COLS + ["language"]
    assert set(sheet["language"]) <= {"en", "other"}
    assert len(sheet) == 3  # duplicate dropped
    tik = sheet[sheet["channel"] == "tikvahethiopia"]
    assert set(tik["suggested_label"]) == {"real"}
    assert set(tik["label"]) == {""}  # suggestion only, not a training label
    other = sheet[sheet["channel"] == "othernews"].iloc[0]
    assert other["post_url"] == "https://t.me/othernews/99"
    assert other["suggested_label"] == ""


def test_rerun_keeps_manual_labels(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUSTED_CHANNELS", "tikvahethiopia")
    raw = tmp_path / "raw"
    _write_raw(raw)
    out = tmp_path / "sheet.csv"
    cls.main(["-o", str(out), "--raw-dir", str(raw)])

    sheet = pd.read_csv(out, dtype=str, keep_default_na=False)
    idx = sheet.index[sheet["text"] == "Other channel claim"][0]
    sheet.loc[idx, ["label", "rating", "source_url"]] = ["fake", "False", "https://example.org/fc"]
    sheet.to_csv(out, index=False)

    pd.DataFrame(
        {"text": ["Brand new post"], "date": ["2026-12-04"], "channel": ["othernews"],
         "views": [1], "message_id": [100]}
    ).to_csv(raw / "other_new.csv", index=False)
    cls.main(["-o", str(out), "--raw-dir", str(raw)])

    again = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert len(again) == 4
    row = again[again["text"] == "Other channel claim"].iloc[0]
    assert (row["label"], row["rating"], row["source_url"]) == (
        "fake", "False", "https://example.org/fc"
    )
    assert again.iloc[-1]["text"] == "Brand new post"


def test_rerun_keeps_extra_columns(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUSTED_CHANNELS", "tikvahethiopia")
    raw = tmp_path / "raw"
    _write_raw(raw)
    out = tmp_path / "sheet.csv"
    cls.main(["-o", str(out), "--raw-dir", str(raw)])
    sheet = pd.read_csv(out, dtype=str, keep_default_na=False)
    sheet["ai_reason"] = "checked"
    sheet.to_csv(out, index=False)
    cls.main(["-o", str(out), "--raw-dir", str(raw)])
    again = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert set(again["ai_reason"]) == {"checked"}


def test_collector_columns_are_carried_over(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUSTED_CHANNELS", "tikvahethiopia")
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame(
        {
            "text": ["A false claim quoted from a post"],
            "date": ["2025-01-01"],
            "channel": ["haqcheck"],
            "label": ["fake"],
            "rating": ["False"],
            "source_url": ["https://haqcheck.org/x/"],
            "note": ["HaqCheck: title"],
            "language": ["en"],
            "text_source": ["quote"],
            "rating_evidence": ["HaqCheck rated the claim False."],
        }
    ).to_csv(raw / "haqcheck.csv", index=False)
    out = tmp_path / "sheet.csv"
    cls.main(["-o", str(out), "--raw-dir", str(raw)])
    row = pd.read_csv(out, dtype=str, keep_default_na=False).iloc[0]
    assert row["suggested_label"] == "fake"
    assert row["label"] == ""
    assert (row["rating"], row["source_url"], row["text_source"]) == (
        "False", "https://haqcheck.org/x/", "quote"
    )
