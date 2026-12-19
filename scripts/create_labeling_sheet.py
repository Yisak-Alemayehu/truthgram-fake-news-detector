#!/usr/bin/env python3
"""
Build a labeling CSV from raw scraped posts.

Input:  data/raw/*.csv (text column required; channel/date/message_id/label optional)
Output: data/labeled/labeling_sheet.csv with columns

    text, channel, date, post_url, suggested_label, label, rating, source_url, note

- ``suggested_label``: ``real`` for TRUSTED_CHANNELS rows (or a label already in
  the raw CSV). It is a hint only; training reads ``label``, which you fill in.
- ``label``: ``real`` | ``fake`` | blank (blank rows are ignored by training).
- ``rating``: HaqCheck-style rating (False, Altered, Scam, True, Misleading,
  Partly False, Satire) when a fact-check exists.
- ``source_url``: link to the evidence (fact-check article, official statement).

Re-running is safe: if the output file exists, everything you already filled in
(label, rating, source_url, note) is carried over by post text, and rows already
in the sheet keep their order. New posts are appended.

See README "Labeling guide" for the rating -> label rules.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.language import detect_language  # noqa: E402
from src.trusted_sources import is_trusted_channel  # noqa: E402

RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "labeled"

META_COLS = ["channel", "date", "post_url"]
MANUAL_COLS = ["label", "rating", "source_url", "note"]
OUTPUT_COLS = ["text", *META_COLS, "suggested_label", *MANUAL_COLS]
# Extra columns some collectors add; kept after OUTPUT_COLS when present.
RAW_PASSTHROUGH_COLS = ["language", "text_source", "rating_evidence"]


def _suggest_label(row: pd.Series) -> str:
    existing = row.get("raw_label")
    if isinstance(existing, str) and existing.strip().lower() in {"real", "fake"}:
        return existing.strip().lower()
    channel = row.get("channel")
    if isinstance(channel, str) and is_trusted_channel(channel):
        return "real"
    return ""


def _post_url(row: pd.Series) -> str:
    channel, msg_id = row.get("channel"), row.get("message_id")
    if isinstance(channel, str) and channel and pd.notna(msg_id):
        return f"https://t.me/{channel}/{int(msg_id)}"
    return ""


def load_raw(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    frames = []
    for path in sorted(raw_dir.glob("*.csv")):
        if path.name.startswith("."):
            continue
        df = pd.read_csv(path, dtype={"label": "string"})
        if "text" not in df.columns:
            continue
        df = df.rename(columns={"label": "raw_label"})
        frames.append(df)
    if not frames:
        raise SystemExit(f"No CSV files with 'text' column found in {raw_dir}")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["text"])
    combined["text"] = combined["text"].astype(str)
    combined = combined[combined["text"].str.strip().str.len() > 0]
    combined = combined.drop_duplicates(subset=["text"]).reset_index(drop=True)

    for col in ("channel", "date", "message_id", "raw_label"):
        if col not in combined.columns:
            combined[col] = pd.NA
    combined["post_url"] = combined.apply(_post_url, axis=1)
    combined["suggested_label"] = combined.apply(_suggest_label, axis=1)
    # `label` is always yours to fill. rating/source_url/note may be prefilled by
    # a collector (e.g. scripts/collect_haqcheck.py) and are carried over.
    combined["label"] = ""
    for col in MANUAL_COLS[1:]:
        combined[col] = combined[col].fillna("").astype(str) if col in combined.columns else ""
    # Tag every post's language (a collector's value, e.g. "ti", wins).
    detected = combined["text"].map(detect_language)
    if "language" in combined.columns:
        given = combined["language"].fillna("").astype(str).str.strip()
        combined["language"] = given.where(given != "", detected)
    else:
        combined["language"] = detected
    passthrough = [c for c in RAW_PASSTHROUGH_COLS if c in combined.columns]
    for col in passthrough:
        combined[col] = combined[col].fillna("").astype(str)
    return combined[OUTPUT_COLS + passthrough]


def merge_existing(new: pd.DataFrame, existing_path: Path) -> tuple[pd.DataFrame, int]:
    """Keep manual work from an existing sheet; return (sheet, n_rows_carried_over)."""
    if not existing_path.exists():
        return new, 0
    old = pd.read_csv(existing_path, dtype=str, keep_default_na=False)
    if "text" not in old.columns:
        return new, 0
    for col in OUTPUT_COLS:
        if col not in old.columns:
            old[col] = ""
    # Keep any extra columns added later (e.g. AI suggestion columns) after ours.
    extra = [c for c in old.columns if c not in OUTPUT_COLS]
    old = old.drop_duplicates(subset=["text"])[OUTPUT_COLS + extra]
    fresh = new[~new["text"].isin(set(old["text"]))]
    merged = pd.concat([old, fresh], ignore_index=True).fillna("")
    # Fill in language for rows from sheets made before it was tagged.
    missing = merged["language"].astype(str).str.strip() == "" if "language" in merged else None
    if missing is not None and missing.any():
        merged.loc[missing, "language"] = merged.loc[missing, "text"].map(detect_language)
    return merged, len(old)


def main(argv: list[str] | None = None) -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Create labeling sheet from raw CSVs")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=OUT_DIR / "labeling_sheet.csv",
        help="Output path for labeling sheet",
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=RAW_DIR, help="Folder of scraped CSVs"
    )
    args = parser.parse_args(argv)

    new = load_raw(args.raw_dir)
    sheet, kept = merge_existing(new, args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(args.output, index=False, encoding="utf-8-sig")

    labelled = int(sheet["label"].astype(str).str.strip().isin(["real", "fake"]).sum())
    suggested = int(sheet["suggested_label"].isin(["real", "fake"]).sum())
    print(f"Wrote {len(sheet)} rows to {args.output}")
    if kept:
        print(f"Kept {kept} existing row(s) and their labels; added {len(sheet) - kept} new")
    print(f"Labelled so far: {labelled}")
    if suggested:
        print(f"{suggested} row(s) have a suggested_label: review them and copy into 'label'")
    print("Fill 'label' with real or fake (blank = skip). See README 'Labeling guide'.")


if __name__ == "__main__":
    main()
