#!/usr/bin/env python3
"""
Build a labeling CSV from raw scraped posts.

Input: data/raw/*.csv (text column required; channel/label optional)
Output: data/labeled/labeling_sheet.csv with columns text, label

Rows from TRUSTED_CHANNELS (or a prefilled `label` column in the raw CSV)
are auto-labeled `real`. Other rows leave `label` empty for manual review.

Label values when editing: real | fake
See README for fact-checking guidance (HaqCheck, Ethiopia Check).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.trusted_sources import is_trusted_channel  # noqa: E402

RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "labeled"


def _resolve_label(row: pd.Series) -> str:
    existing = row.get("label")
    if isinstance(existing, str) and existing.strip().lower() in {"real", "fake"}:
        return existing.strip().lower()
    channel = row.get("channel")
    if isinstance(channel, str) and is_trusted_channel(channel):
        return "real"
    return ""


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Create labeling sheet from raw CSVs")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=OUT_DIR / "labeling_sheet.csv",
        help="Output path for labeling sheet",
    )
    args = parser.parse_args()

    frames = []
    for path in sorted(RAW_DIR.glob("*.csv")):
        if path.name.startswith("."):
            continue
        df = pd.read_csv(path)
        if "text" not in df.columns:
            continue
        cols = ["text"]
        if "channel" in df.columns:
            cols.append("channel")
        if "label" in df.columns:
            cols.append("label")
        frames.append(df[cols].drop_duplicates(subset=["text"]))

    if not frames:
        raise SystemExit(f"No CSV files with 'text' column found in {RAW_DIR}")

    combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["text"])
    combined["label"] = combined.apply(_resolve_label, axis=1)
    out = combined[["text", "label"]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    auto_real = int((out["label"] == "real").sum())
    print(f"Wrote {len(out)} rows to {args.output}")
    if auto_real:
        print(f"Prefilled label=real for {auto_real} trusted-channel row(s)")
    print("Fill remaining empty label cells with: real or fake")


if __name__ == "__main__":
    main()