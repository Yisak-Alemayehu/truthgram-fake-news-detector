#!/usr/bin/env python3
"""
Build a labeling CSV from raw scraped posts.

Input: data/raw/*.csv (text column required)
Output: data/labeled/labeling_sheet.csv with columns text, label (empty)

Label values when editing: real | fake
See README for fact-checking guidance (HaqCheck, Ethiopia Check).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "labeled"


def main() -> None:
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
        frames.append(df[["text"]].drop_duplicates())

    if not frames:
        raise SystemExit(f"No CSV files with 'text' column found in {RAW_DIR}")

    combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["text"])
    combined["label"] = ""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.output, index=False)
    print(f"Wrote {len(combined)} rows to {args.output}")
    print("Fill label column with: real or fake")


if __name__ == "__main__":
    main()