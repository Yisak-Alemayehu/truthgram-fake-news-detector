#!/usr/bin/env python3
"""
Generate synthetic sample_dataset.csv for TruthGram demos.

NOT real verified news — illustrative patterns only for classroom pipeline runs.
"""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "sample_dataset.csv"

random.seed(42)

FAKE_EN_TEMPLATES = [
    "BREAKING!!! {topic} — government hiding the truth!!! Share before deleted!!!",
    "URGENT: {topic} confirmed by secret sources. Doctors don't want you to know.",
    "Exclusive leaked: {topic}. This will SHOCK you. Forward to 10 groups now!!!",
    "They don't want you to see this video about {topic}. Mainstream media silent.",
    "100% PROVEN: {topic} is a global conspiracy. Wake up!!!",
    "Miracle cure for {topic} — pharma industry furious. Click link in bio!!!",
    "SHOCKING footage of {topic} — officials deny but we have proof!!!",
    "Share fast!!! {topic} happening tomorrow in Addis. No official statement yet!!!",
]

REAL_EN_TEMPLATES = [
    "According to officials, {topic} was discussed at a scheduled press briefing today.",
    "Reports from Reuters indicate that {topic} remains under review by regional authorities.",
    "The ministry published an update on {topic}, citing verified statistics from last quarter.",
    "Local journalists covered {topic} following a public statement from the city administration.",
    "Analysts note that {topic} should be understood in the context of ongoing policy reforms.",
    "Community leaders met to address {topic}; details are available on the institution website.",
    "Weather and transport services issued a routine advisory related to {topic} this morning.",
    "University researchers presented peer-reviewed findings on {topic} at an academic forum.",
]

FAKE_AM_TEMPLATES = [
    "አስቸኳይ!!! {topic} በሚስጥር ምንጭ ተጠቁሟል!!! በፍጥነት ስርጭት ያድርጉ!!!",
    "ይህን አያዩት — ሚዲያው ስለ {topic} ዝም ብሏል!!! አንድ አስራ ቡድን ያጋሩ!!!",
    "ቪዲዮውን ከመጥፋቱ በፈን ተመልከቱ {topic} እውነት ነው ብለው ይካዱዋል!!!",
    "ምርመራ አልባ የ{topic} ዜና — ይህ ብቸኛ ምንጭ ነው!!!",
    "ፋርማሲው የሚደበቅው የ{topic} መድሃኒት!!! ይጋሩ!!!",
]

REAL_AM_TEMPLATES = [
    "በይፋዊው የሚኒስትሪ መግለጫ መሠረት {topic} በዚህ ሳምንት ውስጥ ይከፈታል ተብሏል።",
    "የከተማ አስተዳደሩ ስለ {topic} ለነዋሪዎች የተለየ መረጃ አውጥቷል።",
    "ዓለም አቀፍ የዜና ድርጅቶች ስለ {topic} በሁለቱም ወገኖች ያሉ መረጃዎችን ሪፖርት አድርገዋል።",
    "ዩኒቨርሲቲ ተምራሮች ስለ {topic} በአካዳሚክ ስብሰባ ላይ የተገመገሙ እንቅስቃሴዎችን አቅርበዋል።",
    "በየአመቱ የሚደረግ ሪፖርት {topic} አማራጭ ልዩ ሁኔታዎችን ይዘረዝራል።",
]

TOPICS_EN = [
    "inflation",
    "election timeline",
    "river basin agreement",
    "public health campaign",
    "currency policy",
    "regional trade",
    "infrastructure project",
    "agricultural season",
]

TOPICS_AM = [
    "የዋጋ ጭማሪ",
    "የምርጫ መርሃ ግብር",
    "የወንዝ ስምምነት",
    "የጤና አገልግሎት",
    "የምንዛሪ ፖሊሲ",
    "የክልል ንግድ",
    "መንገድ ፕሮጀክት",
    "የግንድ ሀብት",
]


def gen_rows(n: int) -> list[dict]:
    rows = []
    half = n // 2
    for i in range(half):
        topic = random.choice(TOPICS_EN)
        tpl = random.choice(FAKE_EN_TEMPLATES)
        rows.append({"text": tpl.format(topic=topic), "label": "fake"})
        topic = random.choice(TOPICS_EN)
        tpl = random.choice(REAL_EN_TEMPLATES)
        rows.append({"text": tpl.format(topic=topic), "label": "real"})
        topic = random.choice(TOPICS_AM)
        tpl = random.choice(FAKE_AM_TEMPLATES)
        rows.append({"text": tpl.format(topic=topic), "label": "fake"})
        topic = random.choice(TOPICS_AM)
        tpl = random.choice(REAL_AM_TEMPLATES)
        rows.append({"text": tpl.format(topic=topic), "label": "real"})
    random.shuffle(rows)
    return rows[:n]


def main() -> None:
    rows = gen_rows(320)
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df)} rows to {OUT}")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()