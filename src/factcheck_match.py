"""
Match a post against claims that human fact-checkers already checked.

This is evidence, not a word-pattern guess: if a post repeats a claim that
HaqCheck rated False, the reply can say so and link the fact-check.

The fact-check table comes from ``scripts/collect_haqcheck.py``
(``data/raw/haqcheck_*.csv``; the newest file is used) or from the path in
``FACTCHECK_PATH``. Each fact-check is indexed by its quoted claim and its
article title, using character n-gram TF-IDF so it works for Amharic word
forms as well as English. Matching is within one language: an Amharic post
will not match a fact-check written only in English.

A match does not prove the post is false. A post *debunking* a claim uses
the same words as the claim, so replies always say what was matched.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

# Cosine similarity needed to report a match. Calibrated on 1,180 scraped
# Telegram posts (Dec 2026) against 595 HaqCheck fact-checks: at 0.50 none of
# the Telegram posts matched by chance, while 86% of fact-checked claims
# embedded inside unrelated longer posts were still found. At 0.45, adverts
# sharing a brand name with a scam fact-check started to match.
DEFAULT_THRESHOLD = 0.50
# Below DEFAULT_THRESHOLD but at least this: shown as a *related* fact-check
# to read, never used to decide the verdict (catches loose rewordings; about
# 1% of ordinary Telegram posts get a related link by chance).
RELATED_THRESHOLD = 0.35
MIN_CHARS = 25

FAKE_RATINGS = {"False", "Altered", "Scam"}


@dataclass(frozen=True)
class FactCheckMatch:
    claim: str
    title: str
    rating: str
    url: str
    date: str
    similarity: float
    # True when similarity >= DEFAULT_THRESHOLD (may decide the verdict);
    # False for a merely related fact-check (shown, never decides).
    strong: bool = True

    @property
    def verdict_label(self) -> str:
        """'fake' / 'real' when the rating is clear, else ''."""
        if self.rating in FAKE_RATINGS:
            return "fake"
        if self.rating == "True":
            return "real"
        return ""


def default_factcheck_path() -> Path | None:
    env = os.getenv("FACTCHECK_PATH")
    if env:
        path = Path(env)
        return path if path.exists() else None
    files = sorted(RAW_DIR.glob("haqcheck_*.csv"))
    return files[-1] if files else None


class FactCheckIndex:
    def __init__(self, table: pd.DataFrame):
        table = table.fillna("").astype(str)
        title = table["note"].str.replace(r"^HaqCheck:\s*", "", regex=True) if "note" in table else ""
        self.rows = pd.DataFrame(
            {
                "claim": table["text"],
                "title": title,
                "rating": table.get("rating", ""),
                "url": table.get("source_url", ""),
                "date": table.get("date", ""),
            }
        ).reset_index(drop=True)

        # Two documents per fact-check (claim and title); best of the two counts.
        docs = [clean_text(t) for t in self.rows["claim"]] + [clean_text(t) for t in self.rows["title"]]
        self._owner = np.concatenate([np.arange(len(self.rows)), np.arange(len(self.rows))])
        keep = np.array([len(d) >= MIN_CHARS for d in docs])
        self._owner = self._owner[keep]
        docs = [d for d, k in zip(docs, keep) if k]
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self._matrix = self._vectorizer.fit_transform(docs) if docs else None

    def __len__(self) -> int:
        return len(self.rows)

    @classmethod
    def from_csv(cls, path: Path) -> "FactCheckIndex":
        return cls(pd.read_csv(path, dtype=str, keep_default_na=False))

    def search(self, text: str, threshold: float = DEFAULT_THRESHOLD, top: int = 1) -> list[FactCheckMatch]:
        cleaned = clean_text(text or "")
        if self._matrix is None or len(cleaned) < MIN_CHARS:
            return []
        sims = (self._matrix @ self._vectorizer.transform([cleaned]).T).toarray().ravel()
        best: dict[int, float] = {}
        for owner, sim in zip(self._owner, sims):
            if sim > best.get(owner, 0.0):
                best[owner] = float(sim)
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
        out = []
        for owner, sim in ranked[:top]:
            if sim < threshold:
                break
            row = self.rows.iloc[owner]
            out.append(
                FactCheckMatch(
                    claim=row["claim"],
                    title=row["title"],
                    rating=row["rating"],
                    url=row["url"],
                    date=row["date"],
                    similarity=sim,
                )
            )
        return out


@lru_cache(maxsize=4)
def _load_index(path_str: str, mtime: float) -> FactCheckIndex:
    return FactCheckIndex.from_csv(Path(path_str))


def get_index(path: Path | None = None) -> FactCheckIndex | None:
    """Cached index for the newest fact-check file, or None if there is none."""
    path = path or default_factcheck_path()
    if path is None or not path.exists():
        return None
    return _load_index(str(path), path.stat().st_mtime)


def find_factcheck(
    text: str,
    threshold: float = DEFAULT_THRESHOLD,
    related_threshold: float = RELATED_THRESHOLD,
) -> FactCheckMatch | None:
    """Best match: strong if >= threshold, related if >= related_threshold."""
    index = get_index()
    if index is None:
        return None
    matches = index.search(text, threshold=min(threshold, related_threshold), top=1)
    if not matches:
        return None
    best = matches[0]
    if best.similarity >= threshold:
        return best
    return FactCheckMatch(**{**best.__dict__, "strong": False})
