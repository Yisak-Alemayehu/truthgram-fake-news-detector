"""
Text preprocessing for Amharic (Ge'ez script) and English Telegram posts.

Removes URLs, @mentions, emojis, punctuation (including Ethiopic), normalizes
whitespace, and optionally maps variant Amharic characters to canonical forms.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

# Ethiopic punctuation and general punctuation we strip (keep letters/numbers)
ETHIOPIC_PUNCT = "።፣፤፥፦፧፨"
# Common Amharic character normalization: map variant syllables to one form
AMHARIC_CHAR_MAP = str.maketrans(
    {
        "ሐ": "ሀ",
        "ኀ": "ሀ",
        "ሠ": "ሰ",
        "ዐ": "አ",
        "ፀ": "ጸ",
    }
)

URL_PATTERN = re.compile(
    r"https?://\S+|www\.\S+",
    re.IGNORECASE,
)
MENTION_PATTERN = re.compile(r"@\w+")
# Emoji and symbols in common Unicode ranges used in social posts
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001F900-\U0001F9FF"
    "]+",
    flags=re.UNICODE,
)
WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize_amharic(text: str) -> str:
    """Map common variant Ge'ez characters to a single canonical form."""
    return text.translate(AMHARIC_CHAR_MAP)


def strip_punctuation(text: str) -> str:
    """Remove ASCII and Ethiopic punctuation; keep letters, numbers, spaces."""
    ethiopic_extra = ETHIOPIC_PUNCT
    allowed = []
    for ch in text:
        if ch in ethiopic_extra:
            continue
        cat = unicodedata.category(ch)
        # Keep letters and numbers (Latin, Ethiopic, etc.)
        if cat.startswith("L") or cat.startswith("N"):
            allowed.append(ch)
        elif ch.isspace():
            allowed.append(" ")
    return "".join(allowed)


def clean_text(
    text: str,
    *,
    normalize_amharic_chars: bool = True,
    lowercase_english: bool = True,
) -> str:
    """
    Full cleaning pipeline for a single post.

    Args:
        text: Raw message body.
        normalize_amharic_chars: Apply ሀ/ሐ/ኀ style normalization.
        lowercase_english: Lowercase Latin letters (Ge'ez is caseless).

    Returns:
        Cleaned string suitable for TF-IDF.
    """
    if not text or not str(text).strip():
        return ""

    s = str(text)
    s = URL_PATTERN.sub(" ", s)
    s = MENTION_PATTERN.sub(" ", s)
    s = EMOJI_PATTERN.sub(" ", s)

    if normalize_amharic_chars:
        s = normalize_amharic(s)

    s = strip_punctuation(s)
    s = WHITESPACE_PATTERN.sub(" ", s).strip()

    if lowercase_english:
        # Lowercase only ASCII letters; Ge'ez unchanged
        s = "".join(c.lower() if "A" <= c <= "Z" else c for c in s)

    return s


def clean_series(texts: Iterable[str], **kwargs) -> list[str]:
    """Apply clean_text to each item."""
    return [clean_text(t, **kwargs) for t in texts]