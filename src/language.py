"""
Lightweight language tagging for TruthGram posts.

Script-based, no external models:
- ``am``: mostly Ethiopic (Ge'ez) script. Amharic and Tigrinya share the
  script, so Tigrinya is also tagged ``am`` unless a collector says otherwise.
- ``om``: Latin script with Afaan Oromo function words.
- ``en``: Latin script with English function words.
- ``mixed``: substantial Ethiopic *and* Latin text.
- ``other``: too little text, or none of the above.

Used to report scores per language: if real posts are mostly Amharic and fake
ones mostly English, a model can score well just by detecting the language.
"""

from __future__ import annotations

import re

from sklearn.base import BaseEstimator, ClassifierMixin

LANGUAGES = ("am", "en", "om", "mixed", "other")

_ETHIOPIC = re.compile(r"[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF\uAB00-\uAB2F]")
_LATIN = re.compile(r"[A-Za-z]")
_WORD = re.compile(r"[A-Za-z']+")

_EN_WORDS = frozenset(
    "the of and to in is that for it on was with as are be this by from at have has "
    "not but they he she will an or were which their been said would its who".split()
)
_OM_WORDS = frozenset(
    "fi kan akka irratti keessatti waliin itti isaan inni ishee kana sana yeroo "
    "ture jira jiru qabu kanaaf garuu hin ni ta'e godhe biyya oromiyaa oromoo "
    "mootummaa naannoo baay'ee wajjin booda dura".split()
)


def detect_language(text: str | None, min_letters: int = 10) -> str:
    """Return one of LANGUAGES for a post."""
    if not text:
        return "other"
    ethiopic = len(_ETHIOPIC.findall(text))
    latin = len(_LATIN.findall(text))
    total = ethiopic + latin
    if total < min_letters:
        return "other"
    eth_share = ethiopic / total
    if eth_share >= 0.7:
        return "am"
    if eth_share >= 0.3:
        return "mixed"

    words = [w.lower() for w in _WORD.findall(text)]
    en = sum(w in _EN_WORDS for w in words)
    om = sum(w in _OM_WORDS for w in words)
    # Oromo also shows many doubled vowels (aa, ee, ii, oo, uu).
    om += len(re.findall(r"(?i)(aa|ee|ii|oo|uu)", text)) // 4
    if en == 0 and om == 0:
        return "other"
    return "om" if om > en else "en"


class LanguageBaseline(BaseEstimator, ClassifierMixin):
    """
    Predicts the most common training label *for the post's language*.

    It knows nothing but the language, so its score shows how much of a real
    model's score could come from language alone.
    """

    def fit(self, X, y):
        counts: dict[str, dict[str, int]] = {}
        overall: dict[str, int] = {}
        for text, label in zip(X, y):
            lang = detect_language(text)
            counts.setdefault(lang, {}).setdefault(label, 0)
            counts[lang][label] += 1
            overall[label] = overall.get(label, 0) + 1
        self.classes_ = sorted(overall)
        self.default_ = max(overall, key=overall.get)
        self.by_language_ = {lang: max(c, key=c.get) for lang, c in counts.items()}
        return self

    def predict(self, X):
        return [self.by_language_.get(detect_language(t), self.default_) for t in X]
