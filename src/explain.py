"""
Human-readable explanations from TF-IDF × Logistic Regression contributions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.stopwords import is_uninformative


@dataclass(frozen=True)
class PredictionExplanation:
    label: str
    confidence: float
    terms_fake: tuple[str, ...]
    terms_real: tuple[str, ...]
    summary: str
    explainable: bool
    # Set when a TRUSTED_CHANNELS rule matched (not an ML explanation).
    trusted_source: str | None = None
    # Set when the text links to / mentions a trusted channel (unverified note).
    mentioned_source: str | None = None
    # Closest human fact-check (src.factcheck_match.FactCheckMatch), if any.
    factcheck: Any = None
    # How many fact-checks were searched (0 = no fact-check data available).
    factchecks_searched: int = 0
    # The word-pattern model's own verdict, kept when a fact-check decided `label`.
    model_label: str | None = None
    model_confidence: float | None = None


def _fake_class_sign(clf: LogisticRegression) -> float:
    """Multiplier so positive contribution pushes toward class 'fake'."""
    classes = list(clf.classes_)
    if len(classes) != 2:
        return 1.0
    if classes[0] == "fake":
        return 1.0
    if classes[1] == "fake":
        return -1.0
    return 1.0


def _feature_parts(name: str) -> tuple[str, str]:
    if "__" in name:
        prefix, token = name.split("__", 1)
        return prefix, token
    return "word", name


def _char_token_display(token: str, cleaned: str) -> str:
    """Map a char_wb n-gram to a word in the post if possible."""
    compact = token.replace(" ", "").strip()
    if not compact:
        return token.strip()
    for word in cleaned.split():
        if compact in word:
            return word
    if compact in cleaned.replace(" ", ""):
        return compact
    return compact


def _display_term(feature_name: str, cleaned: str) -> str:
    kind, token = _feature_parts(feature_name)
    if kind == "word":
        term = token.strip()
    else:
        term = _char_token_display(token, cleaned)
    if len(term) > 48:
        term = term[:45] + "..."
    return term


def _is_word_feature(feature_name: str) -> bool:
    return _feature_parts(feature_name)[0] == "word"


def _pick_terms(
    pairs: list[tuple[str, float]],
    cleaned: str,
    limit: int = 5,
) -> tuple[str, ...]:
    """Select top distinctive terms, preferring word n-grams."""
    word_items = [(n, s) for n, s in pairs if _is_word_feature(n)]
    char_items = [(n, s) for n, s in pairs if not _is_word_feature(n)]
    word_items.sort(key=lambda x: x[1], reverse=True)
    char_items.sort(key=lambda x: x[1], reverse=True)

    ordered = word_items + char_items
    seen: set[str] = set()
    out: list[str] = []
    for name, _score in ordered:
        term = _display_term(name, cleaned).lower()
        key = term.casefold()
        if not term or key in seen or is_uninformative(term):
            continue
        seen.add(key)
        out.append(_display_term(name, cleaned))
        if len(out) >= limit:
            break
    return tuple(out)


def _summary_sentence(label: str, terms_fake: tuple[str, ...], terms_real: tuple[str, ...]) -> str:
    sensational = {"breaking", "urgent", "share", "deleted", "conspiracy", "shock", "!!!"}
    neutral = {"official", "according", "ministry", "report", "announced", "published", "statement"}

    fake_l = " ".join(terms_fake).casefold()
    real_l = " ".join(terms_real).casefold()

    if label == "fake":
        if any(s in fake_l for s in sensational):
            return (
                "Mostly sensational or urgent wording typical of fake posts "
                "in the training data."
            )
        return "Word patterns in this post align more with labeled fake examples in training."
    if label == "real":
        if any(s in real_l for s in neutral) or any(s in fake_l for s in neutral):
            return (
                "Neutral, source-style wording more typical of real posts "
                "in the training data."
            )
        return "Word patterns in this post align more with labeled real examples in training."
    return "Not enough signal to summarize."


def explain_linear_tfidf(
    pipeline: Pipeline,
    cleaned: str,
    label: str,
    confidence: float,
    *,
    max_terms: int = 5,
) -> PredictionExplanation:
    clf = pipeline.named_steps["clf"]
    if not isinstance(clf, LogisticRegression) or not hasattr(clf, "coef_"):
        return PredictionExplanation(
            label=label,
            confidence=confidence,
            terms_fake=(),
            terms_real=(),
            summary="Explanation not available for this model type (Logistic Regression required).",
            explainable=False,
        )

    vec = pipeline.named_steps["tfidf"]
    x = vec.transform([cleaned])
    if not sparse.issparse(x):
        x = sparse.csr_matrix(x)

    coef = clf.coef_
    if coef.ndim > 1:
        weights = coef[0]
    else:
        weights = coef.ravel()

    sign = _fake_class_sign(clf)
    names = vec.get_feature_names_out()
    x_arr = x.toarray().ravel()

    contributions: list[tuple[str, float]] = []
    for i, (fname, xi) in enumerate(zip(names, x_arr)):
        if xi <= 0:
            continue
        contrib = float(xi * weights[i] * sign)
        contributions.append((fname, contrib))

    fake_side = [(n, c) for n, c in contributions if c > 0]
    real_side = [(n, -c) for n, c in contributions if c < 0]

    terms_fake = _pick_terms(fake_side, cleaned, limit=max_terms)
    fake_keys = {t.casefold() for t in terms_fake}
    terms_real = _pick_terms(real_side, cleaned, limit=max_terms)
    terms_real = tuple(t for t in terms_real if t.casefold() not in fake_keys)
    summary = _summary_sentence(label, terms_fake, terms_real)

    return PredictionExplanation(
        label=label,
        confidence=confidence,
        terms_fake=terms_fake,
        terms_real=terms_real,
        summary=summary,
        explainable=True,
    )


def explain_from_meta(
    meta: dict[str, Any],
    cleaned: str,
    label: str,
    confidence: float,
) -> PredictionExplanation:
    pipeline = meta["pipeline"]
    if isinstance(pipeline, Pipeline):
        return explain_linear_tfidf(pipeline, cleaned, label, confidence)
    return PredictionExplanation(
        label=label,
        confidence=confidence,
        terms_fake=(),
        terms_real=(),
        summary="Explanation not available for this model.",
        explainable=False,
    )