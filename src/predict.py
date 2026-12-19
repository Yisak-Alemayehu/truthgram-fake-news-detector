"""
CLI and library helpers for fake-news prediction using the saved model.

Usage:
    python -m src.predict "Your Telegram post text here"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

from src.explain import PredictionExplanation, explain_from_meta
from src.preprocess import clean_text
from dataclasses import replace

from src.trusted_sources import (
    TrustedHit,
    find_trusted_in_text,
    format_mention_note,
    format_trusted_reply,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "truthgram_model.joblib"


def _trusted_explanation(hit: TrustedHit) -> PredictionExplanation:
    return PredictionExplanation(
        label="real",
        confidence=1.0,
        terms_fake=(),
        terms_real=(),
        summary=hit.reason_line,
        explainable=False,
        trusted_source=hit.display_name,
    )


def load_model(model_path: Path | None = None) -> dict:
    path = model_path or DEFAULT_MODEL
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Run: python -m src.train"
        )
    return joblib.load(path)


def _confidence_from_pipeline(pipeline, cleaned: str, pred: str) -> float:
    clf = pipeline.named_steps["clf"]
    conf = 0.5
    if hasattr(clf, "predict_proba"):
        proba = pipeline.predict_proba([cleaned])[0]
        classes = list(clf.classes_)
        idx = classes.index(pred)
        conf = float(proba[idx])
    elif hasattr(clf, "decision_function"):
        scores = pipeline.decision_function([cleaned])[0]
        if np.ndim(scores) == 0:
            conf = float(1 / (1 + np.exp(-scores))) if pred == "fake" else float(
                1 / (1 + np.exp(scores))
            )
        else:
            exp_s = np.exp(scores - np.max(scores))
            proba = exp_s / exp_s.sum()
            idx = list(clf.classes_).index(pred)
            conf = float(proba[idx])
    return conf


def analyze_text(
    text: str,
    model_path: Path | None = None,
    *,
    trusted_hit: TrustedHit | None = None,
) -> PredictionExplanation:
    """
    Predict label, confidence, and (when possible) token-level reasoning.

    A verified trusted forward (``trusted_hit.via == "forward"``) returns a REAL
    trusted-source override without running the model. A link/@mention of a
    trusted channel does NOT override: anyone can paste a link into a fake
    post. The model still scores it and the result carries a note.
    """
    hit = trusted_hit or find_trusted_in_text(text)
    if hit is not None and hit.is_verified:
        return _trusted_explanation(hit)
    result = _analyze_with_model(text, model_path)
    if hit is not None:
        result = replace(result, mentioned_source=hit.display_name)
    return result


def _analyze_with_model(text: str, model_path: Path | None) -> PredictionExplanation:
    meta = load_model(model_path)
    pipeline = meta["pipeline"]
    cleaned = clean_text(text)
    if not cleaned:
        return PredictionExplanation(
            label="unknown",
            confidence=0.0,
            terms_fake=(),
            terms_real=(),
            summary="No text left after preprocessing.",
            explainable=False,
        )

    pred = pipeline.predict([cleaned])[0]
    label = str(pred)
    conf = _confidence_from_pipeline(pipeline, cleaned, label)
    return explain_from_meta(meta, cleaned, label, conf)


def predict_text(text: str, model_path: Path | None = None) -> tuple[str, float]:
    """
    Predict label and confidence for fake class probability where available.

    Returns:
        (label, confidence) where confidence is in [0, 1] for the predicted class.
    """
    result = analyze_text(text, model_path)
    return result.label, result.confidence


def format_prediction(label: str, confidence: float) -> str:
    pct = confidence * 100
    if label == "fake":
        return f"⚠️ Likely FAKE ({pct:.0f}%)"
    if label == "real":
        return f"✅ Likely REAL ({pct:.0f}%)"
    return f"❓ Unknown ({pct:.0f}%)"


def _quote_terms(terms: tuple[str, ...]) -> str:
    if not terms:
        return "(none matched strongly in this post)"
    return ", ".join(f'"{t}"' for t in terms)


def format_prediction_with_reasoning(result: PredictionExplanation) -> str:
    """Plain-text block for bot and CLI (no Telegram Markdown)."""
    if result.trusted_source:
        return format_trusted_reply(
            TrustedHit(username="", display_name=result.trusted_source)
        )
    lines = [format_prediction(result.label, result.confidence), "", "Why:"]
    if result.explainable:
        lines.append(f"Words pushing toward FAKE: {_quote_terms(result.terms_fake)}")
        lines.append(f"Words pushing toward REAL: {_quote_terms(result.terms_real)}")
        lines.append(result.summary)
    else:
        lines.append(result.summary)
    if result.mentioned_source:
        lines.extend(["", format_mention_note(result.mentioned_source)])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")

    parser = argparse.ArgumentParser(description="TruthGram fake news scorer")
    parser.add_argument("text", nargs="?", default=None, help="Post text to classify")
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to .joblib model (default: models/truthgram_model.joblib)",
    )
    args = parser.parse_args(argv)

    if args.text is None:
        if sys.stdin.isatty():
            parser.print_help()
            return 1
        args.text = sys.stdin.read()

    result = analyze_text(args.text, args.model)
    print(format_prediction_with_reasoning(result))
    print(f"\nlabel={result.label} confidence={result.confidence:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())