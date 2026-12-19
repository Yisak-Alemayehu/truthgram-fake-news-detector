"""
CLI and library helpers for fake-news prediction.

Order of evidence:
1. a verified forward from a trusted channel (src.trusted_sources);
2. a matching claim already checked by HaqCheck (src.factcheck_match): this
   is human fact-checking evidence and decides the verdict when its rating is
   clear;
3. the word-pattern model (TF-IDF + linear classifier): a weaker signal that
   only reflects wording seen in training data, not facts.

Usage:
    python -m src.predict "Your Telegram post text here"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

from dataclasses import replace

from src.explain import PredictionExplanation, explain_from_meta
from src.factcheck_match import FactCheckMatch, find_factcheck, get_index
from src.preprocess import clean_text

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
    use_factchecks: bool = True,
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

    index = get_index() if use_factchecks else None
    match = find_factcheck(text) if index is not None else None

    try:
        result = _analyze_with_model(text, model_path)
    except FileNotFoundError:
        if match is None:
            raise
        result = PredictionExplanation(
            label="unknown", confidence=0.0, terms_fake=(), terms_real=(),
            summary="No trained model found.", explainable=False,
        )

    result = replace(result, factchecks_searched=len(index) if index is not None else 0)
    if match is not None and not match.strong:
        result = replace(result, factcheck=match)
    elif match is not None:
        result = replace(
            result,
            factcheck=match,
            model_label=result.label,
            model_confidence=result.confidence,
        )
        if match.verdict_label:
            result = replace(result, label=match.verdict_label, confidence=match.similarity)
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


def _format_related(match: FactCheckMatch) -> list[str]:
    rating = match.rating or "unclear"
    return [
        f"Related fact-check you may want to read (HaqCheck rated: {rating}):",
        match.title or match.claim[:200],
        f"{match.url} ({match.date})" if match.date else match.url,
        "It is only loosely similar to this post, so it did not change the verdict.",
    ]


def _format_factcheck(match: FactCheckMatch) -> list[str]:
    rating = match.rating or "unclear"
    if match.verdict_label == "fake":
        head = f"⚠️ Matches a claim HaqCheck rated {rating.upper()}"
    elif match.verdict_label == "real":
        head = "✅ Matches a claim HaqCheck rated TRUE"
    else:
        head = f"❓ Matches a claim HaqCheck checked (rating: {rating})"
    claim = match.claim if len(match.claim) <= 220 else match.claim[:217] + "..."
    lines = [head, "", f'Checked claim: "{claim}"']
    if match.title and match.title not in match.claim:
        lines.append(f"Fact-check: {match.title}")
    lines.append(f"{match.url} ({match.date})" if match.date else match.url)
    lines.append(
        f"Similarity {match.similarity:.0%}. If this post reports the fact-check or "
        "debunks the claim, the match does not make the post itself false."
    )
    return lines


def format_prediction_with_reasoning(result: PredictionExplanation) -> str:
    """Plain-text block for bot and CLI (no Telegram Markdown)."""
    if result.trusted_source:
        return format_trusted_reply(
            TrustedHit(username="", display_name=result.trusted_source)
        )
    strong = result.factcheck is not None and result.factcheck.strong
    if strong:
        lines = _format_factcheck(result.factcheck)
        lines.append("")
        if result.model_label and result.model_label != "unknown":
            lines.append(
                "Word-pattern model (weaker signal): "
                + format_prediction(result.model_label, result.model_confidence or 0.0)
            )
    else:
        lines = [format_prediction(result.label, result.confidence)]
    lines.extend(["", "Model's word patterns:" if strong else "Why (word patterns):"])
    if result.explainable:
        lines.append(f"Words pushing toward FAKE: {_quote_terms(result.terms_fake)}")
        lines.append(f"Words pushing toward REAL: {_quote_terms(result.terms_real)}")
        lines.append(result.summary)
    else:
        lines.append(result.summary)
    if result.factcheck is not None and not result.factcheck.strong:
        lines.extend([""] + _format_related(result.factcheck))
    elif not strong:
        if result.factchecks_searched:
            lines.extend(
                [
                    "",
                    f"No matching fact-check found among {result.factchecks_searched} "
                    "HaqCheck claims. The verdict above comes only from word patterns "
                    "in the training data; it does not check facts.",
                ]
            )
        else:
            lines.extend(
                ["", "Based only on word patterns; no fact-check data is loaded, "
                 "so no facts were checked."]
            )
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