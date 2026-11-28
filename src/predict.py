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

from src.preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "truthgram_model.joblib"


def load_model(model_path: Path | None = None) -> dict:
    path = model_path or DEFAULT_MODEL
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Run: python -m src.train"
        )
    return joblib.load(path)


def predict_text(text: str, model_path: Path | None = None) -> tuple[str, float]:
    """
    Predict label and confidence for fake class probability where available.

    Returns:
        (label, confidence) where confidence is in [0, 1] for the predicted class.
    """
    meta = load_model(model_path)
    pipeline = meta["pipeline"]
    cleaned = clean_text(text)
    if not cleaned:
        return "unknown", 0.0

    pred = pipeline.predict([cleaned])[0]
    conf = 0.5

    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        proba = pipeline.predict_proba([cleaned])[0]
        classes = list(clf.classes_)
        idx = classes.index(pred)
        conf = float(proba[idx])
    elif hasattr(clf, "decision_function"):
        scores = pipeline.decision_function([cleaned])[0]
        if np.ndim(scores) == 0:
            # binary: map score to pseudo-probability via sigmoid
            conf = float(1 / (1 + np.exp(-scores))) if pred == "fake" else float(
                1 / (1 + np.exp(scores))
            )
        else:
            exp_s = np.exp(scores - np.max(scores))
            proba = exp_s / exp_s.sum()
            idx = list(clf.classes_).index(pred)
            conf = float(proba[idx])

    return str(pred), conf


def format_prediction(label: str, confidence: float) -> str:
    pct = confidence * 100
    if label == "fake":
        return f"⚠️ Likely FAKE ({pct:.0f}%)"
    if label == "real":
        return f"✅ Likely REAL ({pct:.0f}%)"
    return f"❓ Unknown ({pct:.0f}%)"


def main(argv: list[str] | None = None) -> int:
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
        # Read from stdin if no arg
        if sys.stdin.isatty():
            parser.print_help()
            return 1
        args.text = sys.stdin.read()

    label, conf = predict_text(args.text, args.model)
    line = format_prediction(label, conf)
    print(f"{line}")
    print(f"label={label} confidence={conf:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())