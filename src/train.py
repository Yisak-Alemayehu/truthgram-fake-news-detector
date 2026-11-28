"""
Train fake-news classifiers on labeled CSV (text, label).

Compares Logistic Regression, Multinomial Naive Bayes, and Linear SVM behind
a TF-IDF feature union (word + char n-grams for Amharic morphology).

Saves best model by F1 to models/ and confusion matrix plot to reports/.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "sample_dataset.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
RANDOM_STATE = 42
VALID_LABELS = {"real", "fake"}


def _preprocess_df(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(VALID_LABELS)]
    texts = [clean_text(t) for t in df["text"].astype(str)]
    labels = df["label"].tolist()
    # Drop empty cleaned texts
    pairs = [(t, y) for t, y in zip(texts, labels) if t]
    if not pairs:
        raise ValueError("No usable rows after preprocessing.")
    texts, labels = zip(*pairs)
    return list(texts), list(labels)


def build_vectorizer() -> FeatureUnion:
    """Word and character n-grams capture English tokens and Amharic substrings."""
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    return FeatureUnion([("word", word_vec), ("char", char_vec)])


def build_pipelines() -> dict[str, Pipeline]:
    """Return named sklearn pipelines (TF-IDF union + classifier).

    Text is preprocessed with clean_text() before fit/predict; the pipeline
    only vectorizes already-cleaned strings.
    """
    vec = build_vectorizer()
    return {
        "logistic_regression": Pipeline(
            [
                ("tfidf", vec),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "multinomial_nb": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                ("clf", MultinomialNB()),
            ]
        ),
        "linear_svm": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                (
                    "clf",
                    LinearSVC(
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        dual="auto",
                    ),
                ),
            ]
        ),
    }


def evaluate_model(name: str, pipeline: Pipeline, X_test: list[str], y_test: list[str]) -> dict:
    y_pred = pipeline.predict(X_test)
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label="fake", zero_division=0),
        "recall": recall_score(y_test, y_pred, pos_label="fake", zero_division=0),
        "f1": f1_score(y_test, y_pred, pos_label="fake", zero_division=0),
        "y_pred": y_pred,
    }


def save_confusion_matrix(y_test: list[str], y_pred, model_name: str, path: Path) -> None:
    labels = ["fake", "real"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion matrix — {model_name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def train(data_path: Path | None = None) -> dict:
    load_dotenv(ROOT / ".env")
    env_path = os.getenv("TRAIN_DATA_PATH")
    data_path = data_path or (Path(env_path) if env_path else DEFAULT_DATA)

    if not data_path.exists():
        raise FileNotFoundError(f"Training data not found: {data_path}")

    df = pd.read_csv(data_path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV must have columns: text, label")

    X, y = _preprocess_df(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipelines = build_pipelines()
    results: list[dict] = []
    best_name = None
    best_f1 = -1.0
    best_pipeline = None
    best_pred = None

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        metrics = evaluate_model(name, pipe, X_test, y_test)
        results.append({k: v for k, v in metrics.items() if k != "y_pred"})
        print(f"\n=== {name} ===")
        print(classification_report(y_test, metrics["y_pred"], zero_division=0))
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_name = name
            best_pipeline = pipe
            best_pred = metrics["y_pred"]

    assert best_pipeline is not None and best_name is not None and best_pred is not None

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "truthgram_model.joblib"
    meta = {
        "pipeline": best_pipeline,
        "best_model_name": best_name,
        "labels": ["fake", "real"],
    }
    joblib.dump(meta, model_path)
    print(f"\nSaved best model ({best_name}) to {model_path}")

    cm_path = REPORTS_DIR / "confusion_matrix_best.png"
    save_confusion_matrix(y_test, best_pred, best_name, cm_path)
    print(f"Saved confusion matrix to {cm_path}")

    summary = {
        "data_path": str(data_path),
        "n_samples": len(X),
        "best_model": best_name,
        "test_metrics": next(r for r in results if r["model"] == best_name),
        "all_models": results,
    }
    return summary


def main() -> None:
    summary = train()
    m = summary["test_metrics"]
    print("\n--- Summary (best model on hold-out test set) ---")
    print(f"Model: {summary['best_model']}")
    print(f"Accuracy:  {m['accuracy']:.4f}")
    print(f"Precision: {m['precision']:.4f}")
    print(f"Recall:    {m['recall']:.4f}")
    print(f"F1:        {m['f1']:.4f}")


if __name__ == "__main__":
    main()