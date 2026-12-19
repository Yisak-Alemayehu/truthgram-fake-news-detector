"""
Train fake-news classifiers on labeled CSV (text, label).

Compares Logistic Regression, Multinomial Naive Bayes, and Linear SVM behind
a TF-IDF feature union (word + char n-grams for Amharic morphology).

Evaluation is designed to be honest:
- exact duplicates (after cleaning) are removed before splitting, and texts that
  appear with both labels are dropped, so nothing leaks from train into test;
- the hold-out split can be random, by channel (no channel in both sets), or by
  date (train on older posts, test on newer ones);
- k-fold cross-validation reports mean ± std per model, next to a
  majority-class baseline;
- every post is tagged with a language (src/language.py) and scores are also
  reported per language, next to a "language-only" baseline that predicts the
  most common label for each language. If that baseline scores close to the
  real models, the models are mostly detecting language, not misinformation.

Saves best model by F1 to models/, the confusion matrix plot and metrics.json
to reports/.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from dotenv import load_dotenv
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.language import LANGUAGES, LanguageBaseline, detect_language
from src.preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "sample_dataset.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
RANDOM_STATE = 42
VALID_LABELS = {"real", "fake"}
SPLIT_MODES = ("random", "channel", "date")
TEST_SIZE = 0.2


def _preprocess_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean text, normalize labels, and remove duplicates.

    Returns a DataFrame with columns ``text`` (cleaned), ``label`` and any of
    ``channel`` / ``date`` present in the input. Exact duplicates (after
    cleaning) keep one row; texts labelled both real and fake are dropped.
    """
    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(VALID_LABELS)]
    detected = [detect_language(t) for t in df["text"].astype(str)]
    if "language" in df.columns:
        # Script detection can't tell Tigrinya from Amharic; trust a collector's "ti".
        given = df["language"].fillna("").astype(str).str.strip().str.lower()
        detected = ["ti" if g == "ti" and d == "am" else d for g, d in zip(given, detected)]
    df["language"] = detected
    df["text"] = [clean_text(t) for t in df["text"].astype(str)]
    df = df[df["text"].str.len() > 0]
    if df.empty:
        raise ValueError("No usable rows after preprocessing.")

    n_before = len(df)
    labels_per_text = df.groupby("text")["label"].nunique()
    conflicting = set(labels_per_text[labels_per_text > 1].index)
    df = df[~df["text"].isin(conflicting)]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(
        f"Rows: {n_before} usable -> {len(df)} unique "
        f"({n_before - len(df)} removed; {len(conflicting)} text(s) had conflicting labels)"
    )
    if df["label"].nunique() < 2:
        raise ValueError("Need both 'real' and 'fake' rows after de-duplication.")

    keep = ["text", "label", "language"] + [c for c in ("channel", "date") if c in df.columns]
    return df[keep]


def language_table(df: pd.DataFrame) -> pd.DataFrame:
    """Posts per language and label: shows at a glance if labels follow language."""
    return pd.crosstab(df["language"], df["label"], margins=True, margins_name="total")


def per_language_metrics(y_true, y_pred, languages) -> dict[str, dict]:
    """Accuracy and fake-class F1 for each language in the evaluated set."""
    frame = pd.DataFrame({"y": list(y_true), "p": list(y_pred), "lang": list(languages)})
    out: dict[str, dict] = {}
    for lang, part in frame.groupby("lang"):
        out[str(lang)] = {
            "n": int(len(part)),
            "n_fake": int((part["y"] == "fake").sum()),
            "n_real": int((part["y"] == "real").sum()),
            "accuracy": float(accuracy_score(part["y"], part["p"])),
            "f1": float(f1_score(part["y"], part["p"], pos_label="fake", zero_division=0)),
        }
    return out


def print_language_breakdown(title: str, rows: dict[str, dict[str, dict]]) -> None:
    """rows: model name -> language -> metrics."""
    langs = sorted({lang for per in rows.values() for lang in per})
    if len(langs) < 2:
        return
    print(f"\n--- {title}: accuracy / fake-F1 per language ---")
    header = f"{'model':<22}" + "".join(f"{lang:>18}" for lang in langs)
    print(header)
    any_per = next(iter(rows.values()))
    counts = "".join(
        f"{('n=' + str(any_per[l]['n']) + ' (' + str(any_per[l]['n_fake']) + ' fake)') if l in any_per else '-':>18}"
        for l in langs
    )
    print(f"{'':<22}{counts}")
    for name, per in rows.items():
        cells = "".join(
            f"{(format(per[l]['accuracy'], '.2f') + ' / ' + format(per[l]['f1'], '.2f')) if l in per else '-':>18}"
            for l in langs
        )
        print(f"{name:<22}{cells}")


def split_data(
    df: pd.DataFrame, mode: str = "random"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Hold-out split.

    random  - stratified random split.
    channel - every channel is entirely in train or entirely in test, so the
              model cannot score well by recognizing a channel's style.
    date    - oldest 80% for training, newest 20% for testing (closer to how
              the model is used: scoring posts it has never seen).
    """
    if mode not in SPLIT_MODES:
        raise ValueError(f"Unknown split mode {mode!r}; choose from {SPLIT_MODES}")

    if mode == "random":
        train_df, test_df = train_test_split(
            df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["label"]
        )
    elif mode == "channel":
        if "channel" not in df.columns or df["channel"].isna().all():
            raise ValueError("--split channel needs a 'channel' column in the CSV.")
        groups = df["channel"].fillna("unknown").astype(str).str.lower()
        if groups.nunique() < 2:
            raise ValueError("--split channel needs posts from at least 2 channels.")
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        train_idx, test_idx = next(splitter.split(df, df["label"], groups))
        train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    else:
        if "date" not in df.columns:
            raise ValueError("--split date needs a 'date' column in the CSV.")
        dates = pd.to_datetime(df["date"], errors="coerce", utc=True)
        dated = df.assign(_date=dates).dropna(subset=["_date"]).sort_values("_date")
        if len(dated) < len(df):
            print(f"Dropped {len(df) - len(dated)} row(s) with unparseable dates.")
        cut = int(round(len(dated) * (1 - TEST_SIZE)))
        train_df = dated.iloc[:cut].drop(columns="_date")
        test_df = dated.iloc[cut:].drop(columns="_date")

    for name, part in (("train", train_df), ("test", test_df)):
        if part["label"].nunique() < 2:
            raise ValueError(
                f"The {mode} split left only one label in the {name} set; "
                "collect more varied data or use a different --split."
            )
    return train_df, test_df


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


def build_baseline() -> Pipeline:
    """Always predicts the most common training label. Any real model must beat it."""
    return Pipeline([("clf", DummyClassifier(strategy="most_frequent"))])


def build_baselines() -> dict[str, object]:
    return {
        "baseline_majority": build_baseline(),
        # Knows only the post's language: measures how much language alone explains.
        "baseline_language": LanguageBaseline(),
    }


def cross_validate_models(
    df: pd.DataFrame, mode: str = "random", folds: int = 5
) -> list[dict]:
    """
    k-fold CV over the whole de-duplicated dataset.

    Folds are stratified for random/date splits and grouped by channel for the
    channel split. Returns mean and std of accuracy and fake-class P/R/F1.
    """
    X, y = df["text"].tolist(), df["label"].tolist()
    langs = df["language"].tolist()
    groups = None
    if mode == "channel":
        groups = df["channel"].fillna("unknown").astype(str).str.lower().tolist()
        folds = min(folds, len(set(groups)))
        cv = GroupKFold(n_splits=folds)
    else:
        folds = min(folds, int(df["label"].value_counts().min()))
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    if folds < 2:
        print("Not enough data for cross-validation; skipping.")
        return []

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, pos_label="fake", zero_division=0),
        "recall": make_scorer(recall_score, pos_label="fake", zero_division=0),
        "f1": make_scorer(f1_score, pos_label="fake", zero_division=0),
    }
    candidates = {**build_baselines(), **build_pipelines()}
    rows: list[dict] = []
    print(f"\n=== {folds}-fold cross-validation ({mode} split) ===")
    print(f"{'model':<22}{'accuracy':>16}{'precision':>16}{'recall':>16}{'f1':>16}")
    for name, pipe in candidates.items():
        scores = cross_validate(pipe, X, y, cv=cv, groups=groups, scoring=scoring)
        row: dict = {"model": name, "folds": folds}
        for metric in scoring:
            vals = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = float(vals.mean())
            row[f"{metric}_std"] = float(vals.std())
        pooled = cross_val_predict(pipe, X, y, cv=cv, groups=groups)
        row["by_language"] = per_language_metrics(y, pooled, langs)
        rows.append(row)
        cells = "".join(
            f"{row[f'{m}_mean']:>9.3f} ± {row[f'{m}_std']:.3f}" for m in scoring
        )
        print(f"{name:<22}{cells}")
    print_language_breakdown(
        f"{folds}-fold CV (pooled predictions)", {r["model"]: r["by_language"] for r in rows}
    )
    return rows


def train(
    data_path: Path | None = None,
    *,
    split: str = "random",
    folds: int = 5,
    languages: list[str] | None = None,
) -> dict:
    load_dotenv(ROOT / ".env")
    env_path = os.getenv("TRAIN_DATA_PATH")
    data_path = data_path or (Path(env_path) if env_path else DEFAULT_DATA)

    if not data_path.exists():
        raise FileNotFoundError(f"Training data not found: {data_path}")

    raw = pd.read_csv(data_path)
    if "text" not in raw.columns or "label" not in raw.columns:
        raise ValueError("CSV must have columns: text, label")

    df = _preprocess_df(raw)
    if languages:
        df = df[df["language"].isin(languages)].reset_index(drop=True)
        print(f"Keeping languages {languages}: {len(df)} posts")
        if df["label"].nunique() < 2:
            raise ValueError(f"Languages {languages} don't have both real and fake posts.")
    print("\nPosts per language and label:")
    print(language_table(df).to_string())
    train_df, test_df = split_data(df, split)
    X_train, y_train = train_df["text"].tolist(), train_df["label"].tolist()
    X_test, y_test = test_df["text"].tolist(), test_df["label"].tolist()
    print(f"Hold-out ({split} split): {len(X_train)} train / {len(X_test)} test")

    lang_test = test_df["language"].tolist()

    results: list[dict] = []
    for name, base in build_baselines().items():
        base.fit(X_train, y_train)
        metrics = evaluate_model(name, base, X_test, y_test)
        metrics["by_language"] = per_language_metrics(y_test, metrics["y_pred"], lang_test)
        results.append({k: v for k, v in metrics.items() if k != "y_pred"})

    pipelines = build_pipelines()
    best_name = None
    best_f1 = -1.0
    best_pipeline = None
    best_pred = None

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        metrics = evaluate_model(name, pipe, X_test, y_test)
        metrics["by_language"] = per_language_metrics(y_test, metrics["y_pred"], lang_test)
        results.append({k: v for k, v in metrics.items() if k != "y_pred"})
        print(f"\n=== {name} ===")
        print(classification_report(y_test, metrics["y_pred"], zero_division=0))
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_name = name
            best_pipeline = pipe
            best_pred = metrics["y_pred"]

    assert best_pipeline is not None and best_name is not None and best_pred is not None
    print_language_breakdown(
        f"Hold-out ({split} split)", {r["model"]: r["by_language"] for r in results}
    )

    cv_results = cross_validate_models(df, split, folds)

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
        "n_samples": len(df),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "split": split,
        "languages_kept": languages or "all",
        "language_table": language_table(df).to_dict(),
        "best_model": best_name,
        "test_metrics": next(r for r in results if r["model"] == best_name),
        "baseline_metrics": results[0],
        "language_baseline_metrics": results[1],
        "all_models": results,
        "cross_validation": cv_results,
    }
    metrics_path = REPORTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved metrics to {metrics_path}")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train TruthGram classifiers")
    parser.add_argument(
        "--data", type=Path, default=None, help="Labeled CSV (default: TRAIN_DATA_PATH or sample)"
    )
    parser.add_argument(
        "--split",
        choices=SPLIT_MODES,
        default="random",
        help="Hold-out split: random, channel (needs 'channel' column), date (needs 'date')",
    )
    parser.add_argument("--folds", type=int, default=5, help="Cross-validation folds (default 5)")
    parser.add_argument(
        "--language",
        default=None,
        help=f"Only train/test on these languages, comma-separated ({', '.join(LANGUAGES)}, ti)",
    )
    args = parser.parse_args(argv)

    langs = [l.strip().lower() for l in args.language.split(",")] if args.language else None
    summary = train(args.data, split=args.split, folds=args.folds, languages=langs)
    m = summary["test_metrics"]
    b = summary["baseline_metrics"]
    print(f"\n--- Summary (best model on {summary['split']} hold-out test set) ---")
    print(f"Model: {summary['best_model']}  (n={summary['n_samples']} unique posts)")
    print(f"Accuracy:  {m['accuracy']:.4f}   (majority baseline {b['accuracy']:.4f})")
    print(f"Precision: {m['precision']:.4f}")
    print(f"Recall:    {m['recall']:.4f}")
    print(f"F1:        {m['f1']:.4f}   (majority baseline {b['f1']:.4f})")
    lb = summary["language_baseline_metrics"]
    print(f"Language-only baseline: accuracy {lb['accuracy']:.4f}, F1 {lb['f1']:.4f}")
    if m["f1"] > 0 and lb["f1"] >= 0.8 * m["f1"]:
        print(
            "WARNING: knowing only the language gets within 20% of the model's F1. "
            "The model may be detecting language, not misinformation; "
            "compare per-language scores or train with --language."
        )


if __name__ == "__main__":
    main()
