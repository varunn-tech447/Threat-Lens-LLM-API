"""ML layer: TF-IDF + Logistic Regression text classification.

The classifier labels a message as ``spam``, ``phishing`` or ``legit`` and
returns per-class probabilities. It is trained on the small bundled dataset
in ``data/sample_messages.csv`` (see ``scripts/generate_dataset.py``).

This mirrors the approach Varun used during his ACS Foundation internship
(TF-IDF features with Naive Bayes / Logistic Regression / SVM comparison),
packaged here as a reusable, testable module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

LABELS = ["legit", "phishing", "spam"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "sample_messages.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "threatlens_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
        }


def build_pipeline() -> Pipeline:
    """TF-IDF (unigrams + bigrams) feeding a balanced logistic regression."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                    max_features=5000,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ]
    )


def load_dataset(path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    return df[df["label"].isin(LABELS)].reset_index(drop=True)


def train_model(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """Train, evaluate on a held-out split, persist model + metadata.

    Returns a metadata dict (also written next to the model file).
    """
    df = load_dataset(data_path)
    if df.empty:
        raise ValueError(f"No usable rows found in {data_path}")

    x_train, x_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=test_size,
        random_state=random_state, stratify=df["label"],
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    # Refit on all data for the shipped model so no examples are wasted.
    pipeline.fit(df["text"], df["label"])

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    metadata = {
        "model_type": "TF-IDF (1-2 grams) + Logistic Regression",
        "labels": LABELS,
        "dataset": str(data_path.name),
        "dataset_rows": int(len(df)),
        "class_counts": df["label"].value_counts().to_dict(),
        "held_out_accuracy": round(accuracy, 4),
        "held_out_report": {
            label: {
                "precision": round(report[label]["precision"], 4),
                "recall": round(report[label]["recall"], 4),
                "f1": round(report[label]["f1-score"], 4),
            }
            for label in LABELS
            if label in report
        },
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


class ThreatClassifier:
    """Loads (or trains) the pipeline and serves predictions."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = model_path
        self.pipeline: Pipeline | None = None
        self.metadata: dict = {}

    def ensure_loaded(self) -> None:
        """Load the model from disk, training it first if it is missing."""
        if self.pipeline is not None:
            return
        if not self.model_path.exists():
            self.metadata = train_model(model_path=self.model_path)
        self.pipeline = joblib.load(self.model_path)
        if not self.metadata and METADATA_PATH.exists():
            self.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def predict(self, text: str) -> Prediction:
        self.ensure_loaded()
        assert self.pipeline is not None
        proba = self.pipeline.predict_proba([text])[0]
        classes = list(self.pipeline.classes_)
        probabilities = {label: float(proba[classes.index(label)]) if label in classes else 0.0
                         for label in LABELS}
        label = max(probabilities, key=probabilities.get)
        return Prediction(
            label=label,
            confidence=probabilities[label],
            probabilities=probabilities,
        )

    def model_info(self) -> dict:
        self.ensure_loaded()
        info = dict(self.metadata)
        info.setdefault("model_type", "TF-IDF (1-2 grams) + Logistic Regression")
        info.setdefault("labels", LABELS)
        info["model_file"] = str(self.model_path.name)
        return info
