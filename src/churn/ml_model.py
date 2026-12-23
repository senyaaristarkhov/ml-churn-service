"""Churn classification model: preprocessing + LogisticRegression in one Pipeline."""

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from errors import ModelSaveError
from utils import CATEGORICAL_FEATURES, NUMERIC_FEATURES

# Saved model file: <project root>/models/churn_model.joblib
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "churn_model.joblib"


def build_pipeline(class_weight: str | None = "balanced") -> Pipeline:
    """Create an untrained pipeline: preprocessing -> LogisticRegression."""
    # Numeric: fill gaps with the median, then scale to mean 0 / std 1
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    # Categorical: fill gaps with the most frequent value, then full one-hot.
    # handle_unknown="ignore": an unseen category becomes all zeros instead of an error.
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    # Route each group of columns to its own preprocessing
    preprocessor = ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(class_weight=class_weight, max_iter=1000)),
    ])


def train_churn_model(
    X_train: pd.DataFrame, y_train: pd.Series, class_weight: str | None = "balanced"
) -> Pipeline:
    """Train the pipeline on the training set and return it."""
    pipeline = build_pipeline(class_weight)
    pipeline.fit(X_train, y_train)  # imputers/scaler/encoder learn their statistics on train only
    return pipeline


def evaluate_model(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Accuracy and F1 (for the churn=1 class) on the test set."""
    y_pred = pipeline.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }


def predict_churn(pipeline: Pipeline, X: pd.DataFrame) -> list[dict[str, float]]:
    """Predicted class and class probabilities for every row of X."""
    classes = pipeline.predict(X)
    proba = pipeline.predict_proba(X)
    # predict_proba columns follow pipeline.classes_, find them by label, not by position
    idx_0 = list(pipeline.classes_).index(0)
    idx_1 = list(pipeline.classes_).index(1)
    return [
        {
            "churn": int(cls),
            "probability_no_churn": float(p[idx_0]),
            "probability_churn": float(p[idx_1]),
        }
        for cls, p in zip(classes, proba)
    ]


def save_churn_model(
    pipeline: Pipeline,
    metrics: dict[str, float],
    path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Save the model together with its metadata into one file and return what was saved.

    The file is first written to a temporary file and then renamed, so a failed write
    never leaves a half-written model in place of the previous good one.
    """
    path = Path(path)
    bundle = {
        "pipeline": pipeline,
        "trained_at": datetime.now(timezone.utc),
        "metrics": metrics,
        "sklearn_version": sklearn.__version__,
    }
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, tmp_path)
        os.replace(tmp_path, path)  # atomic rename: old file is swapped only after a full write
    except OSError as e:
        tmp_path.unlink(missing_ok=True)
        raise ModelSaveError(f"Could not save the model to {path}: {e}") from e
    return bundle


def load_churn_model(path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any] | None:
    """Load a saved model bundle. Returns None if there is no saved model yet.

    Only load files this service created itself: joblib/pickle files can run code on load.
    """
    path = Path(path)
    if not path.is_file():
        return None
    bundle = joblib.load(path)
    missing = {"pipeline", "trained_at", "metrics", "sklearn_version"} - set(bundle)
    if missing:
        raise ValueError(f"Model file {path} is missing keys: {sorted(missing)}")
    return bundle
