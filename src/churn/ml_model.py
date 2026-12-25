"""Churn classification model: preprocessing + a classifier in one Pipeline."""

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from errors import FeatureMismatchError, InvalidHyperparametersError, ModelSaveError
from utils import CATEGORICAL_FEATURES, NUMERIC_FEATURES

logger = logging.getLogger("uvicorn.error")

# Saved model file: <project root>/models/churn_model.joblib
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "churn_model.joblib"

# Model registry: model_type -> (sklearn class, default hyperparameters).
# Hyperparameters sent by the user override these defaults.
# To add a new model, add one line here (and its name to TrainingConfigChurn.model_type).
MODEL_REGISTRY: dict[str, tuple[type[ClassifierMixin], dict[str, Any]]] = {
    "logreg": (
        LogisticRegression,
        {"class_weight": "balanced", "max_iter": 1000},
    ),
    "random_forest": (
        RandomForestClassifier,
        {"class_weight": "balanced", "n_estimators": 100, "random_state": 42},
    ),
}


def resolve_hyperparameters(model_type: str, hyperparameters: dict[str, Any]) -> dict[str, Any]:
    """Effective hyperparameters: registry defaults + user values on top (user wins)."""
    _, defaults = MODEL_REGISTRY[model_type]
    return {**defaults, **hyperparameters}


def build_classifier(model_type: str, hyperparameters: dict[str, Any]) -> ClassifierMixin:
    """Create an untrained classifier: defaults from the registry + user hyperparameters on top."""
    model_class, _ = MODEL_REGISTRY[model_type]
    params = resolve_hyperparameters(model_type, hyperparameters)
    model = model_class()
    try:
        # set_params checks the names: an unknown one raises ValueError with a clear message
        model.set_params(**params)
    except ValueError as e:
        raise InvalidHyperparametersError(str(e)) from e
    return model


def build_pipeline(
    model_type: str = "logreg", hyperparameters: dict[str, Any] | None = None
) -> Pipeline:
    """Create an untrained pipeline: preprocessing -> the chosen classifier."""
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
        ("model", build_classifier(model_type, hyperparameters or {})),
    ])


def train_churn_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str = "logreg",
    hyperparameters: dict[str, Any] | None = None,
) -> Pipeline:
    """Train the pipeline on the training set and return it."""
    pipeline = build_pipeline(model_type, hyperparameters)
    try:
        # imputers/scaler/encoder learn their statistics on train only.
        # Parameter VALUES (e.g. C=-1) are checked by sklearn here, at fit time.
        pipeline.fit(X_train, y_train)
    except (ValueError, TypeError) as e:
        raise InvalidHyperparametersError(str(e)) from e
    return pipeline


def evaluate_model(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Accuracy and F1 (for the churn=1 class) on the test set."""
    y_pred = pipeline.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }


def prepare_model_input(pipeline: Pipeline, records: list[dict[str, Any]]) -> pd.DataFrame:
    """Build the DataFrame for prediction with exactly the columns the model was trained on.

    pipeline.feature_names_in_ is remembered by sklearn at fit time, so it describes
    the saved model itself, not what the current code thinks the features are.
    """
    expected = list(pipeline.feature_names_in_)
    X = pd.DataFrame(records)
    missing = [col for col in expected if col not in X.columns]
    if missing:
        raise FeatureMismatchError(
            f"The saved model expects features {missing} that the request does not provide. "
            "Retrain the model with POST /model/train."
        )
    return X[expected]  # same set and same order as during training


def known_categories(pipeline: Pipeline) -> dict[str, list[Any]]:
    """Categories the fitted OneHotEncoder saw in training, per categorical feature."""
    preprocessor = pipeline.named_steps["preprocessor"]
    # transformers_ is the fitted version of the (name, transformer, columns) list
    columns = next(cols for name, _, cols in preprocessor.transformers_ if name == "cat")
    encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    # .tolist() turns numpy values (np.int64, np.str_) into plain Python ones for JSON
    return {col: cats.tolist() for col, cats in zip(columns, encoder.categories_)}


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
    model_type: str,
    hyperparameters: dict[str, Any],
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
        "model_type": model_type,
        "hyperparameters": hyperparameters,
        "sklearn_version": sklearn.__version__,
    }
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, tmp_path)
        os.replace(tmp_path, path)  # atomic rename: old file is swapped only after a full write
    except OSError as e:
        tmp_path.unlink(missing_ok=True)
        # the path and the OS error go to the log, the client gets a short message
        logger.error("Could not save the model to %s: %s", path, e)
        raise ModelSaveError("Could not save the model to disk") from e
    return bundle


def load_churn_model(path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any] | None:
    """Load a saved model bundle. Returns None if there is no saved model yet.

    Only load files this service created itself: joblib/pickle files can run code on load.
    """
    path = Path(path)
    if not path.is_file():
        return None
    bundle = joblib.load(path)
    required = {"pipeline", "trained_at", "metrics", "model_type", "hyperparameters", "sklearn_version"}
    missing = required - set(bundle)
    if missing:
        raise ValueError(f"Model file {path} is missing keys: {sorted(missing)}")
    return bundle
