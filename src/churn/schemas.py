from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class FeatureVectorChurn(BaseModel):
    monthly_fee: float = Field(ge=0)
    usage_hours: float = Field(ge=0)
    support_requests: int = Field(ge=0)
    account_age_months: int = Field(ge=0)
    failed_payments: int = Field(ge=0)
    region: str
    device_type: str
    payment_method: str
    # 0/1 flag. Not Literal[0, 1]: Literal rejects the string "1" that comes from the CSV
    autopay_enabled: int = Field(ge=0, le=1)

class FieldError(BaseModel):
    """One problem with one field of the request."""

    field: str = Field(description="Where the problem is, e.g. 'region' or '1.monthly_fee'")
    problem: str = Field(description="What is wrong, in plain words")


class ErrorResponse(BaseModel):
    """Common format of every error the API returns."""

    code: str = Field(description="Machine-readable error code, e.g. MODEL_NOT_TRAINED")
    message: str = Field(description="Human-readable explanation")
    details: list[FieldError] | dict[str, Any] | None = Field(
        default=None,
        description="Extra information: a list of field problems, a dict, or null",
    )


class StrictFeatureVectorChurn(FeatureVectorChurn):
    """FeatureVectorChurn for API requests: unknown fields are rejected with 422.

    Kept separate from FeatureVectorChurn so DatasetRowChurn (CSV rows) stays tolerant.
    """

    model_config = ConfigDict(extra="forbid")


class DatasetRowChurn(FeatureVectorChurn):
    churn: int


class DatasetInfo(BaseModel):
    n_rows: int
    n_columns: int
    features: list[str]
    churn_distribution: dict[int, int]


class SplitPartInfo(BaseModel):
    size: int
    churn_counts: dict[int, int]
    churn_share: dict[int, float]


class SplitInfo(BaseModel):
    train: SplitPartInfo
    test: SplitPartInfo


class DatasetLoaded(BaseModel):
    message: str
    n_rows: int


class TrainingConfigChurn(BaseModel):
    """Which model to train and with which hyperparameters."""

    model_type: Literal["logreg", "random_forest"] = Field(
        default="logreg",
        description="logreg = LogisticRegression, random_forest = RandomForestClassifier",
    )
    hyperparameters: dict[str, Any] = Field(
        default_factory=dict,
        description="Passed to the sklearn model, override its defaults, e.g. {\"alpha\": 2.0}",
    )


class TrainMetrics(BaseModel):
    accuracy: float
    f1: float


class ModelStatus(BaseModel):
    trained: bool
    trained_at: datetime | None = None
    model_type: str | None = None
    hyperparameters: dict[str, Any] | None = None
    metrics: TrainMetrics | None = None


class FeatureSchema(BaseModel):
    """Description of one input feature for clients of the API."""

    name: str
    type: str = Field(description="JSON type: number, integer or string")
    kind: Literal["numeric", "categorical"]
    minimum: float | None = None
    maximum: float | None = None
    known_values: list[Any] | None = Field(
        default=None,
        description="Categories seen in training (only when a model is trained). "
        "Other values are accepted but the model knows nothing about them.",
    )


class ModelSchema(BaseModel):
    """Answer of GET /model/schema."""

    target: str
    model_trained: bool
    features: list[FeatureSchema]


class PredictionChurn(BaseModel):
    """Prediction for one client."""

    churn: int = Field(description="Predicted class: 1 = will churn, 0 = will stay")
    probability_no_churn: float = Field(description="Model score for class 0")
    probability_churn: float = Field(description="Model score for class 1")


class PredictionResponseChurn(BaseModel):
    """Answer of POST /predict: one prediction per client, in the same order as the request."""

    predictions: list[PredictionChurn]

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "predictions": [
                        {"churn": 0, "probability_no_churn": 0.81, "probability_churn": 0.19},
                        {"churn": 1, "probability_no_churn": 0.22, "probability_churn": 0.78},
                    ]
                }
            ]
        }
    )