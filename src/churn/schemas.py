from datetime import datetime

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


class TrainMetrics(BaseModel):
    accuracy: float
    f1: float


class ModelStatus(BaseModel):
    trained: bool
    trained_at: datetime | None = None
    metrics: TrainMetrics | None = None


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