import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Body, FastAPI, Query, Request
from fastapi.responses import JSONResponse
import pandas as pd
from pydantic import Field

from schemas import (
    FeatureVectorChurn,
    DatasetRowChurn,
    DatasetInfo,
    DatasetLoaded,
    ModelStatus,
    PredictionResponseChurn,
    SplitInfo,
    SplitPartInfo,
    TrainMetrics,
)
from dataset import load_dataframe
from errors import DatasetError, DatasetNotLoadedError, ModelNotTrainedError, ServiceError
from utils import FEATURES, prepare_data, split_xy, split_data
from ml_model import (
    evaluate_model,
    load_churn_model,
    predict_churn,
    save_churn_model,
    train_churn_model,
)

MAX_BATCH_SIZE = 1000

logger = logging.getLogger("uvicorn.error")  # shows up in the uvicorn console output


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once on server start: try to load the dataset and the saved model.

    A failure here is logged but never stops the server: both can be loaded later
    via POST /dataset/load and POST /model/train.
    """
    app.state.dataset = None  # DataFrame
    app.state.model = None  # saved bundle: pipeline + trained_at + metrics + sklearn_version

    try:
        app.state.dataset = load_dataframe()
        logger.info("Dataset loaded on startup: %d rows", len(app.state.dataset))
    except DatasetError as e:
        logger.warning("Dataset not loaded on startup: %s", e)

    try:
        app.state.model = load_churn_model()
        if app.state.model is None:
            logger.info("No saved model found, train one with POST /model/train")
        else:
            logger.info("Model loaded on startup, trained at %s", app.state.model["trained_at"])
    except Exception as e:  # corrupted file, incompatible sklearn version, ...
        logger.warning("Saved model could not be loaded: %s: %s", type(e).__name__, e)

    yield  # the server is running while we are here


app = FastAPI(lifespan=lifespan)


@app.exception_handler(ServiceError)
def service_error_handler(request: Request, exc: ServiceError) -> JSONResponse:
    """Turn any ServiceError into a JSON answer with its own status code."""
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


def get_dataset() -> pd.DataFrame:
    """Return the loaded dataset or fail with 409 if it is not loaded yet."""
    if app.state.dataset is None:
        raise DatasetNotLoadedError()
    return app.state.dataset


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "ml churn service is running"}

PREDICT_EXAMPLES = {
    "one_client": {
        "summary": "One client",
        "value": {
            "monthly_fee": 19.99,
            "usage_hours": 20.5,
            "support_requests": 1,
            "account_age_months": 12,
            "failed_payments": 0,
            "region": "europe",
            "device_type": "mobile",
            "payment_method": "card",
            "autopay_enabled": 1,
        },
    },
    "several_clients": {
        "summary": "Several clients (loyal and risky)",
        "value": [
            {
                "monthly_fee": 9.99,
                "usage_hours": 35.0,
                "support_requests": 0,
                "account_age_months": 36,
                "failed_payments": 0,
                "region": "asia",
                "device_type": "mobile",
                "payment_method": "crypto",
                "autopay_enabled": 1,
            },
            {
                "monthly_fee": 29.99,
                "usage_hours": 5.0,
                "support_requests": 4,
                "account_age_months": 1,
                "failed_payments": 3,
                "region": "europe",
                "device_type": "tablet",
                "payment_method": "card",
                "autopay_enabled": 0,
            },
        ],
    },
}

PredictRequest = Annotated[
    FeatureVectorChurn
    | Annotated[list[FeatureVectorChurn], Field(min_length=1, max_length=MAX_BATCH_SIZE)],
    Body(openapi_examples=PREDICT_EXAMPLES),
]


@app.post(
    "/predict",
    response_model=PredictionResponseChurn,
    responses={409: {"description": "Model is not trained yet"}},
)
def predict(data: PredictRequest):
    """Predict churn for one client or a list of clients (up to 1000).

    Always returns `{"predictions": [...]}`, one item per client, in the request order.

    **Note on probabilities:** the model is trained with `class_weight="balanced"`,
    so `probability_churn` is shifted up and is **not** a real-world churn probability.
    Use it to rank clients by risk; `churn` is simply `probability_churn >= 0.5`.
    """
    if app.state.model is None:
        raise ModelNotTrainedError()
    clients = data if isinstance(data, list) else [data]
    X = pd.DataFrame([c.model_dump() for c in clients], columns=FEATURES)
    predictions = predict_churn(app.state.model["pipeline"], X)
    return PredictionResponseChurn(predictions=predictions)


@app.post("/dataset/load", response_model=DatasetLoaded)
def dataset_load():
    df = load_dataframe()  # raises DatasetError if the file is missing, empty or invalid
    app.state.dataset = df  # replaced only on success, a failed load keeps the old dataset
    return DatasetLoaded(message="dataset loaded", n_rows=len(df))


@app.get("/dataset/preview", response_model=list[DatasetRowChurn])
def dataset_preview(n: int = Query(default=5, ge=1, le=100)):
    df = get_dataset()
    return df.head(n).to_dict(orient="records")


@app.get("/dataset/info", response_model=DatasetInfo)
def dataset_info():
    df = get_dataset()
    n_rows, n_columns = df.shape
    return DatasetInfo(
        n_rows=n_rows,
        n_columns=n_columns,
        features=[col for col in df.columns if col != "churn"],
        churn_distribution=df["churn"].value_counts().sort_index().to_dict(),
    )


def split_part_info(y: pd.Series) -> SplitPartInfo:
    return SplitPartInfo(
        size=len(y),
        churn_counts=y.value_counts().sort_index().to_dict(),
        churn_share=y.value_counts(normalize=True).sort_index().round(4).to_dict(),
    )


@app.get("/dataset/split-info", response_model=SplitInfo)
def dataset_split_info():
    _, _, y_train, y_test = prepare_data(get_dataset())
    return SplitInfo(train=split_part_info(y_train), test=split_part_info(y_test))


@app.post("/model/train", response_model=TrainMetrics)
def train_model():
    X, y = split_xy(get_dataset())
    X_train, X_test, y_train, y_test = split_data(X, y)
    pipeline = train_churn_model(X_train, y_train)
    metrics = evaluate_model(pipeline, X_test, y_test)
    # Save first: if saving fails, ModelSaveError -> 500 and the previous model stays in use
    app.state.model = save_churn_model(pipeline, metrics)
    return TrainMetrics(**metrics)


@app.get("/model/status", response_model=ModelStatus)
def model_status():
    bundle = app.state.model
    if bundle is None:
        return ModelStatus(trained=False)
    return ModelStatus(
        trained=True,
        trained_at=bundle["trained_at"],
        metrics=TrainMetrics(**bundle["metrics"]),
    )
