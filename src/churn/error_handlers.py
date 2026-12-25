"""Global error handlers: every error leaves the API as {"code", "message", "details"}.

Also holds the error examples shown in /docs for /model/train and /predict.
"""

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from errors import ServiceError
from schemas import ErrorResponse, FieldError

logger = logging.getLogger("uvicorn.error")

# /predict accepts an object OR a list. Pydantic tags errors with the union branch name:
# ("body", "StrictFeatureVectorChurn", "region") or ("body", "list[StrictFeatureVectorChurn]", 1, "region")
OBJECT_BRANCH = "StrictFeatureVectorChurn"
LIST_BRANCH = f"list[{OBJECT_BRANCH}]"
UNION_BRANCHES = {OBJECT_BRANCH, LIST_BRANCH}

# Error codes for HTTP errors raised by FastAPI/Starlette itself (unknown URL, wrong method)
HTTP_ERROR_CODES = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}


def error_json(
    status_code: int,
    code: str,
    message: str,
    details: Any = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Build a JSON response in the common error format."""
    body = ErrorResponse(code=code, message=message, details=details)
    return JSONResponse(status_code=status_code, content=body.model_dump(), headers=headers)


# --- 1. Our own errors: dataset, model, prediction --------------------------------------

async def service_error_handler(request: Request, exc: ServiceError) -> JSONResponse:
    logger.warning("%s %s %s -> %s %s", request.method, request.url.path, exc.status_code, exc.code, exc.message)
    return JSONResponse(status_code=exc.status_code, content=exc.to_response().model_dump())


# --- 2. Request validation errors from Pydantic (wrong types, missing/extra fields) --------

def keep_sent_branch(errors: list[dict[str, Any]], body: Any) -> list[dict[str, Any]]:
    """For /predict keep only the errors of the shape the client actually sent.

    Pydantic tries both "object" and "list" and reports why each failed; a client that
    sent one object does not need to hear "this is not a list".
    """
    if isinstance(body, list):
        wanted = LIST_BRANCH
    elif isinstance(body, dict):
        wanted = OBJECT_BRANCH
    else:
        return errors  # neither shape: both explanations are useful
    kept = [
        e for e in errors
        if len(e["loc"]) < 2 or e["loc"][1] not in UNION_BRANCHES or e["loc"][1] == wanted
    ]
    return kept or errors


def field_name(error: dict[str, Any]) -> str:
    """("body", "list[...]", 1, "region") -> "1.region"; ("body", "model_type") -> "model_type"."""
    if error["type"] == "json_invalid":
        return "body"  # the loc of a JSON syntax error is a character position, not a field
    parts = [p for p in error["loc"] if p != "body" and p not in UNION_BRANCHES]
    return ".".join(map(str, parts)) or "body"


def problem_text(error: dict[str, Any]) -> str:
    if error["type"] == "json_invalid":
        return f"Invalid JSON: {error.get('ctx', {}).get('error', error['msg'])}"
    return error["msg"]


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = keep_sent_branch(exc.errors(), exc.body)
    details = [FieldError(field=field_name(e), problem=problem_text(e)) for e in errors]

    # A short summary for the "wrong number of features" case: which fields are missing / extra
    missing = [d.field for d, e in zip(details, errors) if e["type"] == "missing"]
    extra = [d.field for d, e in zip(details, errors) if e["type"] == "extra_forbidden"]
    if missing == ["body"]:
        message = "Request body is required"
    else:
        summary = []
        if missing:
            summary.append("missing fields: " + ", ".join(missing))
        if extra:
            summary.append("unexpected fields: " + ", ".join(extra))
        message = "Request data is invalid" + (f" ({'; '.join(summary)})" if summary else "")

    return error_json(422, "VALIDATION_ERROR", message, details)


# --- 3. HTTP errors: unknown URL (404), wrong method (405), raise HTTPException(...) ------
# Registered for Starlette's HTTPException: FastAPI's HTTPException is a subclass of it,
# and the router's own 404/405 are raised as Starlette's, so this catches both.

async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    code = HTTP_ERROR_CODES.get(exc.status_code, "HTTP_ERROR")
    # headers matter: e.g. 405 carries "Allow: GET" telling which methods are allowed
    return error_json(exc.status_code, code, str(exc.detail), headers=getattr(exc, "headers", None))


# --- 4. Anything else: a bug. No internals to the client, details only in the server log --

async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
    # The full traceback is printed by uvicorn right after this ("Exception in ASGI application")
    logger.error("Unexpected %s on %s %s", type(exc).__name__, request.method, request.url.path)
    return error_json(500, "INTERNAL_ERROR", "Internal server error")


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ServiceError, service_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_error_handler)
    app.add_exception_handler(Exception, unexpected_error_handler)


# --- Error examples for /docs ---------------------------------------------------------

def _example(summary: str, code: str, message: str, details: Any = None) -> dict[str, Any]:
    return {"summary": summary, "value": {"code": code, "message": message, "details": details}}


def _response(description: str, **examples: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": ErrorResponse,
        "description": description,
        "content": {"application/json": {"examples": examples}},
    }


INTERNAL_ERROR_RESPONSE = {
    500: _response(
        "Unexpected server error",
        internal=_example("Unexpected error", "INTERNAL_ERROR", "Internal server error"),
    )
}

VALIDATION_ERROR_RESPONSE = {
    422: {"model": ErrorResponse, "description": "Request data is invalid (code VALIDATION_ERROR)"}
}

PREDICT_ERROR_RESPONSES = {
    409: _response(
        "No usable model",
        model_not_trained=_example(
            "Model is not trained", "MODEL_NOT_TRAINED",
            "Model is not trained. Call POST /model/train first.",
        ),
        feature_mismatch=_example(
            "Model expects other features", "FEATURE_MISMATCH",
            "The saved model expects features ['discount'] that the request does not provide. "
            "Retrain the model with POST /model/train.",
        ),
    ),
    422: _response(
        "Invalid client data",
        missing_field=_example(
            "Wrong number of features: a field is missing", "VALIDATION_ERROR",
            "Request data is invalid (missing fields: region)",
            [{"field": "region", "problem": "Field required"}],
        ),
        extra_field=_example(
            "Wrong number of features: an unknown field", "VALIDATION_ERROR",
            "Request data is invalid (unexpected fields: discount)",
            [{"field": "discount", "problem": "Extra inputs are not permitted"}],
        ),
        wrong_type=_example(
            "Wrong value type", "VALIDATION_ERROR",
            "Request data is invalid",
            [{"field": "monthly_fee", "problem": "Input should be a valid number, unable to parse string as a number"}],
        ),
        in_list=_example(
            "Problem in the 2nd client of a list", "VALIDATION_ERROR",
            "Request data is invalid",
            [{"field": "1.autopay_enabled", "problem": "Input should be less than or equal to 1"}],
        ),
    ),
}

TRAIN_ERROR_RESPONSES = {
    409: _response(
        "Dataset is not loaded",
        dataset_not_loaded=_example(
            "Dataset is not loaded", "DATASET_NOT_LOADED",
            "Dataset is not loaded. Call POST /dataset/load first.",
        ),
    ),
    422: _response(
        "Invalid config or not enough data",
        unknown_model_type=_example(
            "Unknown model_type", "VALIDATION_ERROR",
            "Request data is invalid",
            [{"field": "model_type", "problem": "Input should be 'logreg' or 'random_forest'"}],
        ),
        invalid_hyperparameter_name=_example(
            "Unknown hyperparameter", "INVALID_HYPERPARAMETERS",
            "Invalid parameter 'foo' for estimator LogisticRegression(class_weight='balanced', "
            "max_iter=1000). Valid parameters are: ['C', 'alpha', 'class_weight', ...].",
        ),
        invalid_hyperparameter_value=_example(
            "Invalid hyperparameter value", "INVALID_HYPERPARAMETERS",
            "The 'n_estimators' parameter of RandomForestClassifier must be an int in the range "
            "[1, inf). Got 'many' instead.",
        ),
        insufficient_data=_example(
            "Only one churn class in the data", "INSUFFICIENT_DATA",
            "Need both churn classes (0 and 1) to train, got only: [0]",
        ),
    ),
    500: _response(
        "Server-side failure",
        save_failed=_example("Model could not be saved", "MODEL_SAVE_FAILED", "Could not save the model to disk"),
        internal=_example("Unexpected error", "INTERNAL_ERROR", "Internal server error"),
    ),
}
