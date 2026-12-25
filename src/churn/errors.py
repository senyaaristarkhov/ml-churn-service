"""Service errors. Each one carries the HTTP status code and the error code to answer with."""

from typing import Any

from schemas import ErrorResponse


class ServiceError(Exception):
    """Base class for all errors the API turns into a JSON answer."""

    status_code = 500
    code = "INTERNAL_ERROR"

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(message)  # keeps str(error) == message, e.g. for logs
        self.message = message
        self.details = details

    def to_response(self) -> ErrorResponse:
        """The body of the JSON answer: {"code": ..., "message": ..., "details": ...}."""
        return ErrorResponse(code=self.code, message=self.message, details=self.details)


class DatasetError(ServiceError):
    """Base class for all dataset problems."""

    status_code = 422
    code = "DATASET_ERROR"


class DatasetNotLoadedError(DatasetError):
    """The dataset has not been loaded into memory yet (POST /dataset/load)."""

    status_code = 409
    code = "DATASET_NOT_LOADED"

    def __init__(self) -> None:
        super().__init__("Dataset is not loaded. Call POST /dataset/load first.")


class DatasetNotFoundError(DatasetError):
    """The CSV file does not exist."""

    status_code = 404
    code = "DATASET_NOT_FOUND"


class EmptyDatasetError(DatasetError):
    """The CSV file has no data rows."""

    code = "DATASET_EMPTY"


class DatasetValidationError(DatasetError):
    """A row of the CSV does not match DatasetRowChurn."""

    code = "DATASET_INVALID"


class InsufficientDataError(DatasetError):
    """There is not enough data to split into train/test or to train a model."""

    code = "INSUFFICIENT_DATA"


class ModelNotTrainedError(ServiceError):
    """There is no trained model yet (POST /model/train)."""

    status_code = 409
    code = "MODEL_NOT_TRAINED"

    def __init__(self) -> None:
        super().__init__("Model is not trained. Call POST /model/train first.")


class FeatureMismatchError(ServiceError):
    """The saved model expects features the current request schema does not provide."""

    status_code = 409
    code = "FEATURE_MISMATCH"


class InvalidHyperparametersError(ServiceError):
    """sklearn rejected the hyperparameters (unknown name or invalid value)."""

    status_code = 422
    code = "INVALID_HYPERPARAMETERS"


class ModelSaveError(ServiceError):
    """The trained model could not be written to disk."""

    status_code = 500
    code = "MODEL_SAVE_FAILED"
