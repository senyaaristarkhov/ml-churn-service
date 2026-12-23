"""Service errors. Each one carries the HTTP status code to answer with."""


class ServiceError(Exception):
    """Base class for all errors the API turns into a JSON answer."""

    status_code = 500


class DatasetError(ServiceError):
    """Base class for all dataset problems."""

    status_code = 422


class DatasetNotLoadedError(DatasetError):
    """The dataset has not been loaded into memory yet (POST /dataset/load)."""

    status_code = 409

    def __init__(self) -> None:
        super().__init__("Dataset is not loaded. Call POST /dataset/load first.")


class DatasetNotFoundError(DatasetError):
    """The CSV file does not exist."""

    status_code = 404


class EmptyDatasetError(DatasetError):
    """The CSV file has no data rows."""


class DatasetValidationError(DatasetError):
    """A row of the CSV does not match DatasetRowChurn."""


class InsufficientDataError(DatasetError):
    """There is not enough data to split into train/test or to train a model."""


class ModelNotTrainedError(ServiceError):
    """There is no trained model yet (POST /model/train)."""

    status_code = 409

    def __init__(self) -> None:
        super().__init__("Model is not trained. Call POST /model/train first.")


class ModelSaveError(ServiceError):
    """The trained model could not be written to disk."""

    status_code = 500
