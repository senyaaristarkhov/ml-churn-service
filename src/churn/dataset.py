

import csv
import logging
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from errors import DatasetNotFoundError, DatasetValidationError, EmptyDatasetError
from schemas import DatasetRowChurn, FieldError

logger = logging.getLogger("uvicorn.error")

DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[2] / "data" / "churn_dataset.csv"


# Error messages for the client never contain the file path (it is an internal detail
# of the server); the path goes to the server log instead.
def load_rows(path: str | Path = DEFAULT_DATASET_PATH) -> list[DatasetRowChurn]:
    path = Path(path)
    if not path.is_file():
        logger.warning("Dataset file not found: %s", path)
        raise DatasetNotFoundError("Dataset file not found")

    rows: list[DatasetRowChurn] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for line_number, raw in enumerate(reader, start=2):
            try:
                rows.append(DatasetRowChurn(**raw))  # Pydantic validates and converts types
            except ValidationError as e:
                logger.warning("Invalid data on line %d of %s: %s", line_number, path, e)
                raise DatasetValidationError(
                    f"Invalid data on line {line_number} of the dataset",
                    details=[
                        FieldError(field=".".join(map(str, err["loc"])), problem=err["msg"])
                        for err in e.errors()
                    ],
                ) from e

    if not rows:
        logger.warning("Dataset file has no data rows: %s", path)
        raise EmptyDatasetError("Dataset file has no data rows")
    return rows


def rows_to_dataframe(rows: list[DatasetRowChurn]) -> pd.DataFrame:
    return pd.DataFrame([row.model_dump() for row in rows])


def load_dataframe(path: str | Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    return rows_to_dataframe(load_rows(path))
