

import csv
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from errors import DatasetNotFoundError, DatasetValidationError, EmptyDatasetError
from schemas import DatasetRowChurn


DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[2] / "data" / "churn_dataset.csv"


def load_rows(path: str | Path = DEFAULT_DATASET_PATH) -> list[DatasetRowChurn]:
    path = Path(path)
    if not path.is_file():
        raise DatasetNotFoundError(f"Dataset file not found: {path}")

    rows: list[DatasetRowChurn] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f) 
        for line_number, raw in enumerate(reader, start=2):
            try:
                rows.append(DatasetRowChurn(**raw))  # Pydantic validates and converts types
            except ValidationError as e:
                raise DatasetValidationError(
                    f"Invalid data on line {line_number} of {path}:\n{e}"
                ) from e

    if not rows:
        raise EmptyDatasetError(f"Dataset file has no data rows: {path}")
    return rows


def rows_to_dataframe(rows: list[DatasetRowChurn]) -> pd.DataFrame:
    return pd.DataFrame([row.model_dump() for row in rows])


def load_dataframe(path: str | Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    return rows_to_dataframe(load_rows(path))
