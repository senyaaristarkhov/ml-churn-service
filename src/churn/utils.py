"""Data preparation for the churn model."""

import pandas as pd
from sklearn.model_selection import train_test_split

from errors import InsufficientDataError

TARGET = "churn"

# Numeric features: quantities where arithmetic makes sense
NUMERIC_FEATURES = [
    "monthly_fee",
    "usage_hours",
    "support_requests",
    "account_age_months",
    "failed_payments",
]

# Categorical features: values are labels (groups), not quantities.
# autopay_enabled is stored as 0/1 but means yes/no, so it is categorical too.
CATEGORICAL_FEATURES = [
    "region",
    "device_type",
    "payment_method",
    "autopay_enabled",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix X from target y."""
    return df[FEATURES], df[TARGET]


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split into train and test, keeping the churn class ratio the same in both (stratify)."""
    if y.nunique() < 2:
        raise InsufficientDataError(
            f"Need both churn classes (0 and 1) to train, got only: {sorted(y.unique().tolist())}"
        )
    try:
        return train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
    except ValueError as e:  # e.g. too few rows of a class for a stratified split
        raise InsufficientDataError(f"Not enough data to split into train/test: {e}") from e


def fill_missing(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill missing values using statistics computed on train only (no data leakage).

    Numeric columns get the train median, categorical columns the train most frequent value.
    """
    fill_values = {col: X_train[col].median() for col in NUMERIC_FEATURES}
    fill_values |= {col: X_train[col].mode()[0] for col in CATEGORICAL_FEATURES}
    # fillna returns new DataFrames, the originals are not modified
    return X_train.fillna(fill_values), X_test.fillna(fill_values)


def class_distribution(y_train: pd.Series, y_test: pd.Series) -> pd.DataFrame:
    """Share of each churn class in train and test, to check that they match."""
    return pd.DataFrame(
        {
            "train": y_train.value_counts(normalize=True),
            "test": y_test.value_counts(normalize=True),
        }
    ).sort_index()


def prepare_data(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Full pipeline: X/y -> train/test split -> fill missing values (fitted on train)."""
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size, random_state)
    X_train, X_test = fill_missing(X_train, X_test)
    return X_train, X_test, y_train, y_test


def split_features(X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split X into numeric and categorical parts."""
    return X[NUMERIC_FEATURES], X[CATEGORICAL_FEATURES]
