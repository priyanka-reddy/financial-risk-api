from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import ID_COLUMNS, LEAKAGE_COLUMNS, RANDOM_STATE, TARGET

DROP_COLUMNS = ID_COLUMNS + LEAKAGE_COLUMNS + [TARGET]


@dataclass
class FeatureSet:
    """Feature matrix, target, train/test split and column groups."""

    X: pd.DataFrame
    y: pd.Series
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    numeric_cols: list
    categorical_cols: list


def prepare_features(model_df, test_size=0.2, random_state=RANDOM_STATE):
    """Separate features from the target and make a stratified train/test split."""
    X = model_df.drop(columns=DROP_COLUMNS)
    y = model_df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    is_numeric = {col: pd.api.types.is_numeric_dtype(X[col]) for col in X.columns}
    return FeatureSet(
        X=X, y=y,
        X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
        numeric_cols=[col for col, numeric in is_numeric.items() if numeric],
        categorical_cols=[col for col, numeric in is_numeric.items() if not numeric],
    )


def build_preprocessor(numeric_cols, categorical_cols, scale_numeric):
    """Impute (and optionally scale) numeric columns; impute and one-hot encode categoricals.

    Returns a new, unfitted transformer on every call, so models never share fitted state.
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), numeric_cols),
            ("cat", Pipeline(categorical_steps), categorical_cols),
        ],
        verbose_feature_names_out=False,
    )
