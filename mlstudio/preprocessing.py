"""Leakage-safe preprocessing built on scikit-learn Pipelines / ColumnTransformer.

All statistics (imputation values, scaling parameters, category lists) are learned
inside a Pipeline that is only ever fitted on the training split.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

from .data_manager import is_numeric_col

NUMERIC_IMPUTERS = ("mean", "median", "most_frequent", "constant")
CATEGORICAL_IMPUTERS = ("most_frequent", "constant")
SCALERS = {
    "standard": ("StandardScaler", StandardScaler),
    "minmax": ("MinMaxScaler", MinMaxScaler),
    "robust": ("RobustScaler", RobustScaler),
    "none": ("No scaling", None),
}
ENCODINGS = ("onehot", "ordinal")
MAX_CLASSES = 50


class ConfigError(ValueError):
    """User-facing configuration problem."""


@dataclass
class PreprocessConfig:
    target: Optional[str] = None
    problem_type: str = "classification"
    features: list = field(default_factory=list)
    numeric_features: list = field(default_factory=list)
    categorical_features: list = field(default_factory=list)
    numeric_imputer: str = "median"
    categorical_imputer: str = "most_frequent"
    numeric_fill_value: float = 0.0
    categorical_fill_value: str = "missing"
    drop_missing_rows: bool = False
    encoding: str = "onehot"
    ordinal_orders: dict = field(default_factory=dict)
    scaler: str = "standard"
    max_onehot_categories: int = 30

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PreprocessConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


# ---------------------------------------------------------------- feature detection
def detect_feature_types(df: pd.DataFrame, columns, force_numeric=(), force_categorical=()):
    numeric, categorical = [], []
    for col in columns:
        if col in force_categorical:
            categorical.append(col)
        elif col in force_numeric:
            numeric.append(col)
        elif is_numeric_col(df[col]):
            numeric.append(col)
        else:
            categorical.append(col)
    return numeric, categorical


def suggest_problem_type(series: pd.Series) -> str:
    if not is_numeric_col(series):
        return "classification"
    nunique = series.nunique(dropna=True)
    if nunique <= 10 or (nunique <= 20 and nunique / max(len(series), 1) < 0.05):
        if (series.dropna() % 1 == 0).all():
            return "classification"
    return "regression"


def suggest_exclusions(df: pd.DataFrame, target: Optional[str] = None) -> dict:
    """Return {column: reason} for columns that are probably unsuitable as features."""
    out, n = {}, len(df)
    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        nunique = s.nunique(dropna=True)
        if s.isna().all():
            out[col] = "all values missing"
        elif nunique <= 1:
            out[col] = "constant column"
        elif re.search(r"(^|_)id$|^id($|_)|uuid|^index$", col.lower()) and nunique >= 0.9 * n:
            out[col] = "looks like an identifier"
        elif not is_numeric_col(s) and n > 20 and nunique > 0.9 * n:
            out[col] = "almost every value is unique (identifier or free text)"
        elif not is_numeric_col(s) and nunique > 100 and nunique > 0.5 * n:
            out[col] = "very high cardinality"
    return out


# ------------------------------------------------------------------------ validation
def validate_config(df: pd.DataFrame, cfg: PreprocessConfig):
    """Return (errors, warnings). Errors must block training."""
    errors, warnings = [], []
    if not cfg.target:
        errors.append("Choose a target variable.")
        return errors, warnings
    if cfg.target not in df.columns:
        errors.append(f"Target '{cfg.target}' is not in the dataset.")
        return errors, warnings
    if cfg.problem_type not in ("classification", "regression"):
        errors.append("Problem type must be classification or regression.")
    if not cfg.features:
        errors.append("Select at least one input feature.")
    if cfg.target in cfg.features:
        errors.append("The target cannot also be an input feature (that would be data leakage).")
    missing_cols = [c for c in cfg.features if c not in df.columns]
    if missing_cols:
        errors.append(f"Features not found in dataset: {', '.join(missing_cols)}.")
    if set(cfg.numeric_features) | set(cfg.categorical_features) != set(cfg.features):
        errors.append("Every selected feature must be assigned a numeric or categorical type.")
    if errors:
        return errors, warnings

    target = df[cfg.target]
    valid_target = target.dropna()
    if len(valid_target) < len(target):
        warnings.append(f"{len(target) - len(valid_target)} row(s) with a missing target will be dropped.")
    if len(valid_target) < 10:
        errors.append("Fewer than 10 rows have a target value; training is not possible.")
        return errors, warnings

    if cfg.problem_type == "regression":
        if not is_numeric_col(target):
            errors.append(f"Regression needs a numeric target, but '{cfg.target}' is not numeric.")
        elif valid_target.nunique() < 2:
            errors.append("The regression target is constant.")
        elif np.isinf(valid_target.astype(float)).any():
            warnings.append("Target contains infinite values; those rows will be dropped.")
    else:
        n_classes = valid_target.nunique()
        if n_classes < 2:
            errors.append("The classification target has only one class.")
        elif n_classes > MAX_CLASSES:
            errors.append(
                f"The target has {n_classes} distinct values - too many for classification. "
                "Choose regression or a different target."
            )
        elif n_classes > 20:
            warnings.append(f"The target has {n_classes} classes; metrics will be noisy.")
        counts = valid_target.value_counts()
        if counts.min() < 2:
            errors.append("Each class needs at least two examples. A class with only one row cannot be reliably split.")
        elif counts.min() < 5:
            warnings.append("Some classes have fewer than 5 samples; results may be unstable.")

    for col in cfg.features:
        s = df[col]
        if s.isna().all():
            errors.append(f"Feature '{col}' is entirely missing.")
        elif s.nunique(dropna=True) <= 1:
            warnings.append(f"Feature '{col}' is constant and will not help the model.")
    for col in cfg.categorical_features:
        n_unique = df[col].nunique(dropna=True)
        if n_unique > cfg.max_onehot_categories and cfg.encoding == "onehot":
            warnings.append(
                f"'{col}' has {n_unique} categories; rare ones are grouped (limit {cfg.max_onehot_categories})."
            )
    for col in cfg.numeric_features:
        if not is_numeric_col(df[col]):
            converted = pd.to_numeric(df[col], errors="coerce")
            bad = int(converted.isna().sum() - df[col].isna().sum())
            if bad > 0.2 * max(len(df), 1):
                errors.append(f"'{col}' is forced to numeric but {bad} values are not numbers.")
            elif bad > 0:
                warnings.append(f"'{col}': {bad} non-numeric value(s) will be treated as missing.")
    if cfg.encoding == "ordinal":
        for col in cfg.categorical_features:
            if not cfg.ordinal_orders.get(col):
                warnings.append(f"No order defined for '{col}'; alphabetical order will be used.")
    if cfg.encoding not in ENCODINGS:
        errors.append(f"Unknown encoding '{cfg.encoding}'.")
    if cfg.scaler not in SCALERS:
        errors.append(f"Unknown scaler '{cfg.scaler}'.")
    if cfg.numeric_imputer not in NUMERIC_IMPUTERS or cfg.categorical_imputer not in CATEGORICAL_IMPUTERS:
        errors.append("Unknown imputation strategy.")
    if cfg.numeric_imputer == "constant" and not _is_number(cfg.numeric_fill_value):
        errors.append("The constant fill value for numeric columns must be a number.")
    return errors, warnings


def _is_number(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


# ----------------------------------------------------------------- data preparation
def coerce_features(X: pd.DataFrame, cfg: PreprocessConfig):
    """Enforce declared types. Returns (X, {column: n_values_that_became_missing})."""
    X = X.copy()
    coerced = {}
    for col in cfg.numeric_features:
        before = X[col].isna()
        converted = pd.to_numeric(X[col], errors="coerce")
        converted = converted.replace([np.inf, -np.inf], np.nan)
        newly_missing = int((converted.isna() & ~before).sum())
        if newly_missing:
            coerced[col] = newly_missing
        X[col] = converted.astype(float)
    for col in cfg.categorical_features:
        s = X[col]
        X[col] = s.astype(object).where(s.isna(), s.astype(str))
    return X, coerced


def _prepare_target(y: pd.Series, problem_type: str) -> pd.Series:
    if problem_type == "regression":
        return pd.to_numeric(y, errors="coerce").astype(float)
    if pd.api.types.is_bool_dtype(y):
        return y.astype(str)
    if pd.api.types.is_numeric_dtype(y):
        if (y.dropna() % 1 == 0).all():
            return y.astype(int)
        return y.astype(float)
    return y.astype(str)


def prepare_xy(df: pd.DataFrame, cfg: PreprocessConfig):
    """Select columns, drop unusable rows, coerce types. Does not learn anything from data."""
    notes = []
    data = df[list(cfg.features) + [cfg.target]].copy()
    target = data[cfg.target]
    if cfg.problem_type == "regression":
        target = pd.to_numeric(target, errors="coerce").replace([np.inf, -np.inf], np.nan)
    bad = target.isna()
    if bad.any():
        notes.append(f"Dropped {int(bad.sum())} row(s) with a missing target.")
    data = data.loc[~bad].copy()
    X, coerced = coerce_features(data[list(cfg.features)], cfg)
    for col, count in coerced.items():
        notes.append(f"{count} non-numeric value(s) in '{col}' were treated as missing.")
    if cfg.drop_missing_rows:
        keep = ~X.isna().any(axis=1)
        if (~keep).any():
            notes.append(f"Dropped {int((~keep).sum())} row(s) with missing feature values (row-removal mode).")
        X = X.loc[keep]
        data = data.loc[keep]
    y = _prepare_target(data[cfg.target], cfg.problem_type)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    if len(X) < 10:
        raise ConfigError("Fewer than 10 usable rows remain after cleaning.")
    return X, y, notes


def split_data(X, y, problem_type: str, test_size: float = 0.2, random_state: int = 42):
    """Single consistent train/test split (stratified for classification when possible)."""
    if not 0.05 <= test_size <= 0.5:
        raise ConfigError("Test size must be between 5% and 50%.")
    notes, stratify = [], None
    n_test = math.ceil(test_size * len(y))
    if problem_type == "classification":
        counts = y.value_counts()
        n_classes = len(counts)
        if counts.min() >= 2 and n_test >= n_classes and (len(y) - n_test) >= n_classes:
            stratify = y
        else:
            notes.append("A stratified split was not possible (rare classes); a plain random split was used.")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
    return X_tr, X_te, y_tr, y_te, notes


# --------------------------------------------------------------------- the pipeline
def resolve_ordinal_categories(cfg: PreprocessConfig, X_train: pd.DataFrame) -> list:
    """Category lists for OrdinalEncoder: user order first, unseen training values appended."""
    result = []
    for col in cfg.categorical_features:
        observed = sorted(X_train[col].dropna().astype(str).unique().tolist())
        order = [str(v) for v in cfg.ordinal_orders.get(col, []) if str(v) != ""]
        seen, categories = set(), []
        for value in order + observed:
            if value not in seen:
                categories.append(value)
                seen.add(value)
        if cfg.categorical_imputer == "constant" and cfg.categorical_fill_value not in seen:
            categories.append(str(cfg.categorical_fill_value))
        result.append(categories)
    return result


def build_preprocessor(cfg: PreprocessConfig, X_train: pd.DataFrame) -> ColumnTransformer:
    """Unfitted ColumnTransformer. X_train is only used to derive *default* category order."""
    num_steps = []
    if not cfg.drop_missing_rows:
        kwargs = {"strategy": cfg.numeric_imputer, "keep_empty_features": True}
        if cfg.numeric_imputer == "constant":
            kwargs["fill_value"] = float(cfg.numeric_fill_value)
        num_steps.append(("imputer", SimpleImputer(**kwargs)))
    scaler_cls = SCALERS[cfg.scaler][1]
    if scaler_cls is not None:
        num_steps.append(("scaler", scaler_cls()))

    cat_steps = []
    if not cfg.drop_missing_rows:
        kwargs = {"strategy": cfg.categorical_imputer, "keep_empty_features": True}
        if cfg.categorical_imputer == "constant":
            kwargs["fill_value"] = str(cfg.categorical_fill_value)
        cat_steps.append(("imputer", SimpleImputer(**kwargs)))
    if cfg.encoding == "onehot":
        cat_steps.append(
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                    max_categories=max(int(cfg.max_onehot_categories), 2),
                ),
            )
        )
    else:
        cat_steps.append(
            (
                "encoder",
                OrdinalEncoder(
                    categories=(resolve_ordinal_categories(cfg, X_train) if cfg.ordinal_orders else "auto"),
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            )
        )

    transformers = []
    if cfg.numeric_features:
        transformers.append(("num", Pipeline(num_steps) if num_steps else "passthrough", list(cfg.numeric_features)))
    if cfg.categorical_features:
        transformers.append(("cat", Pipeline(cat_steps), list(cfg.categorical_features)))
    if not transformers:
        raise ConfigError("No usable features were selected.")
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def build_pipeline(cfg: PreprocessConfig, X_train: pd.DataFrame, estimator) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor(cfg, X_train)), ("model", estimator)])


def preview_transformed(df: pd.DataFrame, cfg: PreprocessConfig, test_size=0.2, random_state=42, n_rows=15):
    """Fit preprocessing on the TRAIN split only and show what the model will see."""
    X, y, notes = prepare_xy(df, cfg)
    X_tr, X_te, y_tr, y_te, split_notes = split_data(X, y, cfg.problem_type, test_size, random_state)
    pre = build_preprocessor(cfg, X_tr).fit(X_tr)
    transformed = pre.transform(X_tr.head(n_rows))
    try:
        names = list(pre.get_feature_names_out())
    except Exception:  # noqa: BLE001
        names = [f"f{i}" for i in range(transformed.shape[1])]
    return pd.DataFrame(transformed, columns=names), pre.transform(X_tr).shape[1], notes + split_notes
