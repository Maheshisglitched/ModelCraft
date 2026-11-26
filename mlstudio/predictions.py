"""Single and batch prediction using a trained pipeline (never refits anything)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .preprocessing import coerce_features


class PredictionError(ValueError):
    """User-facing prediction problem."""


def validate_single(tm, values: dict):
    """Return (errors, warnings) for one set of raw inputs."""
    errors, warnings = [], []
    for col in tm.config.features:
        schema = tm.feature_schema[col]
        value = values.get(col)
        if schema["kind"] == "numeric":
            try:
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError
            except (TypeError, ValueError):
                errors.append(f"'{col}' needs a finite number.")
                continue
            span = schema["max"] - schema["min"]
            if number < schema["min"] - 0.5 * span or number > schema["max"] + 0.5 * span:
                warnings.append(
                    f"'{col}' = {number:g} is far outside the training range "
                    f"({schema['min']:g} to {schema['max']:g}); the prediction may be unreliable."
                )
        else:
            if value is None or str(value).strip() == "":
                errors.append(f"'{col}' needs a value.")
            elif schema["n_unique"] <= len(schema["categories"]) and str(value) not in schema["categories"]:
                warnings.append(f"'{col}' = '{value}' was not seen during training.")
    return errors, warnings


def predict_single(tm, values: dict) -> dict:
    errors, warnings = validate_single(tm, values)
    if errors:
        raise PredictionError(" ".join(errors))
    frame = pd.DataFrame([{c: values[c] for c in tm.config.features}])
    frame, _ = coerce_features(frame, tm.config)
    prediction = tm.pipeline.predict(frame)[0]
    probabilities = None
    if tm.problem_type == "classification" and hasattr(tm.pipeline, "predict_proba"):
        try:
            proba = tm.pipeline.predict_proba(frame)[0]
            probabilities = {str(c): float(p) for c, p in zip(tm.pipeline.classes_, proba)}
        except Exception:  # noqa: BLE001
            probabilities = None
    if isinstance(prediction, (np.generic,)):
        prediction = prediction.item()
    return {"prediction": prediction, "probabilities": probabilities, "warnings": warnings}


def predict_batch(tm, df: pd.DataFrame):
    """Predict every valid row. Returns (result_df, report). Invalid rows are kept and labelled."""
    required = list(tm.config.features)
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise PredictionError(
            "The file is missing required column(s): " + ", ".join(missing_cols)
            + ". Required columns: " + ", ".join(required) + "."
        )
    if len(df) == 0:
        raise PredictionError("The prediction file has no rows.")
    raw = df.reset_index(drop=True)
    X_raw = raw[required]
    X, _ = coerce_features(X_raw, tm.config)

    status = pd.Series("ok", index=raw.index, dtype=object)
    for col in tm.config.numeric_features:
        bad = X[col].isna() & X_raw[col].notna()
        status[bad & (status == "ok")] = f"skipped: non-numeric value in '{col}'"
    if tm.config.drop_missing_rows:
        gaps = X.isna().any(axis=1)
        status[gaps & (status == "ok")] = "skipped: missing value (model trained with row removal)"
    valid = status == "ok"
    imputed_rows = int((X.loc[valid].isna().any(axis=1)).sum()) if not tm.config.drop_missing_rows else 0

    unseen = {}
    for col in tm.config.categorical_features:
        schema = tm.feature_schema[col]
        if schema["n_unique"] > len(schema["categories"]):
            continue
        known = set(schema["categories"])
        count = int((X.loc[valid, col].notna() & ~X.loc[valid, col].isin(known)).sum())
        if count:
            unseen[col] = count

    result = raw.copy()
    result["prediction"] = None
    if not valid.any():
        raise PredictionError("No valid rows to predict. " + status.iloc[0])
    X_valid = X.loc[valid]
    preds = tm.pipeline.predict(X_valid)
    result.loc[valid, "prediction"] = list(preds)
    if tm.problem_type == "classification" and hasattr(tm.pipeline, "predict_proba"):
        try:
            proba = tm.pipeline.predict_proba(X_valid)
            for i, cls in enumerate(tm.pipeline.classes_):
                result[f"probability_{cls}"] = np.nan
                result.loc[valid, f"probability_{cls}"] = proba[:, i]
        except Exception:  # noqa: BLE001
            pass
    result["prediction_status"] = status
    report = {
        "rows": len(raw),
        "predicted": int(valid.sum()),
        "skipped": int((~valid).sum()),
        "rows_with_imputed_values": imputed_rows,
        "unseen_categories": unseen,
        "extra_columns_ignored": [c for c in raw.columns if c not in required],
    }
    return result, report
