"""Dataset loading, validation, profiling, cleaning and rule-based insights."""
from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

DEFAULT_MAX_UPLOAD_MB = 50
SUPPORTED_EXTENSIONS = (".csv", ".tsv", ".txt", ".xlsx")
ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"

SAMPLES = {
    "Iris Flowers": {
        "file": "iris.csv",
        "task": "Multiclass classification",
        "target": "species",
        "description": "150 flowers, 4 measurements, 3 species. A classic multiclass problem.",
    },
    "Breast Cancer (Wisconsin)": {
        "file": "breast_cancer.csv",
        "task": "Binary classification",
        "target": "diagnosis",
        "description": "569 tumour records with 30 numeric features. Binary target (malignant / benign).",
    },
    "Customer Churn (synthetic)": {
        "file": "customer_churn.csv",
        "task": "Binary classification",
        "target": "churned",
        "description": "Synthetic telecom customers with mixed numeric and categorical columns, "
        "missing values and an identifier column. Good for practising preprocessing.",
    },
    "Diabetes Progression": {
        "file": "diabetes.csv",
        "task": "Regression",
        "target": "disease_progression",
        "description": "442 patients, 10 baseline measurements, a disease-progression score as target.",
    },
    "House Prices (synthetic)": {
        "file": "house_prices.csv",
        "task": "Regression",
        "target": "price",
        "description": "Synthetic housing data with numeric and categorical features and some missing values.",
    },
}


class DatasetError(ValueError):
    """Raised when a dataset cannot be loaded or is unusable. Message is user-facing."""


@dataclass
class LoadResult:
    df: pd.DataFrame
    warnings: list = field(default_factory=list)
    encoding: Optional[str] = None
    delimiter: Optional[str] = None
    sheet: Optional[str] = None


# --------------------------------------------------------------------------- loading
def _detect_delimiter(sample: str, filename: str) -> str:
    if filename.lower().endswith(".tsv"):
        return "\t"
    lines = [ln for ln in sample.splitlines() if ln.strip()][:5]
    if not lines:
        return ","
    best, best_score = ",", -1.0
    for delim in (",", ";", "\t", "|"):
        counts = [ln.count(delim) for ln in lines]
        lowest = min(counts)
        if lowest == 0:
            continue
        score = lowest if len(set(counts)) == 1 else lowest / 2
        if score > best_score:
            best, best_score = delim, score
    return best


def sanitize_columns(df: pd.DataFrame):
    """Strip names, name blank headers and make duplicate headers unique."""
    warnings, used, new_names = [], set(), []
    original = [str(c).strip() for c in df.columns]
    for i, raw in enumerate(df.columns):
        name = "" if raw is None else str(raw).strip()
        if name == "" or name.lower().startswith("unnamed:") or name.lower() == "nan":
            name = f"column_{i + 1}"
            warnings.append(f"Column {i + 1} had no header and was named '{name}'.")
        base = name
        if name in used:
            k = 2
            while f"{base}_{k}" in used:
                k += 1
            name = f"{base}_{k}"
            warnings.append(f"Duplicate column name '{base}' was renamed to '{name}'.")
        else:
            match = re.fullmatch(r"(.+)\.\d+", name)
            if match and match.group(1) in original:
                warnings.append(
                    f"Column '{name}' looks like an auto-renamed duplicate of '{match.group(1)}'. "
                    "Check that your file does not repeat a header."
                )
        used.add(name)
        new_names.append(name)
    out = df.copy()
    out.columns = new_names
    return out, warnings


def _mixed_type_warnings(df: pd.DataFrame) -> list:
    warnings = []
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue
        sample = series.dropna()
        if sample.empty:
            continue
        sample = sample.iloc[:2000]
        share = pd.to_numeric(sample.astype(str), errors="coerce").notna().mean()
        if 0.05 < share < 0.95:
            warnings.append(
                f"Column '{col}' mixes numbers and text ({share:.0%} numeric-looking). "
                "It will be treated as categorical unless you override its type."
            )
    return warnings


def excel_sheet_names(data: bytes) -> list:
    try:
        with pd.ExcelFile(io.BytesIO(data), engine="openpyxl") as xls:
            return list(xls.sheet_names)
    except Exception as exc:  # noqa: BLE001
        raise DatasetError(f"Could not open this Excel file: {exc}") from exc


def load_uploaded(
    data: bytes,
    filename: str,
    max_mb: float = DEFAULT_MAX_UPLOAD_MB,
    sheet: Optional[str] = None,
) -> LoadResult:
    """Parse uploaded bytes into a validated DataFrame or raise DatasetError."""
    if not data:
        raise DatasetError("The uploaded file is empty.")
    size_mb = len(data) / (1024 * 1024)
    if size_mb > max_mb:
        raise DatasetError(
            f"File is {size_mb:.1f} MB, above the {max_mb:g} MB limit. "
            "Reduce the file or raise the limit in Settings."
        )
    lower = filename.lower()
    if not lower.endswith(SUPPORTED_EXTENSIONS):
        raise DatasetError(
            f"Unsupported file type '{Path(filename).suffix or filename}'. "
            f"Use one of: {', '.join(SUPPORTED_EXTENSIONS)}."
        )

    warnings: list = []
    encoding = delimiter = None
    try:
        if lower.endswith(".xlsx"):
            df = pd.read_excel(io.BytesIO(data), sheet_name=sheet if sheet else 0, engine="openpyxl")
        else:
            delimiter = _detect_delimiter(data[:8192].decode("utf-8", errors="replace"), filename)
            df, last_error = None, None
            for enc in ENCODINGS:
                try:
                    df = pd.read_csv(io.BytesIO(data), sep=delimiter, encoding=enc, low_memory=False)
                    encoding = enc
                    break
                except UnicodeDecodeError as exc:
                    last_error = exc
            if df is None:
                raise DatasetError(f"Could not decode the file text ({last_error}). Re-save it as UTF-8.")
            if encoding not in ("utf-8-sig",):
                warnings.append(
                    f"File was not valid UTF-8; it was read as {encoding}. Check accented characters."
                )
    except DatasetError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise DatasetError("The file contains no data.") from exc
    except pd.errors.ParserError as exc:
        raise DatasetError(f"The file could not be parsed as a table: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise DatasetError(f"Could not read this file: {exc}") from exc

    if df.shape[1] == 0 or df.shape[0] == 0:
        raise DatasetError("The dataset is empty (no rows or no columns).")

    df, name_warnings = sanitize_columns(df)
    warnings.extend(name_warnings)

    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        df = df.drop(columns=empty_cols)
        warnings.append(f"Removed {len(empty_cols)} completely empty column(s): {', '.join(empty_cols[:8])}.")
    before = len(df)
    df = df.dropna(how="all").reset_index(drop=True)
    if len(df) < before:
        warnings.append(f"Removed {before - len(df)} completely empty row(s).")
    if df.shape[0] == 0 or df.shape[1] == 0:
        raise DatasetError("After removing empty rows and columns nothing was left.")
    if df.shape[1] > 500:
        warnings.append(f"The dataset has {df.shape[1]} columns; some pages may feel slow.")
    if df.shape[0] < 30:
        warnings.append("Very small dataset (< 30 rows): model metrics will be unreliable.")
    warnings.extend(_mixed_type_warnings(df))
    return LoadResult(df=df, warnings=warnings, encoding=encoding, delimiter=delimiter, sheet=sheet)


def load_sample(name: str) -> pd.DataFrame:
    if name not in SAMPLES:
        raise DatasetError(f"Unknown sample dataset '{name}'.")
    path = SAMPLES_DIR / SAMPLES[name]["file"]
    if not path.exists():
        raise DatasetError(f"Sample file missing: {path.name}")
    return pd.read_csv(path)


# ------------------------------------------------------------------------ profiling
def is_numeric_col(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def dataset_fingerprint(df: pd.DataFrame) -> str:
    """Stable short hash of content + column names (used for caching and experiment identity)."""
    try:
        values = pd.util.hash_pandas_object(df, index=False).values
        digest = hashlib.sha256(values.tobytes())
    except Exception:  # noqa: BLE001
        digest = hashlib.sha256(df.to_csv(index=False).encode("utf-8", errors="replace"))
    digest.update("|".join(map(str, df.columns)).encode())
    digest.update(str(df.shape).encode())
    return digest.hexdigest()[:16]


def profile_dataset(df: pd.DataFrame) -> dict:
    n_rows, n_cols = df.shape
    total = max(n_rows * n_cols, 1)
    missing = int(df.isna().sum().sum())
    numeric = [c for c in df.columns if is_numeric_col(df[c])]
    categorical = [c for c in df.columns if c not in numeric]
    return {
        "rows": n_rows,
        "columns": n_cols,
        "missing_cells": missing,
        "missing_pct": 100.0 * missing / total,
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_mb": float(df.memory_usage(deep=True).sum() / (1024 * 1024)),
        "numeric_columns": numeric,
        "categorical_columns": categorical,
    }


def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = max(len(df), 1)
    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        rows.append(
            {
                "Column": col,
                "Type": str(s.dtype),
                "Kind": "numeric" if is_numeric_col(s) else "categorical",
                "Missing": int(s.isna().sum()),
                "Missing %": round(100.0 * s.isna().sum() / n, 2),
                "Unique": int(s.nunique(dropna=True)),
                "Example": str(non_null.iloc[0]) if len(non_null) else "",
            }
        )
    return pd.DataFrame(rows)


def numeric_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = max(len(df), 1)
    for col in df.columns:
        s = df[col]
        if not is_numeric_col(s):
            continue
        clean = s.dropna()
        mode = clean.mode()
        rows.append(
            {
                "Column": col,
                "Mean": clean.mean() if len(clean) else np.nan,
                "Median": clean.median() if len(clean) else np.nan,
                "Mode": mode.iloc[0] if len(mode) else np.nan,
                "Std": clean.std() if len(clean) > 1 else np.nan,
                "Min": clean.min() if len(clean) else np.nan,
                "Q1": clean.quantile(0.25) if len(clean) else np.nan,
                "Q3": clean.quantile(0.75) if len(clean) else np.nan,
                "Max": clean.max() if len(clean) else np.nan,
                "Skew": clean.skew() if len(clean) > 2 else np.nan,
                "Missing %": round(100.0 * s.isna().sum() / n, 2),
                "Unique": int(s.nunique()),
            }
        )
    return pd.DataFrame(rows)


def categorical_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = max(len(df), 1)
    for col in df.columns:
        s = df[col]
        if is_numeric_col(s):
            continue
        counts = s.value_counts(dropna=True)
        rows.append(
            {
                "Column": col,
                "Unique": int(s.nunique()),
                "Mode": str(counts.index[0]) if len(counts) else "",
                "Mode frequency": int(counts.iloc[0]) if len(counts) else 0,
                "Mode share %": round(100.0 * counts.iloc[0] / n, 2) if len(counts) else 0.0,
                "Missing %": round(100.0 * s.isna().sum() / n, 2),
            }
        )
    return pd.DataFrame(rows)


def top_correlations(df: pd.DataFrame, method: str = "pearson", top: int = 20) -> pd.DataFrame:
    num = df[[c for c in df.columns if is_numeric_col(df[c])]]
    if num.shape[1] < 2:
        return pd.DataFrame(columns=["Feature A", "Feature B", "Correlation"])
    corr = num.corr(method=method)
    pairs = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            value = corr.loc[a, b]
            if pd.notna(value):
                pairs.append((a, b, float(value)))
    out = pd.DataFrame(pairs, columns=["Feature A", "Feature B", "Correlation"])
    if out.empty:
        return out
    out["abs"] = out["Correlation"].abs()
    return out.sort_values("abs", ascending=False).drop(columns="abs").head(top).reset_index(drop=True)


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    n = max(len(df), 1)
    out = pd.DataFrame(
        {"Column": df.columns, "Missing": df.isna().sum().values, "Missing %": 100.0 * df.isna().sum().values / n}
    )
    return out.sort_values("Missing", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------------- cleaning
def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates().reset_index(drop=True)


def drop_columns(df: pd.DataFrame, columns) -> pd.DataFrame:
    return df.drop(columns=list(columns)).reset_index(drop=True)


def drop_rows_with_missing(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    return df.dropna(subset=list(columns) if columns else None).reset_index(drop=True)


# ------------------------------------------------------------------------- insights
def rule_based_insights(df: pd.DataFrame, target: Optional[str] = None, problem_type: Optional[str] = None) -> list:
    """Deterministic, rule-based observations (no AI involved)."""
    items = []

    def add(level, text):
        items.append({"level": level, "text": text})

    n = len(df)
    if n < 100:
        add("warning", f"Only {n} rows: results will vary a lot between random splits.")
    dups = int(df.duplicated().sum())
    if dups:
        add("warning", f"{dups} duplicate row(s) found ({100 * dups / max(n, 1):.1f}%). Duplicates can leak into the test set.")
    for col in df.columns:
        pct = 100.0 * df[col].isna().mean()
        if pct >= 40:
            add("warning", f"'{col}' is {pct:.0f}% missing; consider excluding it.")
        elif pct >= 5:
            add("info", f"'{col}' has {pct:.1f}% missing values; imputation will be used.")
    for col in df.columns:
        nunique = df[col].nunique(dropna=True)
        if nunique <= 1:
            add("warning", f"'{col}' is constant and carries no information.")
        elif not is_numeric_col(df[col]) and n > 20 and nunique > 0.5 * n:
            add("warning", f"'{col}' has {nunique} distinct values (looks like an identifier or free text).")
        elif is_numeric_col(df[col]) and n > 20 and nunique == n and re.search(r"(^|_)id$|^id($|_)|index", col.lower()):
            add("warning", f"'{col}' looks like an identifier; exclude it from the features.")
    if target and target in df.columns:
        if problem_type == "classification":
            shares = df[target].value_counts(normalize=True, dropna=True)
            if len(shares) >= 2 and shares.iloc[0] > 0.8:
                add(
                    "warning",
                    f"Target '{target}' is imbalanced: '{shares.index[0]}' makes up {shares.iloc[0]:.0%} of rows. "
                    "Accuracy alone will look high; compare F1 and recall too.",
                )
            elif len(shares) >= 2 and shares.iloc[-1] < 0.05:
                add("info", f"Rarest class in '{target}' is only {shares.iloc[-1]:.1%} of rows.")
        elif problem_type == "regression" and is_numeric_col(df[target]):
            skew = df[target].dropna().skew()
            if pd.notna(skew) and abs(skew) > 1.5:
                add("info", f"Target '{target}' is strongly skewed (skew {skew:.1f}); large errors may dominate RMSE.")
    if not items:
        add("success", "No obvious data-quality problems were detected by the built-in rules.")
    return items
