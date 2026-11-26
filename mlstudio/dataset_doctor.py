"""Transparent, heuristic dataset diagnostics. Never silently mutate input data."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


@dataclass
class Diagnosis:
    score: int
    summary: dict
    columns: pd.DataFrame
    warnings: list[dict]
    components: dict
    outliers: pd.DataFrame


def diagnose(df: pd.DataFrame, target: str | None = None, problem_type: str | None = None) -> Diagnosis:
    """Diagnostic score is a teaching heuristic, not a validated quality metric.

    Deductions: missing cells up to 30, duplicate rows up to 20, constant
    columns up to 15, identifiers up to 10, numeric outliers up to 10,
    class imbalance up to 15. Each component is explicitly shown in the UI.
    """
    if df.empty or df.shape[1] == 0:
        raise ValueError('Dataset Doctor needs at least one row and one column.')
    n, p = df.shape
    warning: list[dict] = []
    rows = []
    outliers = []
    ids, constants, gap_cols = 0, 0, 0
    for col in df.columns:
        series = df[col]
        unique = int(series.nunique(dropna=True))
        missing = int(series.isna().sum())
        if missing:
            gap_cols += 1
        const = unique <= 1
        if const:
            constants += 1
            warning.append({'severity': 'warning', 'column': str(col), 'issue': 'Constant or empty column',
                            'action': 'Usually remove this feature; it cannot distinguish observations.'})
        is_id = bool(col != target and n >= 15 and unique / n >= .9 and
                     (re.search(r'(^|[_\s])id($|[_\s])|uuid|^index$|^unnamed', str(col).lower()) or
                      (not is_numeric_dtype(series) and unique / n >= .98)))
        if is_id:
            ids += 1
            warning.append({'severity': 'review', 'column': str(col), 'issue': 'Possible identifier',
                            'action': 'Check whether it is an ID or free text before using it as a feature.'})
        numeric = is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
        outlier_count = 0
        if numeric and unique >= 5:
            values = pd.to_numeric(series, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
            if len(values) >= 8:
                q1, q3 = values.quantile([.25, .75]); spread = q3 - q1
                if spread > 0:
                    outlier_count = int(((values < q1 - 1.5 * spread) | (values > q3 + 1.5 * spread)).sum())
        if outlier_count:
            outliers.append({'Column': col, 'Potential outliers': outlier_count,
                             'Percent': round(100 * outlier_count / n, 2)})
        if missing / n >= .2:
            warning.append({'severity': 'warning', 'column': str(col), 'issue': f'{missing/n:.0%} missing values',
                            'action': 'Investigate the missingness and choose an imputation strategy within the training pipeline.'})
        if not numeric and unique > 30 and unique > .5 * n and col != target:
            warning.append({'severity': 'review', 'column': str(col), 'issue': 'High cardinality',
                            'action': 'One-hot encoding could expand the feature space or lose rare categories.'})
        rows.append({'Column': str(col), 'Data type': str(series.dtype), 'Kind': 'Numeric' if numeric else 'Categorical',
                     'Missing': missing, 'Missing %': round(100 * missing / n, 2), 'Unique': unique,
                     'Constant': const, 'Identifier?': is_id, 'Potential outliers': outlier_count})

    missing_ratio = float(df.isna().to_numpy().mean())
    duplicate_ratio = float(df.duplicated().mean())
    outlier_ratio = min(1.0, sum(item['Potential outliers'] for item in outliers) / max(n * p, 1))
    imbalance = 0.0
    if target in df and problem_type == 'classification':
        counts = df[target].dropna().value_counts()
        if len(counts) > 1:
            imbalance = max(0.0, (1 - len(counts) * int(counts.min()) / int(counts.sum())))
            if counts.min() / counts.sum() < .1:
                warning.append({'severity': 'review', 'column': str(target), 'issue': 'Possibly imbalanced classes',
                                'action': 'Use stratified validation and inspect macro F1, recall and a confusion matrix.'})
    # Values are capped to make the score explainable, not to establish a quality benchmark.
    components = {
        'Missing values (max 30)': round(min(30.0, missing_ratio * 100 * .3), 1),
        'Duplicate rows (max 20)': round(min(20.0, duplicate_ratio * 100 * .2), 1),
        'Constant columns (max 15)': round(15 * constants / max(p, 1), 1),
        'Possible identifiers (max 10)': round(10 * ids / max(p, 1), 1),
        'IQR outliers (max 10)': round(min(10.0, 100 * outlier_ratio * .1), 1),
        'Class imbalance (max 15)': round(15 * imbalance, 1),
    }
    score = max(0, min(100, round(100 - sum(components.values()))))
    duplicate_count = int(df.duplicated().sum())
    if duplicate_count:
        warning.append({'severity': 'review', 'column': 'Entire dataset', 'issue': f'{duplicate_count} duplicate rows',
                        'action': 'Review duplicates before removal; repeated observations are not always errors.'})
    if target in df:
        # Only a warning: correlations do not by themselves prove leakage.
        t = df[target]
        if problem_type == 'regression' and is_numeric_dtype(t):
            for col in df.select_dtypes(include='number').columns:
                if col == target or df[col].nunique() < 2:
                    continue
                corr = df[[col, target]].corr().iloc[0, 1]
                if pd.notna(corr) and abs(corr) > .995:
                    warning.append({'severity': 'review', 'column': str(col), 'issue': 'Near-perfect target correlation',
                                    'action': 'Check if this feature was derived from the answer or created after the outcome.'})
    if not warning:
        warning.append({'severity': 'info', 'column': 'Dataset', 'issue': 'No issues found by these rules',
                        'action': 'Continue to validate features, their meaning and their collection process.'})
    return Diagnosis(score, {'rows': n, 'columns': p, 'missing_pct': round(100 * missing_ratio, 2),
                              'duplicates': duplicate_count, 'missing_columns': gap_cols, 'constants': constants,
                              'possible_ids': ids}, pd.DataFrame(rows), warning, components,
                     pd.DataFrame(outliers, columns=['Column', 'Potential outliers', 'Percent']))
