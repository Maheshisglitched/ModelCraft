"""Leakage-safe cross-validation on training data, with bounded work for free hosting."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

from .preprocessing import ConfigError

MAX_CV_ROWS = 12000


def cross_validate_pipeline(pipeline, X_train: pd.DataFrame, y_train: pd.Series,
                            problem_type: str, random_state: int = 42, folds: int = 3) -> dict:
    if len(X_train) > MAX_CV_ROWS:
        return {'score': None, 'std': None, 'folds': 0, 'metric': None,
                'note': f'Cross-validation skipped beyond {MAX_CV_ROWS:,} rows to limit resource usage.'}
    if folds < 2 or len(X_train) < folds * 2:
        raise ConfigError('Not enough training observations for the selected validation folds.')
    if problem_type == 'classification':
        min_class = int(pd.Series(y_train).value_counts().min())
        if min_class < 2:
            raise ConfigError('Cross-validation requires at least two examples of each class in training data.')
        folds = min(folds, min_class)
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
        metric = 'f1_macro'
    elif problem_type == 'regression':
        splitter = KFold(n_splits=folds, shuffle=True, random_state=random_state)
        metric = 'neg_root_mean_squared_error'
    else:
        raise ConfigError('Unsupported problem type.')
    scores = cross_val_score(pipeline, X_train, y_train, cv=splitter, scoring=metric, n_jobs=1,
                             error_score='raise')
    if not np.isfinite(scores).all():
        raise ConfigError('Cross-validation produced undefined scores.')
    return {'score': float(scores.mean()), 'std': float(scores.std()),
            'folds': folds, 'metric': metric, 'note': ''}
