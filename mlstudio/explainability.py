"""Model behavior explanations, avoiding unsupported causal claims."""
from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.inspection import permutation_importance

from . import models
from .preprocessing import coerce_features


def global_importance(trained_model, df: pd.DataFrame | None = None, max_rows: int = 250,
                      repeats: int = 3) -> tuple[pd.DataFrame | None, str]:
    """Use native importance or, if unavailable, training-set permutation importance.

    This is an explanatory aid, not an independent validation result.
    """
    imp = models.feature_importance(trained_model)
    if imp is not None:
        return imp, 'Native model importance / absolute coefficients in the transformed feature space; not causal.'
    if df is None:
        return None, 'Load the original training dataset to calculate permutation importance.'
    cfg = trained_model.config
    if not all(c in df for c in cfg.features + [cfg.target]):
        return None, 'Dataset does not match the required training columns.'
    from .models import prepare_split
    from .data_manager import dataset_fingerprint
    if dataset_fingerprint(df) != trained_model.dataset_fingerprint:
        return None, 'Dataset has changed since this model was trained; explanations were not recomputed.'
    try:
        data = prepare_split(df, cfg, trained_model.test_size, trained_model.random_state)
        X, y = data.X_train, data.y_train
        if len(X) > max_rows:
            rng = np.random.default_rng(trained_model.random_state)
            indices = rng.choice(len(X), max_rows, replace=False)
            X, y = X.iloc[indices], y.iloc[indices]
        score = 'f1_macro' if trained_model.problem_type == 'classification' else 'neg_root_mean_squared_error'
        result = permutation_importance(trained_model.pipeline, X, y, scoring=score,
                                        n_repeats=repeats, random_state=trained_model.random_state, n_jobs=1)
        frame = pd.DataFrame({'Feature': cfg.features, 'Importance': result.importances_mean,
                              'Variation': result.importances_std})
        return frame.sort_values('Importance', ascending=False).reset_index(drop=True), (
            'Permutation importance measured on a training subset. Negative values are possible. '
            'Not an independent validation score or causal evidence.')
    except Exception as exc:
        return None, f'Importance unavailable for this configuration: {type(exc).__name__}: {exc}'


def sensitivity_example(trained_model, row: dict, feature: str, replacement) -> dict:
    """Illustrative what-if sensitivity, not SHAP or a causal counterfactual."""
    cfg = trained_model.config
    if feature not in cfg.features:
        raise ValueError('Select one of the model input features.')
    original = pd.DataFrame([{c: row.get(c) for c in cfg.features}])
    modified = original.copy()
    modified.loc[0, feature] = replacement
    original, _ = coerce_features(original, cfg)
    modified, _ = coerce_features(modified, cfg)
    p1 = trained_model.pipeline.predict(original)[0]
    p2 = trained_model.pipeline.predict(modified)[0]
    return {'original': p1, 'changed': p2, 'feature': feature, 'replacement': replacement}
