"""Facades around the audited ML pipeline; application UI never fits preprocessors directly."""
from __future__ import annotations

from mlstudio import data_manager, models, preprocessing


def make_config(df, target: str, problem: str, features: list[str], *, scaler='standard',
                numeric_imputer='median', categorical_imputer='most_frequent',
                encoding='onehot'):
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise preprocessing.ConfigError("Unknown input feature(s): " + ", ".join(missing))
    numeric, categorical = preprocessing.detect_feature_types(df, features)
    return preprocessing.PreprocessConfig(
        target=target, problem_type=problem, features=list(features),
        numeric_features=numeric, categorical_features=categorical,
        scaler=scaler, numeric_imputer=numeric_imputer,
        categorical_imputer=categorical_imputer, encoding=encoding,
    )


def valid_config(df, cfg):
    if cfg is None:
        return False
    errors, _ = preprocessing.validate_config(df, cfg)
    return not errors


def train(df, cfg, algorithms: list[str], name: str, test_size=.2, seed=42):
    if len(algorithms) > 5:
        raise ValueError('Train at most five models in one run to stay within shared hosting limits.')
    if len(df) > 50000:
        raise ValueError('For the public demo, use at most 50,000 rows for model training.')
    selection = {alg: models.default_params(cfg.problem_type, alg) for alg in algorithms}
    return models.train_models(
        df, cfg, selection, test_size=test_size, random_state=seed,
        dataset_name=name, dataset_fingerprint=data_manager.dataset_fingerprint(df),
    )


def rank_by_validation(trained):
    """Returns highest-to-lowest CV score; never sorts by held-out test metrics."""
    with_scores = [m for m in trained if m.validation_score is not None]
    if with_scores and len({m.validation_metric for m in with_scores}) == 1:
        scored_ids = {m.model_id for m in with_scores}
        return sorted(with_scores, key=lambda m: m.validation_score, reverse=True) + [
            m for m in trained if m.model_id not in scored_ids
        ]
    return list(trained)


def current_model(trained, df, cfg, test_size, seed):
    if trained is None or df is None or cfg is None:
        return False
    return (trained.dataset_fingerprint == data_manager.dataset_fingerprint(df)
            and trained.config.to_dict() == cfg.to_dict()
            and abs(trained.test_size - test_size) < 1e-9
            and trained.random_state == seed)
