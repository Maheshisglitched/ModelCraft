"""Algorithm registry, multi-model training on one shared split, and hyperparameter tuning."""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from . import evaluation as ev
from .preprocessing import ConfigError, PreprocessConfig, build_pipeline, prepare_xy, split_data, validate_config
from .utils import now_iso, short_id
from .validation import cross_validate_pipeline


@dataclass
class ParamSpec:
    name: str
    kind: str  # int | float | choice | bool
    default: object
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    choices: Optional[list] = None
    help: str = ""


@dataclass
class AlgoSpec:
    name: str
    factory: Callable
    params: list
    description: str


def _P(*a, **k):
    return ParamSpec(*a, **k)


_DEPTH = _P("max_depth", "int", 0, 0, 40, 1, help="Maximum tree depth. 0 = unlimited. Shallower trees overfit less.")
_LEAF = _P("min_samples_leaf", "int", 1, 1, 50, 1, help="Minimum samples in a leaf. Larger = smoother model.")
_SPLIT = _P("min_samples_split", "int", 2, 2, 50, 1, help="Minimum samples needed to split a node.")
_TREES = _P("n_estimators", "int", 100, 10, 500, 10, help="Number of trees. More is slower but usually more stable.")
_KNN = [
    _P("n_neighbors", "int", 5, 1, 50, 1, help="How many neighbours vote. Small = flexible, large = smooth."),
    _P("weights", "choice", "uniform", choices=["uniform", "distance"], help="'distance' gives closer points more say."),
    _P("p", "choice", 2, choices=[1, 2], help="1 = Manhattan distance, 2 = Euclidean distance."),
]
_GB = [
    _P("n_estimators", "int", 100, 10, 500, 10, help="Number of boosting stages."),
    _P("learning_rate", "float", 0.1, 0.01, 1.0, 0.01, help="Shrinks each stage. Lower needs more stages."),
    _P("max_depth", "int", 3, 1, 10, 1, help="Depth of each tree. Keep small for boosting."),
    _P("subsample", "float", 1.0, 0.5, 1.0, 0.05, help="Fraction of rows used per stage (<1 adds randomness)."),
]


def _norm(params: dict) -> dict:
    """UI uses 0 for 'no limit' on max_depth; scikit-learn wants None."""
    out = dict(params)
    if "max_depth" in out and out["max_depth"] in (0, None):
        out["max_depth"] = None
    return out


CLASSIFIERS = {
    "Logistic Regression": AlgoSpec(
        "Logistic Regression",
        lambda p, seed: LogisticRegression(random_state=seed, **_norm(p)),
        [
            _P("C", "float", 1.0, 0.01, 100.0, 0.01, help="Inverse regularisation strength. Smaller = stronger regularisation."),
            _P("max_iter", "int", 1000, 100, 5000, 100, help="Maximum optimiser iterations."),
            _P("class_weight", "choice", "none", choices=["none", "balanced"], help="'balanced' reweights rare classes."),
        ],
        "Linear model that estimates class probabilities. Fast, interpretable baseline.",
    ),
    "Decision Tree": AlgoSpec(
        "Decision Tree",
        lambda p, seed: DecisionTreeClassifier(random_state=seed, **_norm(p)),
        [_DEPTH, _SPLIT, _LEAF, _P("criterion", "choice", "gini", choices=["gini", "entropy", "log_loss"], help="Split quality measure.")],
        "Learns if/else rules. Easy to read but can overfit when deep.",
    ),
    "Random Forest": AlgoSpec(
        "Random Forest",
        lambda p, seed: RandomForestClassifier(random_state=seed, **_norm(p)),
        [_TREES, _DEPTH, _LEAF],
        "Many decorrelated trees voting together. Strong all-round default.",
    ),
    "K-Nearest Neighbors": AlgoSpec(
        "K-Nearest Neighbors",
        lambda p, seed: KNeighborsClassifier(**p),
        list(_KNN),
        "Predicts from the most similar training rows. Needs scaled features.",
    ),
    "Gaussian Naive Bayes": AlgoSpec(
        "Gaussian Naive Bayes",
        lambda p, seed: GaussianNB(**p),
        [_P("var_smoothing", "choice", 1e-9, choices=[1e-12, 1e-9, 1e-6, 1e-3, 1e-1], help="Variance added for numerical stability.")],
        "Probabilistic model assuming independent, bell-shaped features. Very fast.",
    ),
    "Gradient Boosting": AlgoSpec(
        "Gradient Boosting",
        lambda p, seed: GradientBoostingClassifier(random_state=seed, **p),
        list(_GB),
        "Trees built one after another, each fixing the previous errors. Often very accurate.",
    ),
}

REGRESSORS = {
    "Linear Regression": AlgoSpec(
        "Linear Regression",
        lambda p, seed: LinearRegression(**p),
        [_P("fit_intercept", "bool", True, help="Learn an intercept term.")],
        "Fits a straight-line (hyperplane) relationship. The simplest baseline.",
    ),
    "Ridge Regression": AlgoSpec(
        "Ridge Regression",
        lambda p, seed: Ridge(random_state=seed, **p),
        [_P("alpha", "float", 1.0, 0.001, 100.0, 0.001, help="Regularisation strength (L2). Larger = smaller coefficients.")],
        "Linear regression with L2 shrinkage; stable with correlated features.",
    ),
    "Lasso Regression": AlgoSpec(
        "Lasso Regression",
        lambda p, seed: Lasso(random_state=seed, max_iter=20000, **p),
        [_P("alpha", "float", 0.1, 0.001, 100.0, 0.001, help="Regularisation strength (L1). Larger = more coefficients become zero.")],
        "Linear regression with L1 shrinkage; performs feature selection.",
    ),
    "Decision Tree": AlgoSpec(
        "Decision Tree",
        lambda p, seed: DecisionTreeRegressor(random_state=seed, **_norm(p)),
        [_DEPTH, _SPLIT, _LEAF],
        "Learns if/else rules that output averages. Can overfit when deep.",
    ),
    "Random Forest": AlgoSpec(
        "Random Forest",
        lambda p, seed: RandomForestRegressor(random_state=seed, **_norm(p)),
        [_TREES, _DEPTH, _LEAF],
        "Average of many decorrelated trees. Strong all-round default.",
    ),
    "K-Nearest Neighbors": AlgoSpec(
        "K-Nearest Neighbors",
        lambda p, seed: KNeighborsRegressor(**p),
        list(_KNN),
        "Averages the targets of the most similar training rows. Needs scaled features.",
    ),
    "Gradient Boosting": AlgoSpec(
        "Gradient Boosting",
        lambda p, seed: GradientBoostingRegressor(random_state=seed, **p),
        list(_GB),
        "Trees built one after another, each fixing the previous errors.",
    ),
}

TUNING_GRIDS = {
    "classification": {
        "Logistic Regression": {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
        "Decision Tree": {"max_depth": [3, 5, 10, None], "min_samples_leaf": [1, 2, 5, 10]},
        "Random Forest": {"n_estimators": [50, 100, 200], "max_depth": [None, 5, 10], "min_samples_leaf": [1, 2, 5]},
        "K-Nearest Neighbors": {"n_neighbors": [3, 5, 7, 11, 15], "weights": ["uniform", "distance"]},
        "Gaussian Naive Bayes": {"var_smoothing": [1e-12, 1e-9, 1e-6, 1e-3]},
        "Gradient Boosting": {"n_estimators": [50, 100, 200], "learning_rate": [0.03, 0.1, 0.3], "max_depth": [2, 3, 5]},
    },
    "regression": {
        "Linear Regression": {"fit_intercept": [True, False]},
        "Ridge Regression": {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        "Lasso Regression": {"alpha": [0.001, 0.01, 0.1, 1.0, 10.0]},
        "Decision Tree": {"max_depth": [3, 5, 10, None], "min_samples_leaf": [1, 2, 5, 10]},
        "Random Forest": {"n_estimators": [50, 100, 200], "max_depth": [None, 5, 10], "min_samples_leaf": [1, 2, 5]},
        "K-Nearest Neighbors": {"n_neighbors": [3, 5, 7, 11, 15], "weights": ["uniform", "distance"]},
        "Gradient Boosting": {"n_estimators": [50, 100, 200], "learning_rate": [0.03, 0.1, 0.3], "max_depth": [2, 3, 5]},
    },
}
SCORING = {
    "classification": {"f1_macro": "F1 (macro)", "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy"},
    "regression": {"neg_root_mean_squared_error": "RMSE", "r2": "R²", "neg_mean_absolute_error": "MAE"},
}
LARGE_DATASET_ROWS = 20000
MAX_SEARCH_FITS = 500


def registry(problem_type: str) -> dict:
    return CLASSIFIERS if problem_type == "classification" else REGRESSORS


def default_params(problem_type: str, algorithm: str) -> dict:
    return {p.name: p.default for p in registry(problem_type)[algorithm].params}


def build_estimator(problem_type: str, algorithm: str, params: Optional[dict] = None, seed: int = 42):
    reg = registry(problem_type)
    if algorithm not in reg:
        raise ConfigError(f"'{algorithm}' is not available for {problem_type}.")
    merged = {**default_params(problem_type, algorithm), **(params or {})}
    if merged.get("class_weight") == "none":
        merged["class_weight"] = None
    return reg[algorithm].factory(merged, seed)


# ------------------------------------------------------------------ result objects
@dataclass
class TrainedModel:
    model_id: str
    run_id: str
    algorithm: str
    base_algorithm: str
    problem_type: str
    params: dict
    pipeline: object
    config: PreprocessConfig
    test_size: float
    random_state: int
    metrics: dict
    train_metrics: dict
    duration: float
    trained_at: str
    dataset_name: str
    dataset_fingerprint: str
    n_train: int
    n_test: int
    y_test: np.ndarray
    y_pred: np.ndarray
    y_proba: Optional[np.ndarray]
    classes: Optional[list]
    class_distribution: dict
    feature_schema: dict
    details: dict = field(default_factory=dict)
    tuned: bool = False
    tuning: Optional[dict] = None
    validation_score: Optional[float] = None
    validation_std: Optional[float] = None
    validation_folds: int = 0
    validation_metric: Optional[str] = None
    validation_note: str = ""

    @property
    def supports_proba(self) -> bool:
        return self.y_proba is not None


@dataclass
class TrainingOutcome:
    models: list
    failures: dict
    notes: list
    run_id: str


@dataclass
class PreparedData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    notes: list


def prepare_split(df, cfg: PreprocessConfig, test_size: float, random_state: int) -> PreparedData:
    errors, _ = validate_config(df, cfg)
    if errors:
        raise ConfigError("\n".join(errors))
    X, y, notes = prepare_xy(df, cfg)
    X_tr, X_te, y_tr, y_te, split_notes = split_data(X, y, cfg.problem_type, test_size, random_state)
    return PreparedData(X_tr, X_te, y_tr, y_te, notes + split_notes)


def build_feature_schema(X_train: pd.DataFrame, cfg: PreprocessConfig) -> dict:
    schema = {}
    for col in cfg.numeric_features:
        s = X_train[col].dropna()
        schema[col] = {
            "kind": "numeric",
            "min": float(s.min()) if len(s) else 0.0,
            "max": float(s.max()) if len(s) else 0.0,
            "median": float(s.median()) if len(s) else 0.0,
            "mean": float(s.mean()) if len(s) else 0.0,
            "integer": bool(len(s) and (s % 1 == 0).all()),
        }
    for col in cfg.categorical_features:
        counts = X_train[col].dropna().value_counts()
        schema[col] = {
            "kind": "categorical",
            "categories": [str(v) for v in counts.index[:200]],
            "n_unique": int(X_train[col].nunique()),
        }
    return schema


def _make_trained(
    pipeline, algorithm, base_algorithm, params, cfg, data: PreparedData, duration, run_id,
    dataset_name, dataset_fingerprint, test_size, random_state, tuned=False, tuning=None,
) -> TrainedModel:
    metrics, y_pred, y_proba, classes = ev.evaluate_fitted(pipeline, data.X_test, data.y_test, cfg.problem_type)
    train_metrics, _, _, _ = ev.evaluate_fitted(pipeline, data.X_train, data.y_train, cfg.problem_type)
    details = {}
    class_distribution = {}
    if cfg.problem_type == "classification":
        details = ev.classification_details(data.y_test, y_pred, classes)
        class_distribution = {str(k): int(v) for k, v in data.y_train.value_counts().items()}
    return TrainedModel(
        model_id=short_id(),
        run_id=run_id,
        algorithm=algorithm,
        base_algorithm=base_algorithm,
        problem_type=cfg.problem_type,
        params=params,
        pipeline=pipeline,
        config=cfg,
        test_size=test_size,
        random_state=random_state,
        metrics=metrics,
        train_metrics=train_metrics,
        duration=duration,
        trained_at=now_iso(),
        dataset_name=dataset_name,
        dataset_fingerprint=dataset_fingerprint,
        n_train=len(data.X_train),
        n_test=len(data.X_test),
        y_test=np.asarray(data.y_test),
        y_pred=np.asarray(y_pred),
        y_proba=y_proba,
        classes=classes,
        class_distribution=class_distribution,
        feature_schema=build_feature_schema(data.X_train, cfg),
        details=details,
        tuned=tuned,
        tuning=tuning,
    )


# ----------------------------------------------------------------------- training
def train_models(
    df: pd.DataFrame,
    cfg: PreprocessConfig,
    selection: dict,
    test_size: float = 0.2,
    random_state: int = 42,
    dataset_name: str = "dataset",
    dataset_fingerprint: str = "",
    progress: Optional[Callable] = None,
    run_id: Optional[str] = None,
) -> TrainingOutcome:
    """Train every selected algorithm on ONE shared split. selection = {algorithm: params}."""
    if not selection:
        raise ConfigError("Select at least one algorithm.")
    reg = registry(cfg.problem_type)
    unknown = [a for a in selection if a not in reg]
    if unknown:
        raise ConfigError(f"Not available for {cfg.problem_type}: {', '.join(unknown)}.")
    data = prepare_split(df, cfg, test_size, random_state)
    run_id = run_id or short_id()
    models, failures = [], {}
    total = len(selection)
    for i, (algorithm, params) in enumerate(selection.items()):
        if progress:
            progress(i, total, algorithm)
        try:
            merged = {**default_params(cfg.problem_type, algorithm), **(params or {})}
            estimator = build_estimator(cfg.problem_type, algorithm, merged, random_state)
            pipeline = build_pipeline(cfg, data.X_train, estimator)
            start = time.perf_counter()
            pipeline.fit(data.X_train, data.y_train)
            duration = time.perf_counter() - start
            trained = _make_trained(
                pipeline, algorithm, algorithm, merged, cfg, data, duration, run_id,
                dataset_name, dataset_fingerprint, test_size, random_state,
            )
            # Cross-validate ONLY on development rows; each fold clones the entire
            # preprocessing + estimator pipeline. Test results are never used to rank.
            try:
                result = cross_validate_pipeline(pipeline, data.X_train, data.y_train, cfg.problem_type,
                                                 random_state, folds=3)
                trained.validation_score = result['score']
                trained.validation_std = result['std']
                trained.validation_folds = result['folds']
                trained.validation_metric = result['metric']
                trained.validation_note = result['note']
            except Exception as cv_exc:
                trained.validation_note = f'Cross-validation unavailable: {type(cv_exc).__name__}: {cv_exc}'
            models.append(trained)
        except Exception as exc:  # noqa: BLE001
            failures[algorithm] = f"{type(exc).__name__}: {exc}"
    if progress:
        progress(total, total, None)
    return TrainingOutcome(models=models, failures=failures, notes=data.notes, run_id=run_id)


def feature_importance(tm: TrainedModel) -> Optional[pd.DataFrame]:
    """Importances / coefficient magnitudes on the transformed feature space, when available."""
    model = tm.pipeline.named_steps["model"]
    try:
        names = list(tm.pipeline.named_steps["preprocess"].get_feature_names_out())
    except Exception:  # noqa: BLE001
        return None
    if hasattr(model, "feature_importances_"):
        values, label = np.asarray(model.feature_importances_, dtype=float), "Importance"
    elif hasattr(model, "coef_"):
        coef = np.abs(np.asarray(model.coef_, dtype=float))
        values, label = (coef.mean(axis=0) if coef.ndim > 1 else coef), "|Coefficient|"
    else:
        return None
    if len(values) != len(names):
        return None
    out = pd.DataFrame({"Feature": names, label: values}).sort_values(label, ascending=False)
    return out.reset_index(drop=True)


# ------------------------------------------------------------------------ tuning
def grid_size(grid: dict) -> int:
    return int(np.prod([max(len(v), 1) for v in grid.values()])) if grid else 0


def display_score(scoring: str, value: float) -> float:
    return abs(value) if scoring.startswith("neg_") else value


def tune_model(
    df: pd.DataFrame,
    cfg: PreprocessConfig,
    algorithm: str,
    grid: dict,
    base_params: Optional[dict] = None,
    method: str = "grid",
    cv: int = 5,
    n_iter: int = 10,
    scoring: Optional[str] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    dataset_name: str = "dataset",
    dataset_fingerprint: str = "",
    run_id: Optional[str] = None,
    baseline: Optional[TrainedModel] = None,
) -> TrainedModel:
    """GridSearchCV / RandomizedSearchCV over the FULL pipeline (preprocessing refitted per fold)."""
    problem = cfg.problem_type
    if algorithm not in registry(problem):
        raise ConfigError(f"'{algorithm}' is not available for {problem}.")
    grid = {k: list(v) for k, v in grid.items() if v}
    if not grid:
        raise ConfigError("Select at least one hyperparameter value to search.")
    scoring = scoring or ("f1_macro" if problem == "classification" else "neg_root_mean_squared_error")
    if scoring not in SCORING[problem]:
        raise ConfigError(f"Scoring '{scoring}' is not valid for {problem}.")
    if not 2 <= cv <= 10:
        raise ConfigError("Cross-validation folds must be between 2 and 10.")
    data = prepare_split(df, cfg, test_size, random_state)
    n_train = len(data.X_train)
    combos = grid_size(grid)
    candidates = combos if method == "grid" else min(n_iter, combos)
    if n_train > LARGE_DATASET_ROWS:
        if cv > 3 or candidates > 12:
            raise ConfigError(
                f"With {n_train:,} training rows searches are limited to 3 folds and 12 candidates "
                f"(requested {cv} folds, {candidates} candidates)."
            )
    if candidates * cv > MAX_SEARCH_FITS:
        raise ConfigError(
            f"This search needs {candidates * cv} model fits (limit {MAX_SEARCH_FITS}). "
            "Reduce the grid, fold count, or use Randomized search with fewer iterations."
        )
    if problem == "classification":
        min_class = int(data.y_train.value_counts().min())
        if min_class < cv:
            raise ConfigError(f"The rarest class has {min_class} training samples; use at most {min_class} folds.")
        splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    else:
        splitter = KFold(n_splits=cv, shuffle=True, random_state=random_state)

    merged = {**default_params(problem, algorithm), **(base_params or {})}
    estimator = build_estimator(problem, algorithm, merged, random_state)
    pipeline = build_pipeline(cfg, data.X_train, estimator)
    prefixed = {f"model__{k}": v for k, v in grid.items()}
    common = dict(scoring=scoring, cv=splitter, n_jobs=1, refit=True, error_score=np.nan)
    if method == "grid":
        search = GridSearchCV(pipeline, prefixed, **common)
    elif method == "random":
        search = RandomizedSearchCV(pipeline, prefixed, n_iter=candidates, random_state=random_state, **common)
    else:
        raise ConfigError("Search method must be 'grid' or 'random'.")

    start = time.perf_counter()
    search.fit(data.X_train, data.y_train)
    duration = time.perf_counter() - start
    if not np.isfinite(search.best_score_):
        raise ConfigError("Every candidate failed during cross-validation; check the data and settings.")

    best_params = {k.replace("model__", "", 1): v for k, v in search.best_params_.items()}
    final_params = {**merged, **best_params}
    cv_results = pd.DataFrame(search.cv_results_)
    top = cv_results.sort_values("rank_test_score").head(10)
    top_rows = [
        {
            "params": {k.replace("model__", "", 1): v for k, v in row["params"].items()},
            "mean_score": display_score(scoring, float(row["mean_test_score"])),
            "std": float(row["std_test_score"]),
        }
        for _, row in top.iterrows()
    ]
    baseline_cv = None
    try:
        base_pipe = build_pipeline(cfg, data.X_train, build_estimator(problem, algorithm, merged, random_state))
        baseline_cv = float(cross_val_score(base_pipe, data.X_train, data.y_train, scoring=scoring, cv=splitter).mean())
    except Exception:  # noqa: BLE001
        baseline_cv = None
    tuning = {
        "method": method,
        "scoring": scoring,
        "scoring_label": SCORING[problem][scoring],
        "cv": cv,
        "n_candidates": int(candidates),
        "search_duration": duration,
        "best_params": best_params,
        "best_cv_score": display_score(scoring, float(search.best_score_)),
        "baseline_cv_score": None if baseline_cv is None else display_score(scoring, baseline_cv),
        "baseline_test_metrics": baseline.metrics if baseline else None,
        "top_candidates": top_rows,
        "searched_grid": {k: [str(x) for x in v] for k, v in grid.items()},
    }
    trained = _make_trained(
        search.best_estimator_, f"{algorithm} (tuned)", algorithm, final_params, cfg, data, duration,
        run_id or (baseline.run_id if baseline else short_id()), dataset_name, dataset_fingerprint,
        test_size, random_state, tuned=True, tuning=tuning,
    )
    # SearchCV's best fold score is optimistically selected from candidates.
    # Never treat it as the same independent CV score as an untuned baseline.
    trained.validation_score = float(search.best_score_)
    trained.validation_std = float(cv_results.loc[search.best_index_, 'std_test_score'])
    trained.validation_folds = cv
    trained.validation_metric = scoring
    trained.validation_note = 'Search-optimized CV score (optimistic); compare tuned models cautiously.'
    return trained
