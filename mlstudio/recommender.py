"""Explainable, heuristic algorithm recommendations; never claim the best estimator in advance."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .models import registry


@dataclass(frozen=True)
class Recommendation:
    algorithm: str
    reason: str
    caution: str
    priority: int


def recommend(df: pd.DataFrame, problem_type: str, target: str | None = None, features: list | None = None) -> list[Recommendation]:
    if problem_type not in ('classification', 'regression'):
        raise ValueError('Choose classification or regression.')
    cols = features if features is not None else [c for c in df if c != target]
    cols = [c for c in cols if c in df and c != target]
    n = len(df)
    many_features = len(cols) > 30
    large = n > 10000
    imbalance = False
    if target in df and problem_type == 'classification':
        counts = df[target].dropna().value_counts()
        imbalance = len(counts) > 1 and counts.min() / counts.sum() < .1
    if problem_type == 'classification':
        candidates = [
            ('Logistic Regression', 1, 'Fast interpretable baseline that estimates class probabilities.',
             'Linear decision boundaries; can miss complex interactions.'),
            ('Random Forest', 2, 'Handles nonlinear interactions and mixed preprocessed features.',
             'Can be slower and harder to interpret than linear models.'),
            ('Decision Tree', 3, 'Its splitting rules are easy for beginners to explain.',
             'Deep trees can overfit; control depth.'),
            ('Gaussian Naive Bayes', 4, 'Fast probabilistic baseline that works well on some small datasets.',
             'Its feature independence and Gaussian assumptions can be unrealistic.'),
            ('K-Nearest Neighbors', 5 if not large else 7, 'A visual, intuitive similarity-based method.',
             'Needs scaling; prediction can be costly with many rows or features.'),
            ('Gradient Boosting', 6 if not large else 8, 'A strong nonlinear candidate for structured data.',
             'Higher computation cost; adjust hyperparameters carefully.'),
        ]
    else:
        candidates = [
            ('Linear Regression', 1, 'Simple interpretable baseline for numeric prediction.',
             'Assumes additive linear relationships.'),
            ('Ridge Regression', 2 if many_features else 3, 'Stable linear baseline with L2 regularization.',
             'Still does not directly model complex nonlinear patterns.'),
            ('Lasso Regression', 3 if many_features else 7, 'L1-regularized linear model that can shrink some coefficients to zero.',
             'L1 penalty may omit useful correlated predictors; tune strength using cross-validation.'),
            ('Random Forest', 3 if many_features else 2, 'Learns nonlinear patterns without requiring a linear relation.',
             'Cannot extrapolate well beyond observed target values.'),
            ('Decision Tree', 4, 'Decision rules are easy to demonstrate.',
             'A single deep tree can overfit.'),
            ('K-Nearest Neighbors', 5 if not large else 7, 'Predicts using similar examples.',
             'Sensitive to feature scale and high dimensionality.'),
            ('Gradient Boosting', 6, 'Can capture complex structured-data relationships.',
             'More tuning and computation may be needed.'),
        ]
    valid = registry(problem_type)
    result = []
    for name, rank, reason, caution in candidates:
        if name in valid:
            if imbalance and name == 'Logistic Regression':
                caution += ' Consider class weights and macro F1 for imbalance.'
            if many_features and name == 'K-Nearest Neighbors':
                caution += ' High feature count can weaken distance-based methods.'
            result.append(Recommendation(name, reason, caution, rank))
    return sorted(result, key=lambda item: item.priority)


@dataclass(frozen=True)
class AlgorithmExplanation:
    """A transparent teaching rationale, *not* a measured performance comparison."""
    algorithm: str
    priority: int
    why_considered: str
    why_not_first: str
    caution: str


def compare_algorithms(df: pd.DataFrame, problem_type: str, target: str | None = None,
                       features: list | None = None) -> list[AlgorithmExplanation]:
    """Explain every supported algorithm, including those below the default shortlist.

    Never exclude a compatible estimator solely because it has a lower heuristic
    priority. Only validation on the user's training folds can compare performance.
    """
    recommendations = recommend(df, problem_type, target, features)
    cols = [c for c in (features if features is not None else list(df.columns))
            if c in df.columns and c != target]
    n_rows = len(df)
    n_features = len(cols)
    categorical = sum(not pd.api.types.is_numeric_dtype(df[c]) for c in cols)
    small = n_rows < 200
    large = n_rows > 10000
    high_dim = n_features > 30
    imbalance = False
    if problem_type == 'classification' and target in df:
        class_counts = df[target].dropna().value_counts()
        imbalance = len(class_counts) > 1 and class_counts.min() / class_counts.sum() < .1
    comparison = []
    for position, item in enumerate(recommendations):
        if position == 0:
            note = ('Suggested as a clear starting baseline, not as a proven best model. '
                    'Compare validation results before making a final choice.')
        elif item.algorithm == 'Random Forest':
            note = ('Not the default starting point because a forest is less transparent '
                    'than a simple linear model or a single tree; its extra complexity '
                    'must earn its place through validation.')
        elif item.algorithm == 'Decision Tree':
            note = ('Not the default because a single tree can be unstable and overfit; '
                    'test depth limits and compare its validation performance.')
        elif item.algorithm == 'Gaussian Naive Bayes':
            note = ('Not the default because independence and Gaussian distribution '
                    'assumptions may poorly describe the data.')
        elif item.algorithm == 'K-Nearest Neighbors':
            note = ('Not the default because predictions depend on distance and '
                    'feature scaling; it may be less suitable for large or wide data.')
        elif item.algorithm == 'Gradient Boosting':
            note = ('Not the default because iterative boosting can cost more to '
                    'train and tune than a simple baseline.')
        elif item.algorithm == 'Lasso Regression':
            note = ('Not the default because L1 regularization and feature selection '
                    'are only helpful for some datasets and require tuning.')
        elif item.algorithm == 'Ridge Regression':
            note = ('Not the default because regularization is useful when a basic '
                    'linear fit is unstable, but adds another tuning decision.')
        elif item.algorithm == 'Linear Regression':
            note = ('Not the default for this dataset heuristic, but remains a useful '
                    'interpretable baseline to compare against nonlinear methods.')
        else:
            note = ('Not first under these simple heuristics; it remains available '
                    'and may outperform the suggested option in cross-validation.')
        extras=[]
        if large and item.algorithm == 'K-Nearest Neighbors':
            extras.append('There are more than 10,000 rows, so neighbor searches may be slow.')
        if high_dim and item.algorithm == 'K-Nearest Neighbors':
            extras.append('The dataset has more than 30 input features, making distance comparisons harder.')
        if small and item.algorithm in ('Random Forest', 'Gradient Boosting', 'Decision Tree'):
            extras.append('With fewer than 200 rows, check instability and overfitting carefully.')
        if categorical and item.algorithm == 'Gaussian Naive Bayes':
            extras.append('Categorical columns require encoding; Gaussian assumptions may not fit those encoded values.')
        if imbalance and problem_type == 'classification':
            extras.append('The target is imbalanced: prioritize class-level recall and macro F1 over accuracy alone.')
        comparison.append(AlgorithmExplanation(
            item.algorithm, position + 1, item.reason,
            ' '.join([note] + extras), item.caution))
    return comparison
