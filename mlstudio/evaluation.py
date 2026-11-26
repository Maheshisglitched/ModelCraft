"""Metrics, curves, plain-language explanations, warnings and model ranking."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# key -> (label, higher_is_better, plain-language explanation)
METRIC_INFO = {
    "accuracy": ("Accuracy", True, "Share of all predictions that were correct. Misleading when one class dominates."),
    "balanced_accuracy": ("Balanced accuracy", True, "Average recall across classes, so every class counts equally."),
    "precision_macro": ("Precision (macro)", True, "When the model predicts a class, how often it is right, averaged over classes."),
    "recall_macro": ("Recall (macro)", True, "Of the real cases of each class, how many were found, averaged over classes."),
    "f1_macro": ("F1 (macro)", True, "Balance of precision and recall, averaged over classes. Robust to imbalance."),
    "precision_weighted": ("Precision (weighted)", True, "Precision averaged with weights by class size."),
    "recall_weighted": ("Recall (weighted)", True, "Recall averaged with weights by class size."),
    "f1_weighted": ("F1 (weighted)", True, "F1 averaged with weights by class size."),
    "roc_auc": ("ROC-AUC", True, "Chance that the model ranks a random positive above a random negative. 0.5 = guessing, 1.0 = perfect."),
    "mae": ("MAE", False, "Average absolute error in the target's own units. Lower is better."),
    "mse": ("MSE", False, "Average squared error. Punishes large mistakes heavily. Lower is better."),
    "rmse": ("RMSE", False, "Square root of MSE, in the target's units. Lower is better."),
    "r2": ("R²", True, "Share of the target's variance explained. 1 = perfect, 0 = no better than the mean, negative = worse."),
}
CLASSIFICATION_COMPARE = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc"]
REGRESSION_COMPARE = ["r2", "rmse", "mae", "mse"]
CLASSIFICATION_RANK = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc"]
REGRESSION_RANK = ["r2", "rmse", "mae"]


def metric_label(key: str) -> str:
    return METRIC_INFO.get(key, (key,))[0]


def higher_is_better(key: str) -> bool:
    return METRIC_INFO.get(key, (key, True))[1]


def direction_text(key: str) -> str:
    return "higher is better" if higher_is_better(key) else "lower is better"


# ---------------------------------------------------------------- classification
def _safe_roc_auc(y_true, y_proba, classes):
    if y_proba is None:
        return None
    try:
        classes = list(classes)
        y_true = np.asarray(y_true)
        present = [c for c in classes if (y_true == c).any()]
        if len(present) < 2:
            return None
        if len(classes) == 2:
            return float(roc_auc_score((y_true == classes[1]).astype(int), y_proba[:, 1]))
        if len(present) != len(classes):
            return None
        return float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro", labels=classes))
    except Exception:  # noqa: BLE001
        return None


def classification_metrics(y_true, y_pred, y_proba=None, classes=None) -> dict:
    classes = list(classes) if classes is not None else sorted(set(np.asarray(y_true)) | set(np.asarray(y_pred)))
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    for avg in ("macro", "weighted"):
        out[f"precision_{avg}"] = float(precision_score(y_true, y_pred, average=avg, zero_division=0))
        out[f"recall_{avg}"] = float(recall_score(y_true, y_pred, average=avg, zero_division=0))
        out[f"f1_{avg}"] = float(f1_score(y_true, y_pred, average=avg, zero_division=0))
    out["roc_auc"] = _safe_roc_auc(y_true, y_proba, classes)
    return out


def classification_details(y_true, y_pred, classes) -> dict:
    classes = list(classes)
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    report = classification_report(y_true, y_pred, labels=classes, output_dict=True, zero_division=0)
    per_class = pd.DataFrame(
        [
            {
                "Class": str(c),
                "Precision": report[str(c)]["precision"],
                "Recall": report[str(c)]["recall"],
                "F1-score": report[str(c)]["f1-score"],
                "Support": int(report[str(c)]["support"]),
            }
            for c in classes
            if str(c) in report
        ]
    )
    return {"confusion_matrix": cm, "classes": [str(c) for c in classes], "report": report, "per_class": per_class}


def roc_curves(y_true, y_proba, classes) -> dict:
    """{label: (fpr, tpr, auc)}. Binary -> one curve (positive = classes[1]); multiclass -> one-vs-rest."""
    if y_proba is None:
        return {}
    classes, y_true = list(classes), np.asarray(y_true)
    targets = [(classes[1], 1)] if len(classes) == 2 else [(c, i) for i, c in enumerate(classes)]
    out = {}
    for label, idx in targets:
        positive = (y_true == label).astype(int)
        if positive.sum() == 0 or positive.sum() == len(positive):
            continue
        fpr, tpr, _ = roc_curve(positive, y_proba[:, idx])
        out[str(label)] = (fpr, tpr, float(auc(fpr, tpr)))
    return out


def pr_curves(y_true, y_proba, classes) -> dict:
    """{label: (precision, recall, average_precision)}."""
    if y_proba is None:
        return {}
    classes, y_true = list(classes), np.asarray(y_true)
    targets = [(classes[1], 1)] if len(classes) == 2 else [(c, i) for i, c in enumerate(classes)]
    out = {}
    for label, idx in targets:
        positive = (y_true == label).astype(int)
        if positive.sum() == 0:
            continue
        precision, recall, _ = precision_recall_curve(positive, y_proba[:, idx])
        out[str(label)] = (precision, recall, float(average_precision_score(positive, y_proba[:, idx])))
    return out


# -------------------------------------------------------------------- regression
def regression_metrics(y_true, y_pred) -> dict:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_fitted(pipeline, X, y, problem_type: str):
    """Predict with a fitted pipeline and compute metrics. Returns (metrics, y_pred, y_proba, classes)."""
    y_pred = pipeline.predict(X)
    if problem_type == "classification":
        classes = list(pipeline.classes_)
        y_proba = None
        if hasattr(pipeline, "predict_proba"):
            try:
                y_proba = pipeline.predict_proba(X)
            except Exception:  # noqa: BLE001
                y_proba = None
        return classification_metrics(y, y_pred, y_proba, classes), y_pred, y_proba, classes
    return regression_metrics(y, y_pred), y_pred, None, None


# ------------------------------------------------------------ warnings / insights
def model_warnings(tm) -> list:
    """Rule-based cautions about a trained model (no AI involved). tm is a TrainedModel."""
    items = []

    def add(level, text):
        items.append({"level": level, "text": text})

    m, t = tm.metrics, tm.train_metrics
    if tm.problem_type == "classification":
        dist = tm.class_distribution or {}
        total = sum(dist.values()) or 1
        if dist:
            top_class, top_n = max(dist.items(), key=lambda kv: kv[1])
            if top_n / total > 0.8:
                add(
                    "warning",
                    f"Severe class imbalance: '{top_class}' is {top_n / total:.0%} of the training data. "
                    f"A model that always predicts it would score {top_n / total:.0%} accuracy - judge by F1 / recall.",
                )
            elif top_n / total > 0.65:
                add("info", f"Moderate class imbalance ('{top_class}' is {top_n / total:.0%} of training data).")
        gap = (t.get("f1_macro") or 0) - (m.get("f1_macro") or 0)
        if gap > 0.15:
            add("warning", f"Possible overfitting: train F1 {t['f1_macro']:.2f} vs test F1 {m['f1_macro']:.2f}. Try simpler settings or more data.")
        if (m.get("accuracy") or 0) >= 0.999 and tm.n_test >= 20:
            add("warning", "Near-perfect test score. Check for leakage (an identifier, or a column that is a copy of the target).")
        if m.get("f1_macro") is not None and m["f1_macro"] < 0.5:
            add("info", "Low F1: the model struggles to separate the classes with the chosen features.")
    else:
        gap = (t.get("r2") or 0) - (m.get("r2") or 0)
        if gap > 0.2:
            add("warning", f"Possible overfitting: train R² {t['r2']:.2f} vs test R² {m['r2']:.2f}.")
        if (m.get("r2") or 0) < 0:
            add("warning", "Test R² is negative: the model is worse than always predicting the average.")
        elif (m.get("r2") or 0) < 0.3:
            add("info", "Low R²: the chosen features explain little of the target.")
        if (m.get("r2") or 0) > 0.999 and tm.n_test >= 20:
            add("warning", "Near-perfect R². Check for leakage (a feature derived from the target).")
    if tm.n_test < 30:
        add("warning", f"Only {tm.n_test} test rows: metrics are very noisy.")
    if not items:
        add("success", "No warning signs detected by the built-in rules.")
    return items


# ------------------------------------------------------------------ comparison
def comparison_table(models) -> pd.DataFrame:
    """One row per trained model with test metrics, overfit gap and duration."""
    if not models:
        return pd.DataFrame()
    problem = models[0].problem_type
    keys = CLASSIFICATION_COMPARE if problem == "classification" else REGRESSION_COMPARE
    primary = "f1_macro" if problem == "classification" else "r2"
    rows = []
    for m in models:
        row = {"Model": m.algorithm, "Tuned": "yes" if m.tuned else "no"}
        for k in keys:
            row[k] = m.metrics.get(k)
        gap = None
        if m.train_metrics.get(primary) is not None and m.metrics.get(primary) is not None:
            gap = m.train_metrics[primary] - m.metrics[primary]
        row["overfit_gap"] = gap
        row['cv_score'] = getattr(m, 'validation_score', None)
        row['cv_std'] = getattr(m, 'validation_std', None)
        row['cv_folds'] = getattr(m, 'validation_folds', 0)
        row['cv_metric'] = getattr(m, 'validation_metric', None)
        row['cv_note'] = getattr(m, 'validation_note', '')
        row["train_time_s"] = m.duration
        row["model_id"] = m.model_id
        rows.append(row)
    return pd.DataFrame(rows)


def add_ranks(table: pd.DataFrame, problem_type: str) -> pd.DataFrame:
    """Rank candidates only on development-data CV; never on test metrics."""
    if table.empty:
        return table
    out = table.copy()
    # ONLY validation results can rank candidates. Held-out test metrics remain
    # descriptive and never contribute to model selection.
    metrics_agree = ('cv_metric' in out and out.loc[out['cv_score'].notna(), 'cv_metric'].nunique() == 1) if 'cv_score' in out else False
    if 'cv_score' in out and out['cv_score'].notna().any() and metrics_agree:
        out['mean_rank'] = out['cv_score'].rank(ascending=False, method='min', na_option='bottom')
        out['overall_rank'] = out['mean_rank'].astype(int)
    else:
        out['mean_rank'] = np.nan
        out['overall_rank'] = np.nan
    return out


def sort_table(table: pd.DataFrame, by: str) -> pd.DataFrame:
    """Sort by a metric key / 'train_time_s' / 'overall_rank', respecting the metric direction."""
    if table.empty or by not in table:
        return table
    ascending = True if by in ("overall_rank", "train_time_s", "overall", "mean_rank") else not higher_is_better(by)
    return table.sort_values(by, ascending=ascending, kind="stable").reset_index(drop=True)


def best_model(models):
    """Select a candidate by CV score; ties broken by stable algorithm name."""
    if not models:
        return None
    problem = models[0].problem_type
    table = add_ranks(comparison_table(models), problem)
    if table['cv_score'].notna().sum() == 0 or table['overall_rank'].isna().all():
        return None
    table = table.sort_values(['mean_rank', 'Model'], ascending=[True, True], kind='stable')
    best_id = table.iloc[0]['model_id']
    return next(m for m in models if m.model_id == best_id)
