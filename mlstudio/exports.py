"""Builders for downloadable artefacts: metrics, comparisons, reports, model bundles."""
from __future__ import annotations

import io
import json
import platform
import zipfile
from importlib import metadata

import pandas as pd

from . import evaluation as ev
from .experiments import make_record, serialize_model
from .utils import json_safe, now_iso

PACKAGES = ["scikit-learn", "pandas", "numpy", "joblib", "streamlit", "plotly", "openpyxl"]


def environment_info() -> dict:
    info = {"python": platform.python_version()}
    for pkg in PACKAGES:
        try:
            info[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            info[pkg] = None
    return info


def requirements_text() -> str:
    env = environment_info()
    lines = [f"# Python {env['python']}"]
    for pkg in ("scikit-learn", "pandas", "numpy", "joblib"):
        if env.get(pkg):
            lines.append(f"{pkg}=={env[pkg]}")
    return "\n".join(lines) + "\n"


def metrics_json(tm) -> str:
    return json.dumps(
        json_safe({"algorithm": tm.algorithm, "problem_type": tm.problem_type, "test_metrics": tm.metrics,
                   "train_metrics": tm.train_metrics, "validation_metric": tm.validation_metric,
                   "validation_score": tm.validation_score, "validation_std": tm.validation_std,
                   "validation_folds": tm.validation_folds, "n_train": tm.n_train, "n_test": tm.n_test}),
        indent=2,
    )


def comparison_csv(models) -> str:
    table = ev.add_ranks(ev.comparison_table(models), models[0].problem_type)
    return table.drop(columns=["model_id"]).to_csv(index=False)


def model_metadata(tm) -> dict:
    record = make_record(tm)
    record["environment"] = environment_info()
    record["feature_schema"] = tm.feature_schema
    record["classes"] = [str(c) for c in tm.classes] if tm.classes else None
    record["exported_at"] = now_iso()
    return json_safe(record)


def model_bundle_zip(tm) -> bytes:
    """ZIP with model.joblib, metadata.json, requirements.txt and loading notes."""
    notes = (
        "ModelCraft model bundle\n"
        "===========================\n"
        "model.joblib is a scikit-learn Pipeline (preprocessing + estimator).\n"
        "joblib files can execute code when loaded. Only load files you created yourself or fully trust,\n"
        "and use the same library versions listed in requirements.txt.\n\n"
        "Usage:\n    import joblib, pandas as pd\n    model = joblib.load('model.joblib')\n"
        "    predictions = model.predict(new_dataframe[features])  # features: see metadata.json\n"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("model.joblib", serialize_model(tm))
        zf.writestr("metadata.json", json.dumps(model_metadata(tm), indent=2))
        zf.writestr("requirements.txt", requirements_text())
        zf.writestr("README.txt", notes)
    return buffer.getvalue()


def report_markdown(tm) -> str:
    cfg = tm.config
    lines = [
        f"# Experiment report: {tm.algorithm}",
        "",
        f"- Generated: {now_iso()}",
        f"- Dataset: {tm.dataset_name} (fingerprint `{tm.dataset_fingerprint}`)",
        f"- Problem type: {tm.problem_type}",
        f"- Target: `{cfg.target}`",
        f"- Features ({len(cfg.features)}): {', '.join(f'`{c}`' for c in cfg.features)}",
        f"- Split: {tm.n_train} train / {tm.n_test} test rows (test size {tm.test_size:.0%}, seed {tm.random_state})",
        f"- Training time: {tm.duration:.2f} s",
        "",
        "## Cross-validation (development data only)",
        f"- CV metric: {tm.validation_metric or 'unavailable'}",
        f"- Mean CV score (raw scorer): {tm.validation_score if tm.validation_score is not None else 'unavailable'}",
        f"- CV fold standard deviation: {tm.validation_std if tm.validation_std is not None else 'unavailable'}",
        f"- Folds: {tm.validation_folds}",
        f"- Note: {tm.validation_note or 'Standard training-fold CV; model selection is not based on test metrics.'}",
        "",
        "## Preprocessing",
        f"- Numeric imputation: {'row removal' if cfg.drop_missing_rows else cfg.numeric_imputer}",
        f"- Categorical imputation: {'row removal' if cfg.drop_missing_rows else cfg.categorical_imputer}",
        f"- Encoding: {cfg.encoding}",
        f"- Scaling: {cfg.scaler}",
        "",
        "## Hyperparameters",
    ]
    lines += [f"- `{k}`: {v}" for k, v in tm.params.items()]
    lines += ["", "## Test metrics", "", "| Metric | Test | Train |", "|---|---|---|"]
    for key, value in tm.metrics.items():
        train = tm.train_metrics.get(key)
        fmt = lambda x: "n/a" if x is None else f"{x:.4f}"  # noqa: E731
        lines.append(f"| {ev.metric_label(key)} ({ev.direction_text(key)}) | {fmt(value)} | {fmt(train)} |")
    if tm.tuned and tm.tuning:
        t = tm.tuning
        lines += ["", "## Tuning", f"- Method: {t['method']}, {t['cv']}-fold CV, scoring {t['scoring_label']}",
                  f"- Best parameters: {t['best_params']}", f"- Best CV score: {t['best_cv_score']:.4f}",
                  f"- Search time: {t['search_duration']:.1f} s"]
    lines += ["", "## Warnings"]
    lines += [f"- ({w['level']}) {w['text']}" for w in ev.model_warnings(tm)]
    return "\n".join(lines) + "\n"


def experiments_csv(records: list) -> str:
    rows = []
    for r in records:
        row = {k: r.get(k) for k in ("experiment_id", "timestamp", "algorithm", "dataset_name", "target",
                                      "problem_type", "duration_s", "persisted")}
        row["features"] = ", ".join(r.get("features", []))
        row["params"] = json.dumps(r.get("params", {}))
        for k, v in (r.get("metrics") or {}).items():
            row[f"metric_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows).to_csv(index=False)
