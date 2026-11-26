"""Experiment records: session history plus optional JSON-lines persistence on disk.

Only JSON metadata and raw model bytes are written. Model files are never loaded
back with joblib from disk; they are only offered for download.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Optional

import joblib

from .utils import json_safe, now_iso, short_id

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "experiments"
MAX_ARTIFACT_MB = 200


def serialize_model(tm) -> bytes:
    buffer = io.BytesIO()
    joblib.dump(tm.pipeline, buffer, compress=3)
    return buffer.getvalue()


def make_record(tm, persisted: bool = False, artifact: Optional[str] = None) -> dict:
    cfg = tm.config
    return json_safe(
        {
            "experiment_id": tm.model_id,
            "run_id": tm.run_id,
            "timestamp": tm.trained_at,
            "algorithm": tm.algorithm,
            "base_algorithm": tm.base_algorithm,
            "problem_type": tm.problem_type,
            "dataset_name": tm.dataset_name,
            "dataset_fingerprint": tm.dataset_fingerprint,
            "target": cfg.target,
            "features": cfg.features,
            "numeric_features": cfg.numeric_features,
            "categorical_features": cfg.categorical_features,
            "preprocessing": cfg.to_dict(),
            "params": tm.params,
            "test_size": tm.test_size,
            "random_state": tm.random_state,
            "n_train": tm.n_train,
            "n_test": tm.n_test,
            "metrics": tm.metrics,
            "train_metrics": tm.train_metrics,
            "validation_metric": getattr(tm, 'validation_metric', None),
            "validation_score": getattr(tm, 'validation_score', None),
            "validation_std": getattr(tm, 'validation_std', None),
            "validation_folds": getattr(tm, 'validation_folds', 0),
            "duration_s": tm.duration,
            "tuned": tm.tuned,
            "tuning": None
            if not tm.tuned
            else {k: v for k, v in tm.tuning.items() if k not in ("baseline_test_metrics",)},
            "persisted": persisted,
            "artifact": artifact,
        }
    )


class ExperimentStore:
    """Append-only JSON-lines file + optional model artifacts."""

    def __init__(self, base_dir: Optional[Path] = None):
        self.base_dir = Path(base_dir) if base_dir else DEFAULT_DIR
        self.log_path = self.base_dir / "experiments.jsonl"
        self.model_dir = self.base_dir / "models"

    def save(self, tm, save_model: bool = True) -> dict:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        artifact = None
        if save_model:
            data = serialize_model(tm)
            if len(data) / (1024 * 1024) <= MAX_ARTIFACT_MB:
                artifact = f"{tm.model_id}.joblib"
                (self.model_dir / artifact).write_bytes(data)
        record = make_record(tm, persisted=True, artifact=artifact)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        return record

    def load_all(self):
        """Return (records, n_corrupt_lines)."""
        if not self.log_path.exists():
            return [], 0
        records, bad = [], 0
        with self.log_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
        return records, bad

    def artifact_bytes(self, record: dict) -> Optional[bytes]:
        name = record.get("artifact")
        if not name or "/" in name or "\\" in name or ".." in name:
            return None
        path = self.model_dir / name
        return path.read_bytes() if path.exists() else None

    def clear(self) -> None:
        if self.log_path.exists():
            self.log_path.unlink()
        if self.model_dir.exists():
            for f in self.model_dir.glob("*.joblib"):
                f.unlink()
