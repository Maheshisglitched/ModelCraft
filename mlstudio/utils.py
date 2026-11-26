"""Small shared helpers (no Streamlit dependency)."""
from __future__ import annotations

import math
import uuid
from datetime import datetime

import numpy as np


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def short_id(n: int = 8) -> str:
    return uuid.uuid4().hex[:n]


def json_safe(obj):
    """Recursively convert numpy/pandas scalars into JSON-serialisable values."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(obj, np.ndarray):
        return [json_safe(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_safe(x) for x in obj]
    return str(obj)


def format_duration(seconds: float) -> str:
    if seconds is None or (isinstance(seconds, float) and math.isnan(seconds)):
        return "-"
    if seconds < 60:
        return f"{seconds:.2f} s"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}m {rest:.0f}s"
