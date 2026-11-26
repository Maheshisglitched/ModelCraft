"""Generate an inference-only Streamlit project from a model trained in this session.

The generated app NEVER accepts pickled model uploads; its included pipeline is
only trusted insofar as the locally trained ZIP itself is trusted.
"""
from __future__ import annotations

import io
import json
import zipfile

from .exports import environment_info, model_metadata
from .experiments import serialize_model

INFERENCE_APP = '''"""ModelCraft — exported inference-only application.
Run locally: python -m streamlit run app.py
"""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="My ML Prediction App", page_icon="🔮", layout="centered")

@st.cache_resource
def get_model():
    # Load only the bundled model from a trusted project you exported yourself.
    return joblib.load(ROOT / "model.joblib")

meta = json.loads((ROOT / "metadata.json").read_text(encoding="utf-8"))
features = meta["features"]
schema = meta["feature_schema"]
model = get_model()
st.title("🔮 My ML Prediction App")
st.write("**Trained algorithm:** " + str(meta["algorithm"]))
st.caption("Input fields come from the original training data. Predictions are estimates, not guarantees.")

tab_one, tab_many = st.tabs(["Single prediction", "Batch CSV predictions"])
with tab_one:
    values = {}
    with st.form("input_form"):
        for name in features:
            col = schema[name]
            if col["kind"] == "numeric":
                values[name] = st.number_input(name, value=float(col.get("median", 0)))
            elif col.get("categories") and col.get("n_unique", 0) <= len(col["categories"]):
                values[name] = st.selectbox(name, col["categories"])
            else:
                values[name] = st.text_input(name, help="Enter a category in the same format as training data")
        go = st.form_submit_button("Predict", type="primary")
    if go:
        try:
            X = pd.DataFrame([values], columns=features)
            prediction = model.predict(X)[0]
            st.success(f"Predicted outcome: {prediction}")
            if hasattr(model, "predict_proba"):
                scores = model.predict_proba(X)[0]
                classes = list(model.classes_)
                st.dataframe(pd.DataFrame({"Class": [str(c) for c in classes], "Probability": scores}), hide_index=True)
                st.caption("Model probabilities are not guaranteed to be well calibrated.")
        except (ValueError, TypeError, KeyError) as exc:
            st.error(f"Prediction failed. Check the feature values. Details: {exc}")

with tab_many:
    st.download_button("Download expected-column template", pd.DataFrame(columns=features).to_csv(index=False),
                       "prediction_template.csv", "text/csv")
    uploaded = st.file_uploader("Upload a CSV with all required feature columns (max 10 MB)", type=["csv"])
    if uploaded is not None:
        if uploaded.size > 10 * 1024 * 1024:
            st.error("File exceeds 10 MB. Split it into smaller batches.")
        else:
            try:
                df = pd.read_csv(uploaded)
                missing = [c for c in features if c not in df.columns]
                if missing:
                    st.error("Missing required columns: " + ", ".join(missing))
                elif not len(df) or len(df) > 20000:
                    st.error("Use between 1 and 20,000 rows per batch.")
                else:
                    X = df[features].copy()
                    for name in features:
                        if schema[name]["kind"] == "numeric":
                            X[name] = pd.to_numeric(X[name], errors="coerce")
                    result = df.copy()
                    result["prediction"] = model.predict(X)
                    st.write(f"Predicted {len(result):,} rows")
                    st.dataframe(result.head(100), hide_index=True)
                    st.download_button("Download predictions.csv", result.to_csv(index=False),
                                       "predictions.csv", "text/csv", type="primary")
            except (ValueError, TypeError, UnicodeError, pd.errors.ParserError) as exc:
                st.error(f"Could not process CSV: {exc}")

st.divider()
st.caption("Only deploy models and datasets you are authorized to use. Review errors, bias, privacy and reliability before any real-world use.")
'''


def deployment_requirements() -> str:
    env = environment_info()
    packages = ('streamlit', 'scikit-learn', 'pandas', 'numpy', 'joblib')
    fallbacks = {'streamlit': 'streamlit>=1.40,<2', 'scikit-learn': 'scikit-learn>=1.5',
                 'pandas': 'pandas>=2.2', 'numpy': 'numpy>=1.26', 'joblib': 'joblib>=1.4'}
    return '\n'.join(f'{p}=={env[p]}' if env.get(p) else fallbacks[p] for p in packages) + '\n'


def deployment_readme() -> str:
    return '''# Exported ML Prediction App

This is a **standalone inference app** for the model you trained in ModelCraft.
It does **not** re-train the model and does not contain the training dataset.

## Run on your computer

1. Extract this ZIP and open a terminal in its folder.
2. Use Python 3.13 if available. Create a virtual environment: `python -m venv .venv`.
3. Activate it on Windows: `.venv\\Scripts\\python.exe -m pip install -r requirements.txt` (activation is optional).
4. Start: `.venv\\Scripts\\python.exe -m streamlit run app.py`.
5. Open the URL shown in the terminal, generally http://localhost:8501.

## Deploy with Streamlit Community Cloud

1. Create a **private** GitHub repository unless you are certain the model can be published.
2. Upload `app.py`, `model.joblib`, `metadata.json`, `requirements.txt`, and this README.
3. Deploy via Streamlit Community Cloud, selecting `app.py` as the entry point.
4. Choose a compatible Python runtime and library versions where configurable.
5. Validate predictions with examples and check logs. **Deployment is not automatically performed.**

## Safety and limitations

- `model.joblib` is a pickle-based artifact. It can execute arbitrary code when loaded. Do not replace it with files from untrusted sources.
- Anyone with access to a publicly deployed app can send data for inference; avoid personal or confidential datasets.
- Inference expects the original feature names and data types. Only CSV batch uploads are supported.
- Uploaded CSVs are processed in the deployed server's memory. No authentication is included.
- Resource limits and Python/library versions can affect successful deployment.
- This app is a convenient teaching and demonstration endpoint, not an enterprise production API.
'''


def deployable_app_zip(tm) -> bytes:
    """Create a ready-to-run Streamlit inference app without including raw training data."""
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('app.py', INFERENCE_APP)
        z.writestr('model.joblib', serialize_model(tm))
        z.writestr('metadata.json', json.dumps(model_metadata(tm), indent=2))
        z.writestr('requirements.txt', deployment_requirements())
        z.writestr('README.md', deployment_readme())
    return output.getvalue()
